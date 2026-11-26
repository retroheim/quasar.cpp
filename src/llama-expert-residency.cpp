#include "llama-expert-residency.h"

#include "llama-impl.h"

#include <algorithm>
#if !defined(_WIN32)
#   include <sys/mman.h>
#   include <unistd.h>
#endif
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>

struct llama_expert_residency::impl {
    llama_expert_catalog          catalog;
    llama_expert_residency_params params;

    std::vector<int> fds; // per catalog file

    std::unique_ptr<llama_expert_io>         io;
    std::unique_ptr<llama_expert_ram_cache>  t1;
    std::unique_ptr<llama_expert_blob_cache> t2;

    mutable std::mutex      mtx;
    std::condition_variable cv;

    llama_expert_residency_stats st;

    int64_t n_loads_inflight = 0;

    // prefetch queue: a key is wanted while it is in pf_wanted; cancelled keys stay in the deque and are skipped
    std::deque<llama_expert_key>         pf_queue;
    std::unordered_set<llama_expert_key> pf_wanted;
    int64_t                              pf_inflight = 0;
    int                                  pf_limit    = 16;

    // mtx held
    void pump() {
        while (pf_inflight < pf_limit && !pf_queue.empty()) {
            const llama_expert_key key = pf_queue.front();
            pf_queue.pop_front();
            if (pf_wanted.erase(key) == 0) {
                continue; // cancelled
            }
            if (t1->find(key) != nullptr) {
                continue; // demanded meanwhile
            }
            llama_expert_ram_cache::entry * e = start_load(key);
            if (e == nullptr) {
                st.prefetch_dropped++;
                continue;
            }
            e->prefetched = true;
            if (e->state == llama_expert_ram_cache::LOADING) {
                e->pf_loading = true;
                pf_inflight++;
            }
            st.prefetches++;
        }
    }

    // T2 writes, done by one background thread
    struct write_job {
        llama_expert_key    key;
        llama_expert_layout layout;
        uint8_t *           buf;
    };
    std::deque<write_job> writes;
    uint64_t              pending_write_bytes = 0;
    bool                  writer_busy         = false;
    bool                  writer_stop         = false;
    std::thread           writer;

    std::shared_ptr<llama_expert_host_allocator> bounce_alloc = llama_expert_default_allocator();

    // the layout of an expert read from the GGUF: each part's aligned range back to back, data inside it
    void gguf_layout(const llama_expert_layer & layer, int32_t expert, llama_expert_layout & layout, std::vector<llama_expert_io_read> & reads) const {
        layout = {};
        reads.clear();
        for (const auto & p : layer.parts) {
            const uint64_t off = p.offset + (uint64_t) expert * p.expert_stride;
            uint64_t a_off = 0;
            uint64_t a_len = 0;
            llama_expert_io_align_range(off, p.expert_nbytes, a_off, a_len);

            layout.data_off.push_back(layout.total + (off - a_off));
            layout.nbytes.push_back(p.expert_nbytes);

            llama_expert_io_read rd;
            rd.fd     = fds[p.file];
            rd.offset = a_off;
            rd.nbytes = a_len;
            rd.dst    = (void *) (uintptr_t) layout.total; // offset for now, rebased onto the entry memory later
            rd.nbytes_min = (size_t) ((off - a_off) + p.expert_nbytes); // the data, not the aligned tail
            reads.push_back(rd);

            layout.total += a_len;
        }
    }

    // copy an evicted expert into a compact bounce buffer and queue it for T2; mtx held
    void on_evict(const llama_expert_ram_cache::entry & e) {
        st.evictions_ram++;
        if (e.prefetched) {
            st.prefetch_wasted++;
            st.prefetch_wasted_bytes += e.mem_size;
        }
        if (!t2 || t2->find(e.key, false) != nullptr) {
            return;
        }
        const llama_expert_layout blob = llama_expert_layout::compact(e.layout.nbytes);
        if (pending_write_bytes + blob.total > params.max_pending_write_bytes) {
            st.write_drops++;
            return;
        }
        auto * buf = (uint8_t *) bounce_alloc->alloc(blob.total);
        if (buf == nullptr) {
            st.write_drops++;
            return;
        }
        for (size_t k = 0; k < blob.nbytes.size(); ++k) {
            memcpy(buf + blob.data_off[k], e.mem + e.layout.data_off[k], blob.nbytes[k]);
            const uint64_t pad = llama_expert_io_align_up(blob.nbytes[k]) - blob.nbytes[k];
            if (pad > 0) {
                memset(buf + blob.data_off[k] + blob.nbytes[k], 0, pad);
            }
        }
        writes.push_back({ e.key, blob, buf });
        pending_write_bytes += blob.total;
        cv.notify_all();
    }

    void writer_loop() {
        std::unique_lock<std::mutex> lock(mtx);
        for (;;) {
            cv.wait(lock, [this] { return writer_stop || !writes.empty(); });
            if (writes.empty()) {
                return;
            }
            write_job job = writes.front();
            writes.pop_front();
            writer_busy = true;

            uint64_t offset    = 0;
            uint64_t n_evicted = 0;
            const bool have_space = t2->find(job.key, false) == nullptr && t2->reserve(job.layout.total, offset, n_evicted);
            st.evictions_blob += n_evicted;

            int err = 0;
            if (have_space) {
                lock.unlock();
                err = llama_expert_pwrite_full(t2->fd(), job.buf, job.layout.total, offset);
                lock.lock();
                if (err == 0 && t2->find(job.key, false) == nullptr) {
                    t2->commit(job.key, offset, job.layout);
                    st.writes_blob++;
                    st.bytes_written += job.layout.total;
                } else {
                    t2->release(offset, job.layout.total);
                    if (err != 0) {
                        LLAMA_LOG_WARN("%s: expert blob write failed: %s\n", __func__, strerror(-err));
                        st.write_drops++;
                    }
                }
            } else {
                st.write_drops++;
            }

            pending_write_bytes -= job.layout.total;
            bounce_alloc->free(job.buf, job.layout.total);
            writer_busy = false;
            cv.notify_all();
        }
    }

    // referenced mode: host address of expert 0 of each part, per catalog layer (empty if the layer is not referenced)
    std::vector<std::vector<const uint8_t *>> ref_parts;

    void init_referenced() {
        if (!params.host_tensor_data) {
            return;
        }
        ref_parts.resize(catalog.layers.size());
        size_t n_ref = 0;
        bool   file_backed = true;
        for (size_t li = 0; li < catalog.layers.size(); ++li) {
            std::vector<const uint8_t *> addrs;
            for (const auto & part : catalog.layers[li].parts) {
                const uint8_t * a = params.host_tensor_data(part.name);
                if (a == nullptr) {
                    addrs.clear();
                    break;
                }
                addrs.push_back(a);
                const uint8_t * end = a + (uint64_t) catalog.layers[li].n_expert * part.expert_stride;
                file_backed = file_backed && std::any_of(params.file_mappings.begin(), params.file_mappings.end(),
                        [&](const std::pair<const uint8_t *, size_t> & m) { return a >= m.first && end <= m.first + m.second; });
            }
            n_ref += addrs.empty() ? 0 : 1;
            ref_parts[li] = std::move(addrs);
        }
        t1->set_mapped_file_backed(n_ref > 0 && file_backed);
        if (n_ref > 0) {
            LLAMA_LOG_INFO("%s: T1 references the model's experts of %zu layers (%s), no copy\n", __func__, n_ref,
                    file_backed ? "mmap'd" : "in RAM");
        }
    }

    const std::vector<const uint8_t *> * referenced(const llama_expert_layer & layer) const {
        if (ref_parts.empty()) {
            return nullptr;
        }
        const size_t li = (size_t) (&layer - catalog.layers.data());
        return li < ref_parts.size() && !ref_parts[li].empty() ? &ref_parts[li] : nullptr;
    }

    // referenced mode: the entry points at the expert's bytes in the model, READY at once; mmap'd pages are read ahead
    // by the kernel (a CPU touching a page that has not arrived yet waits for it, like any mmap'd weight); mtx held
    llama_expert_ram_cache::entry * start_referenced(llama_expert_key key, const llama_expert_layer & layer, int32_t expert,
            const std::vector<const uint8_t *> & addrs) {
        std::vector<const uint8_t *> a(addrs.size());
        const uint8_t * base = nullptr;
        for (size_t k = 0; k < addrs.size(); ++k) {
            a[k] = addrs[k] + (uint64_t) expert * layer.parts[k].expert_stride;
            base = base == nullptr || a[k] < base ? a[k] : base;
        }
        llama_expert_layout layout;
        for (size_t k = 0; k < a.size(); ++k) {
            layout.data_off.push_back((uint64_t) (a[k] - base));
            layout.nbytes.push_back(layer.parts[k].expert_nbytes);
            layout.total += layer.parts[k].expert_nbytes;
        }
        llama_expert_ram_cache::entry * e = t1->insert(key, layout,
                [this](const llama_expert_ram_cache::entry & v) { on_evict(v); }, const_cast<uint8_t *>(base));
        if (e == nullptr) {
            return nullptr;
        }
#if defined(__linux__)
        if (t1->mapped_file_backed()) {
            const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
            for (size_t k = 0; k < a.size(); ++k) {
                const uintptr_t b = (uintptr_t) a[k] & ~(pg - 1);
                const uintptr_t x = (uintptr_t) a[k] + layout.nbytes[k];
                madvise((void *) b, x - b, MADV_WILLNEED);
            }
        }
#endif
        e->source = LLAMA_EXPERT_TIER_GGUF;
        e->state  = llama_expert_ram_cache::READY;
        st.loads_gguf++;
        st.bytes_gguf += layout.total;
        return e;
    }

    // start loading key into T1; mtx held; returns nullptr if T1 has no room
    llama_expert_ram_cache::entry * start_load(llama_expert_key key) {
        const int32_t il     = llama_expert_key_il(key);
        const int32_t expert = llama_expert_key_expert(key);

        const llama_expert_layer * layer = catalog.layer(il);
        GGML_ASSERT(layer != nullptr && expert >= 0 && expert < layer->n_expert);

        llama_expert_layout               layout;
        std::vector<llama_expert_io_read> reads;
        llama_expert_tier                 source = LLAMA_EXPERT_TIER_GGUF;

        llama_expert_blob_cache::blob * blob = t2 ? t2->find(key, true) : nullptr;
        if (blob != nullptr) {
            source = LLAMA_EXPERT_TIER_BLOB;
            layout = blob->layout;
            llama_expert_io_read rd;
            rd.fd     = t2->fd();
            rd.offset = blob->offset;
            rd.nbytes = layout.total;
            rd.dst    = nullptr;
            reads.push_back(rd);
        } else if (const auto * addrs = referenced(*layer)) {
            return start_referenced(key, *layer, expert, *addrs);
        } else {
            gguf_layout(*layer, expert, layout, reads);
        }

        llama_expert_ram_cache::entry * e = t1->insert(key, layout,
                [this](const llama_expert_ram_cache::entry & v) { on_evict(v); });
        if (e == nullptr) {
            return nullptr;
        }
        e->source = source;

        if (source == LLAMA_EXPERT_TIER_BLOB) {
            reads[0].dst = e->mem;
            // the entry may have been evicted by insert() above; look the blob up again
            blob = t2->find(key, false);
            if (blob == nullptr) {
                // evicted from T2 while making room in T1 cannot happen (T2 evicts only on write), but stay safe
                t1->erase(e);
                return start_load(key);
            }
            blob->readers++;
        } else {
            for (auto & rd : reads) {
                rd.dst = e->mem + (uintptr_t) rd.dst;
            }
        }

        n_loads_inflight++;
        const uint64_t nbytes = layout.total;
        io->submit(std::move(reads), [this, key, source, nbytes](int err) { finish_load(key, source, nbytes, err); });
        return e;
    }

    void finish_load(llama_expert_key key, llama_expert_tier source, uint64_t nbytes, int err) {
        std::lock_guard<std::mutex> lock(mtx);
        llama_expert_ram_cache::entry * e = t1->find(key);
        GGML_ASSERT(e != nullptr && e->state == llama_expert_ram_cache::LOADING);

        if (source == LLAMA_EXPERT_TIER_BLOB) {
            llama_expert_blob_cache::blob * blob = t2->find(key, false);
            GGML_ASSERT(blob != nullptr && blob->readers > 0);
            blob->readers--;
        }

        if (e->pf_loading) {
            e->pf_loading = false;
            pf_inflight--;
        }
        if (err != 0) {
            LLAMA_LOG_ERROR("%s: failed to load expert %d/%d: %s\n", __func__,
                    llama_expert_key_il(key), llama_expert_key_expert(key), strerror(-err));
            e->state = llama_expert_ram_cache::FAILED;
            st.failures++;
            if (e->refs == 0) {
                t1->erase(e);
            }
        } else {
            e->state = llama_expert_ram_cache::READY;
            if (source == LLAMA_EXPERT_TIER_BLOB) {
                st.loads_blob++;
                st.bytes_blob += nbytes;
            } else {
                st.loads_gguf++;
                st.bytes_gguf += nbytes;
            }
        }
        n_loads_inflight--;
        cv.notify_all();
    }

    void unref(llama_expert_ram_cache::entry * e) {
        GGML_ASSERT(e->refs > 0);
        e->refs--;
        if (e->refs == 0 && e->state == llama_expert_ram_cache::FAILED) {
            t1->erase(e);
        }
    }
};

//
// llama_expert_ref
//

llama_expert_ref::~llama_expert_ref() {
    release();
}

llama_expert_ref::llama_expert_ref(llama_expert_ref && other) noexcept
    : mgr_(other.mgr_), entry_(other.entry_), key_(other.key_) {
    other.mgr_   = nullptr;
    other.entry_ = nullptr;
}

llama_expert_ref & llama_expert_ref::operator=(llama_expert_ref && other) noexcept {
    if (this != &other) {
        release();
        mgr_   = other.mgr_;
        entry_ = other.entry_;
        key_   = other.key_;
        other.mgr_   = nullptr;
        other.entry_ = nullptr;
    }
    return *this;
}

void llama_expert_ref::release() {
    if (entry_ != nullptr) {
        auto & p = *mgr_->pimpl;
        std::lock_guard<std::mutex> lock(p.mtx);
        p.unref(entry_);
        entry_ = nullptr;
        mgr_   = nullptr;
    }
}

bool llama_expert_ref::wait() {
    if (entry_ == nullptr) {
        return false;
    }
    auto & p = *mgr_->pimpl;
    std::unique_lock<std::mutex> lock(p.mtx);
    p.cv.wait(lock, [this] { return entry_->state != llama_expert_ram_cache::LOADING; });
    return entry_->state == llama_expert_ram_cache::READY;
}

bool llama_expert_ref::ready() const {
    if (entry_ == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mgr_->pimpl->mtx);
    return entry_->state == llama_expert_ram_cache::READY;
}

int32_t llama_expert_ref::il() const {
    return llama_expert_key_il(key_);
}

int32_t llama_expert_ref::expert() const {
    return llama_expert_key_expert(key_);
}

// the layout and memory of a pinned READY entry do not change, so these need no lock
size_t llama_expert_ref::n_parts() const {
    return entry_ ? entry_->layout.nbytes.size() : 0;
}

const uint8_t * llama_expert_ref::data(size_t k) const {
    return entry_->mem + entry_->layout.data_off.at(k);
}

uint64_t llama_expert_ref::nbytes(size_t k) const {
    return entry_->layout.nbytes.at(k);
}

llama_expert_tier llama_expert_ref::source() const {
    return entry_ ? entry_->source : LLAMA_EXPERT_TIER_NONE;
}

//
// llama_expert_residency
//

llama_expert_residency::llama_expert_residency(llama_expert_catalog catalog, const llama_expert_residency_params & params)
    : pimpl(std::make_unique<impl>()) {
    auto & p = *pimpl;
    p.catalog = std::move(catalog);
    p.params  = params;

    if (params.ram_size == 0) {
        throw std::runtime_error("expert residency: the RAM tier needs a non-zero budget");
    }

    for (const auto & path : p.catalog.files) {
        bool is_direct = false;
        const int fd = llama_expert_io_open(path, params.direct_io, &is_direct);
        if (fd < 0) {
            for (int f : p.fds) {
                llama_expert_io_close(f);
            }
            throw std::runtime_error(format("expert residency: cannot open %s", path.c_str()));
        }
        p.fds.push_back(fd);
    }

    p.io = llama_expert_io::create(params.io_backend, params.io_threads, params.io_depth);
    if (!p.io) {
        for (int f : p.fds) {
            llama_expert_io_close(f);
        }
        throw std::runtime_error("expert residency: the requested I/O backend is not available");
    }

    p.t1 = std::make_unique<llama_expert_ram_cache>(params.ram_size, params.allocator);
    p.init_referenced();
    {
        // hybrid recency + router-score eviction (idea from kmbandy/llama.cpp, MIT); window 1 = plain SLRU
        int   window = 8;
        float decay  = 0.9f;
        if (const char * env = getenv("LLAMA_EXPERT_T1_SCORE_WINDOW")) {
            window = std::max(1, atoi(env));
        }
        if (const char * env = getenv("LLAMA_EXPERT_T1_SCORE_DECAY")) {
            decay = std::min(1.0f, std::max(0.0f, (float) atof(env)));
        }
        p.t1->set_score_policy(window, decay);
    }

    if (!params.blob_dir.empty() && params.blob_size > 0) {
        p.t2 = llama_expert_blob_cache::open(params.blob_dir, params.blob_size, params.direct_io);
        if (p.t2) {
            p.writer = std::thread([&p] { p.writer_loop(); });
        } else {
            LLAMA_LOG_WARN("%s: expert blob cache disabled\n", __func__);
        }
    }
}

llama_expert_residency::~llama_expert_residency() {
    auto & p = *pimpl;
    flush();
    if (p.writer.joinable()) {
        {
            std::lock_guard<std::mutex> lock(p.mtx);
            p.writer_stop = true;
        }
        p.cv.notify_all();
        p.writer.join();
    }
    p.io.reset();
    p.t1.reset();
    p.t2.reset();
    for (int fd : p.fds) {
        llama_expert_io_close(fd);
    }
}

const llama_expert_catalog & llama_expert_residency::catalog() const {
    return pimpl->catalog;
}

const llama_expert_residency_params & llama_expert_residency::params() const {
    return pimpl->params;
}

const char * llama_expert_residency::io_name() const {
    return pimpl->io->name();
}

std::vector<llama_expert_ref> llama_expert_residency::request(int32_t il, const int32_t * ids, size_t n_ids) {
    auto & p = *pimpl;
    std::vector<llama_expert_ref> refs(n_ids);

    std::lock_guard<std::mutex> lock(p.mtx);
    for (size_t i = 0; i < n_ids; ++i) {
        const llama_expert_key key = llama_expert_make_key(il, ids[i]);
        p.st.requests++;

        llama_expert_ram_cache::entry * e = p.t1->find(key);
        if (e != nullptr) {
            if (e->prefetched) {
                e->prefetched = false;
                p.st.prefetch_used++;
            }
            if (e->state == llama_expert_ram_cache::READY) {
                p.st.hits_ram++;
                p.t1->touch(e);
            } else {
                p.st.joins++;
            }
        } else {
            e = p.start_load(key);
            if (e == nullptr) {
                p.st.failures++;
                continue;
            }
        }

        e->refs++;
        refs[i].mgr_   = this;
        refs[i].entry_ = e;
        refs[i].key_   = key;
    }
    return refs;
}

llama_expert_ref llama_expert_residency::request(int32_t il, int32_t expert) {
    auto refs = request(il, &expert, 1);
    return std::move(refs[0]);
}

llama_expert_ref llama_expert_residency::try_pin(int32_t il, int32_t expert) {
    auto & p = *pimpl;
    llama_expert_ref ref;

    const llama_expert_key key = llama_expert_make_key(il, expert);
    std::lock_guard<std::mutex> lock(p.mtx);
    llama_expert_ram_cache::entry * e = p.t1->find(key);
    if (e == nullptr || e->state != llama_expert_ram_cache::READY) {
        return ref;
    }
    e->refs++;
    ref.mgr_   = this;
    ref.entry_ = e;
    ref.key_   = key;
    return ref;
}

size_t llama_expert_residency::prefetch(int32_t il, const int32_t * ids, size_t n_ids) {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    size_t n = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        const llama_expert_key key = llama_expert_make_key(il, ids[i]);
        if (p.t1->find(key) != nullptr || p.pf_wanted.count(key)) {
            continue;
        }
        p.pf_wanted.insert(key);
        p.pf_queue.push_back(key);
        p.st.prefetch_queued++;
        n++;
    }
    p.pump();
    return n;
}

size_t llama_expert_residency::cancel_prefetch(int32_t il, const int32_t * ids, size_t n_ids) {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    size_t n = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        n += p.pf_wanted.erase(llama_expert_make_key(il, ids[i]));
    }
    p.st.prefetch_cancelled += n;
    // keep the deque from growing without bound under heavy cancellation
    if (p.pf_wanted.empty()) {
        p.pf_queue.clear();
    }
    return n;
}

void llama_expert_residency::add_scores(int32_t il, const int32_t * ids, const float * w, size_t n) {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] < 0) {
            continue;
        }
        if (llama_expert_ram_cache::entry * e = p.t1->find(llama_expert_make_key(il, ids[i]))) {
            p.t1->add_score(e, w ? w[i] : 1.0f);
        }
    }
}

void llama_expert_residency::tick() {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    p.t1->tick();
}

void llama_expert_residency::pump_prefetch() {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    p.pump();
}

void llama_expert_residency::set_prefetch_limit(int n) {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    p.pf_limit = std::max(1, n);
}

void llama_expert_residency::flush() {
    auto & p = *pimpl;
    std::unique_lock<std::mutex> lock(p.mtx);
    p.cv.wait(lock, [&p] { return p.n_loads_inflight == 0 && p.writes.empty() && !p.writer_busy; });
}

llama_expert_residency_stats llama_expert_residency::stats() const {
    auto & p = *pimpl;
    std::lock_guard<std::mutex> lock(p.mtx);
    llama_expert_residency_stats s = p.st;
    s.ram_used    = p.t1->used();
    s.ram_budget  = p.t1->budget();
    s.ram_entries = p.t1->size();
    if (p.t2) {
        s.blob_used     = p.t2->used();
        s.blob_capacity = p.t2->capacity();
        s.blob_entries  = p.t2->size();
    }
    return s;
}

std::unique_ptr<llama_expert_residency> llama_expert_residency_init(const std::vector<std::string> & paths, const llama_expert_residency_params & params) {
    llama_expert_catalog cat = llama_expert_catalog::from_files(paths);
    if (cat.empty()) {
        return nullptr;
    }

    const uint64_t total = cat.total_bytes();
    const size_t   n_exp = cat.n_experts_total();
    auto mgr = std::make_unique<llama_expert_residency>(std::move(cat), params);

    const auto s = mgr->stats();
    LLAMA_LOG_INFO("%s: %zu MoE layers, %zu experts, %.2f GiB of expert weights\n", __func__,
            mgr->catalog().layers.size(), n_exp, total / 1073741824.0);
    LLAMA_LOG_INFO("%s: RAM tier %.2f GiB, blob tier %.2f GiB, I/O %s\n", __func__,
            s.ram_budget / 1073741824.0, s.blob_capacity / 1073741824.0, mgr->io_name());
    return mgr;
}
