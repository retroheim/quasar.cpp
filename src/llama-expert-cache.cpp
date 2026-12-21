#include "llama-expert-cache.h"

#include <cmath>

#include "llama-expert-io.h"
#include "llama-impl.h"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iterator>

#if !defined(_WIN32)
#   include <fcntl.h>
#   include <unistd.h>
#   include <sys/mman.h>
#endif

llama_expert_layout llama_expert_layout::compact(const std::vector<uint64_t> & part_nbytes) {
    llama_expert_layout l;
    for (uint64_t n : part_nbytes) {
        l.data_off.push_back(l.total);
        l.nbytes.push_back(n);
        l.total += llama_expert_io_align_up(n);
    }
    return l;
}

namespace {

struct aligned_host_allocator final : llama_expert_host_allocator {
    void * alloc(size_t nbytes) override {
#if defined(_WIN32)
        return _aligned_malloc(nbytes, LLAMA_EXPERT_IO_ALIGN);
#else
        void * p = nullptr;
        if (posix_memalign(&p, LLAMA_EXPERT_IO_ALIGN, nbytes) != 0) {
            return nullptr;
        }
        return p;
#endif
    }

    void free(void * ptr, size_t nbytes) override {
        GGML_UNUSED(nbytes);
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        ::free(ptr);
#endif
    }

    const char * name() const override { return "host"; }
};

} // namespace

std::shared_ptr<llama_expert_host_allocator> llama_expert_default_allocator() {
    return std::make_shared<aligned_host_allocator>();
}

//
// T1
//

llama_expert_ram_cache::llama_expert_ram_cache(uint64_t budget, std::shared_ptr<llama_expert_host_allocator> allocator)
    : budget_(budget), alloc_(allocator ? std::move(allocator) : llama_expert_default_allocator()) {
}

llama_expert_ram_cache::~llama_expert_ram_cache() {
    for (auto & [key, e] : map_) {
        if (e.refs > 0) {
            LLAMA_LOG_WARN("%s: expert %d/%d still has %d references\n", __func__,
                    llama_expert_key_il(key), llama_expert_key_expert(key), e.refs);
        }
        release(e);
    }
}

void llama_expert_ram_cache::release(entry & e) {
    if (!e.mapped) {
        alloc_->free(e.mem, e.mem_size);
        return;
    }
    if (!mapped_file_backed_) {
        return; // the model owns the memory
    }
#if defined(__linux__)
    // drop this process's pages of the expert: they stay in the page cache (clean, reclaimable) instead of the RSS
    // only whole pages inside the parts, the neighbouring experts may share the edge pages
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    for (size_t k = 0; k < e.layout.data_off.size(); ++k) {
        const uintptr_t b = ((uintptr_t) (e.mem + e.layout.data_off[k]) + pg - 1) & ~(pg - 1);
        const uintptr_t x = ((uintptr_t) (e.mem + e.layout.data_off[k] + e.layout.nbytes[k])) & ~(pg - 1);
        if (x > b) {
            madvise((void *) b, x - b, MADV_DONTNEED);
        }
    }
#endif
}

llama_expert_ram_cache::entry * llama_expert_ram_cache::find(llama_expert_key key) {
    auto it = map_.find(key);
    return it == map_.end() ? nullptr : &it->second;
}

void llama_expert_ram_cache::unlink(entry & e) {
    lru_[e.prot].erase(e.it);
    seg_bytes_[e.prot] -= e.mem_size;
}

void llama_expert_ram_cache::push_back(entry & e, bool prot) {
    e.prot = prot;
    e.it   = lru_[prot].insert(lru_[prot].end(), e.key);
    seg_bytes_[prot] += e.mem_size;
}

llama_expert_ram_cache::entry * llama_expert_ram_cache::insert(llama_expert_key key, const llama_expert_layout & layout, const evict_cb & on_evict, uint8_t * mapped_mem) {
    GGML_ASSERT(map_.find(key) == map_.end());

    const uint64_t need = layout.total;
    if (need == 0 || need > budget_) {
        return nullptr;
    }

    // pick victims first so that nothing is evicted if the entry cannot fit anyway
    if (used_ + need > budget_) {
        std::vector<entry *> victims;
        uint64_t freed = 0;
        for (int seg = 0; seg < 2 && used_ + need - freed > budget_; ++seg) {
            // a window of the least recently used eligible entries (not pinned, loaded) of the segment, refilled in
            // LRU order; the lowest-score entry of the window goes first
            std::vector<entry *> win;
            auto it = lru_[seg].begin();
            auto refill = [&]() {
                while ((int) win.size() < window_ && it != lru_[seg].end()) {
                    entry & v = map_.at(*it++);
                    if (v.refs == 0 && v.state == READY) {
                        win.push_back(&v);
                    }
                }
            };
            refill();
            while (!win.empty() && used_ + need - freed > budget_) {
                size_t best = 0;
                for (size_t i = 1; i < win.size(); ++i) {
                    if (score(*win[i]) < score(*win[best])) {
                        best = i;
                    }
                }
                victims.push_back(win[best]);
                freed += win[best]->mem_size;
                win.erase(win.begin() + best);
                refill();
            }
        }
        if (used_ + need - freed > budget_) {
            return nullptr;
        }
        for (entry * v : victims) {
            if (on_evict) {
                on_evict(*v);
            }
            erase(v);
        }
    }

    void * mem = mapped_mem ? (void *) mapped_mem : alloc_->alloc(need);
    if (mem == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to allocate %.1f MiB of %s memory\n", __func__, need / 1048576.0, alloc_->name());
        return nullptr;
    }

    entry & e = map_[key];
    e.key      = key;
    e.mem      = (uint8_t *) mem;
    e.mem_size = need;
    e.layout   = layout;
    e.state    = LOADING;
    e.mapped   = mapped_mem != nullptr;
    push_back(e, false);
    used_ += need;
    return &e;
}

void llama_expert_ram_cache::touch(entry * e) {
    unlink(*e);
    push_back(*e, true);

    // keep the protected segment within half the budget: demote its least recently used entries to probation
    while (seg_bytes_[1] > budget_/2 && lru_[1].size() > 1) {
        entry & d = map_.at(lru_[1].front());
        unlink(d);
        push_back(d, false);
    }
}

void llama_expert_ram_cache::add_score(entry * e, float w) {
    e->score      = score(*e) + w;
    e->score_tick = tick_;
}

float llama_expert_ram_cache::score(const entry & e) const {
    if (e.score == 0.0f || tick_ == e.score_tick) {
        return e.score;
    }
    return e.score * std::pow(decay_, (float) (tick_ - e.score_tick));
}

void llama_expert_ram_cache::erase(entry * e) {
    unlink(*e);
    used_ -= e->mem_size;
    release(*e);
    map_.erase(e->key);
}

//
// T2
//

int llama_expert_pwrite_full(int fd, const void * buf, uint64_t nbytes, uint64_t offset) {
#if defined(_WIN32)
    GGML_UNUSED(fd); GGML_UNUSED(buf); GGML_UNUSED(nbytes); GGML_UNUSED(offset);
    return -ENOSYS;
#else
    uint64_t done = 0;
    while (done < nbytes) {
        const ssize_t n = pwrite(fd, (const char *) buf + done, nbytes - done, (off_t) (offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (n == 0) {
            return -EIO;
        }
        done += (uint64_t) n;
    }
    return 0;
#endif
}

std::unique_ptr<llama_expert_blob_cache> llama_expert_blob_cache::open(const std::string & dir, uint64_t capacity, bool direct) {
#if defined(_WIN32)
    GGML_UNUSED(dir); GGML_UNUSED(capacity); GGML_UNUSED(direct);
    LLAMA_LOG_WARN("%s: the expert blob cache is not supported on this platform\n", __func__);
    return nullptr;
#else
    capacity &= ~(uint64_t) (LLAMA_EXPERT_IO_ALIGN - 1);
    if (dir.empty() || capacity == 0) {
        return nullptr;
    }

    static std::atomic<int> counter { 0 };
    const std::string path = dir + "/llama-expert-blobs-" + std::to_string((long long) getpid()) + "-" + std::to_string(counter++) + ".bin";

    int  fd        = -1;
    bool is_direct = false;
#   if defined(O_DIRECT)
    if (direct) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
        is_direct = fd >= 0;
    }
#   else
    GGML_UNUSED(direct);
#   endif
    if (fd < 0) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (fd < 0) {
        LLAMA_LOG_ERROR("%s: cannot create %s: %s\n", __func__, path.c_str(), strerror(errno));
        return nullptr;
    }
    // the file only lives as long as the process holds it
    unlink(path.c_str());

#   if defined(__linux__)
    // reserve the space up front so a full disk shows up now rather than as failed writes later
    const int ret = posix_fallocate(fd, 0, (off_t) capacity);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: cannot reserve %.1f GiB in %s: %s\n", __func__, capacity / 1073741824.0, dir.c_str(), strerror(ret));
        ::close(fd);
        return nullptr;
    }
#   else
    if (ftruncate(fd, (off_t) capacity) != 0) {
        ::close(fd);
        return nullptr;
    }
#   endif

    std::unique_ptr<llama_expert_blob_cache> c(new llama_expert_blob_cache());
    c->fd_       = fd;
    c->direct_   = is_direct;
    c->capacity_ = capacity;
    c->free_[0]  = capacity;
    return c;
#endif
}

llama_expert_blob_cache::~llama_expert_blob_cache() {
#if !defined(_WIN32)
    if (fd_ >= 0) {
        ::close(fd_);
    }
#endif
}

llama_expert_blob_cache::blob * llama_expert_blob_cache::find(llama_expert_key key, bool touch) {
    auto it = map_.find(key);
    if (it == map_.end()) {
        return nullptr;
    }
    if (touch) {
        lru_.splice(lru_.end(), lru_, it->second.it);
    }
    return &it->second;
}

bool llama_expert_blob_cache::alloc_extent(uint64_t nbytes, uint64_t & offset) {
    for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (it->second >= nbytes) {
            offset = it->first;
            const uint64_t rest = it->second - nbytes;
            free_.erase(it);
            if (rest > 0) {
                free_[offset + nbytes] = rest;
            }
            used_ += nbytes;
            return true;
        }
    }
    return false;
}

void llama_expert_blob_cache::free_extent(uint64_t offset, uint64_t nbytes) {
    used_ -= nbytes;
    auto next = free_.lower_bound(offset);
    // merge with the following extent
    if (next != free_.end() && offset + nbytes == next->first) {
        nbytes += next->second;
        next = free_.erase(next);
    }
    // merge with the preceding extent
    if (next != free_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == offset) {
            prev->second += nbytes;
            return;
        }
    }
    free_[offset] = nbytes;
}

bool llama_expert_blob_cache::reserve(uint64_t nbytes, uint64_t & offset, uint64_t & n_evicted) {
    n_evicted = 0;
    nbytes = llama_expert_io_align_up(nbytes);
    if (nbytes > capacity_) {
        return false;
    }
    while (!alloc_extent(nbytes, offset)) {
        // evict the least recently used blob without readers
        auto it = lru_.begin();
        while (it != lru_.end() && map_.at(*it).readers > 0) {
            ++it;
        }
        if (it == lru_.end()) {
            return false;
        }
        const llama_expert_key victim = *it;
        const blob & b = map_.at(victim);
        free_extent(b.offset, b.layout.total);
        lru_.erase(it);
        map_.erase(victim);
        n_evicted++;
    }
    return true;
}

void llama_expert_blob_cache::commit(llama_expert_key key, uint64_t offset, const llama_expert_layout & layout) {
    GGML_ASSERT(map_.find(key) == map_.end());
    blob & b = map_[key];
    b.offset = offset;
    b.layout = layout;
    b.it     = lru_.insert(lru_.end(), key);
}

void llama_expert_blob_cache::release(uint64_t offset, uint64_t nbytes) {
    free_extent(offset, llama_expert_io_align_up(nbytes));
}
