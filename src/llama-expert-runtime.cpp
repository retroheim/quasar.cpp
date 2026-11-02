#include "llama-expert-runtime.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

//
// pinned T1 allocator
//

namespace {

// one pinned host buffer, first-fit with coalescing free extents
struct pinned_arena_allocator final : llama_expert_host_allocator {
    ggml_backend_buffer_t buf  = nullptr;
    uint8_t *             base = nullptr;
    size_t                size = 0;

    std::mutex                   mtx;
    std::map<size_t, size_t>     free_; // offset -> length

    ~pinned_arena_allocator() override {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
    }

    void * alloc(size_t nbytes) override {
        const size_t n = llama_expert_io_align_up(nbytes);
        std::lock_guard<std::mutex> lock(mtx);
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < n) {
                continue;
            }
            const size_t off = it->first;
            const size_t rem = it->second - n;
            free_.erase(it);
            if (rem > 0) {
                free_.emplace(off + n, rem);
            }
            return base + off;
        }
        return nullptr;
    }

    void free(void * ptr, size_t nbytes) override {
        if (ptr == nullptr) {
            return;
        }
        size_t off = (uint8_t *) ptr - base;
        size_t n   = llama_expert_io_align_up(nbytes);
        std::lock_guard<std::mutex> lock(mtx);
        auto next = free_.lower_bound(off);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) {
                off = prev->first;
                n  += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && off + n == next->first) {
            n += next->second;
            free_.erase(next);
        }
        free_.emplace(off, n);
    }

    const char * name() const override {
        return "pinned";
    }
};

} // namespace

std::shared_ptr<llama_expert_host_allocator> llama_expert_pinned_allocator(ggml_backend_buffer_type_t host_buft, size_t size) {
    if (host_buft == nullptr || size == 0) {
        return nullptr;
    }
    // slack for alignment and fragmentation; CUDA MMQ also reads a little past the end of a matrix
    const size_t total = size + size/16 + (32u << 20);

    auto a = std::make_shared<pinned_arena_allocator>();
    a->buf = ggml_backend_buft_alloc_buffer(host_buft, total);
    if (a->buf == nullptr) {
        return nullptr;
    }
    uint8_t * raw = (uint8_t *) ggml_backend_buffer_get_base(a->buf);
    a->base = (uint8_t *) (((uintptr_t) raw + LLAMA_EXPERT_IO_ALIGN - 1) & ~(uintptr_t) (LLAMA_EXPERT_IO_ALIGN - 1));
    const size_t skew   = a->base - raw;
    const size_t tail   = 1u << 20; // never handed out: over-reads at the end stay inside the buffer
    a->size = total - skew - tail;
    a->free_.emplace(0, a->size);
    return a;
}

//
// runtime
//

namespace {

constexpr size_t T0_PART_ALIGN = 256;
constexpr size_t T0_TAIL_PAD   = 1u << 20; // CUDA MMQ reads past the end of the last matrix

constexpr float HEAT_DECAY   = 0.9f;
constexpr float HEAT_MARGIN  = 1.25f; // a candidate must be this much hotter than the coldest resident to replace it

size_t align_up(size_t n, size_t a) {
    return (n + a - 1) / a * a;
}

} // namespace

struct llama_expert_runtime::impl {
    struct part_binding {
        int32_t       part     = -1;      // index in llama_expert_layer::parts
        ggml_tensor * experts  = nullptr; // placeholder `as`
        ggml_tensor * table    = nullptr; // I64 [n_expert] in device memory
        size_t        slot_off = 0;       // offset of this part inside a T0 slot
        uint64_t      nbytes   = 0;       // bytes of one expert of this part
        std::vector<int64_t> mirror;      // host copy of the table
    };

    struct layer_rt {
        int32_t il       = -1;
        int32_t dev      = -1; // index into devices
        int32_t n_expert = 0;

        std::vector<part_binding> parts;

        std::vector<int32_t> slot_of; // expert -> T0 slot, -1 if not in T0
        std::vector<float>   heat;

        std::vector<llama_expert_ref> pins; // resident mode: every expert, by id

        ggml_tensor * ids_buf  = nullptr; // persistent I32 [n_used_max, n_ubatch] on the layer's device
        ggml_tensor * ids_node = nullptr; // the copy node of the graph built last
        int64_t       ids_n    = 0;       // ids in ids_node

        bool dirty = false;
    };

    struct pending_upload {
        int32_t          layer = -1; // index into layers
        int32_t          expert = -1;
        int32_t          slot   = -1;
        llama_expert_ref ref;        // sync mode: keeps the T1 source pinned until the upload is done
    };

    struct device_rt {
        ggml_backend_dev_t dev    = nullptr;
        ggml_backend_ptr   upload;            // own backend instance (own stream) for T0 uploads
        ggml_context_ptr   ctx;               // pool + tables + id buffers
        ggml_backend_buffer_ptr buf;
        ggml_tensor *      pool   = nullptr;  // I8 [n_slots*slot_bytes + pad]
        size_t             slot_bytes = 0;
        int32_t            n_slots    = 0;

        std::vector<int64_t> slot_owner;      // (layer << 32 | expert), -1 = free
        std::vector<int32_t> free_slots;
        std::vector<pending_upload> inflight;

        std::vector<pending_upload> staged;   // sync mode: candidates loading into T1, no slot yet
        uint64_t                    staged_bytes = 0;
    };

    const llama_model &      model;
    llama_expert_residency & mgr;

    bool     sync         = false;
    uint32_t n_ubatch     = 0;
    uint64_t max_upload   = 512ull << 20; // bytes uploaded per device per batch
    uint64_t staging_limit = 0;            // sync mode: T1 bytes a device may pin for candidates that are still loading

    std::vector<device_rt> devices;
    std::vector<layer_rt>  layers;
    std::vector<int32_t>   layer_of_il; // il -> index into layers, -1 if unbound

    ggml_context_ptr ctx_meta; // placeholders (no data of their own)

    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> bindings; // model expert tensor -> (layer, part binding)

    std::vector<llama_expert_ref> held; // sync mode: T1 refs of the layer being computed

    llama_expert_runtime_stats st;

    impl(const llama_model & model, llama_expert_residency & mgr) : model(model), mgr(mgr) {}

    int64_t addr_t1(const llama_expert_ref & ref, const part_binding & pb) const {
        return (int64_t) (uintptr_t) ref.data(pb.part);
    }

    int64_t addr_t0(const device_rt & d, int32_t slot, const part_binding & pb) const {
        return (int64_t) (uintptr_t) ((char *) d.pool->data + (size_t) slot*d.slot_bytes + pb.slot_off);
    }

    void write_tables(layer_rt & L) {
        if (!L.dirty) {
            return;
        }
        for (auto & pb : L.parts) {
            ggml_backend_tensor_set(pb.table, pb.mirror.data(), 0, pb.mirror.size()*sizeof(int64_t));
        }
        L.dirty = false;
    }

    // the entry of expert e when it is not in T0
    void set_fallback(layer_rt & L, int32_t e) {
        for (auto & pb : L.parts) {
            pb.mirror[e] = (!sync && L.pins[e].valid()) ? addr_t1(L.pins[e], pb) : 0;
        }
        L.dirty = true;
    }

    void account_ids(layer_rt & L, const int32_t * ids, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= L.n_expert) {
                continue;
            }
            L.heat[e] += 1.0f;
            st.selections++;
            st.hits_t0 += L.slot_of[e] >= 0;
        }
    }

    void finish_uploads() {
        for (auto & d : devices) {
            if (d.inflight.empty()) {
                continue;
            }
            ggml_backend_synchronize(d.upload.get());
            for (auto & p : d.inflight) {
                layer_rt & L = layers[p.layer];
                L.slot_of[p.expert] = p.slot;
                for (auto & pb : L.parts) {
                    pb.mirror[p.expert] = addr_t0(d, p.slot, pb);
                }
                L.dirty = true;
                st.promotions++;
            }
            d.inflight.clear();
        }
    }

    // sync mode: a candidate must be in T1 to be uploaded; one that is not yet is requested now (staged, pinned while
    // it loads) and uploaded in a later batch, within a share of T1 so the layers still find room for their experts
    llama_expert_ref take_source(device_rt & d, int32_t li, int32_t e, uint64_t nbytes, bool & staged) {
        staged = false;
        layer_rt & L = layers[li];
        if (!sync) {
            return {};
        }
        for (size_t i = 0; i < d.staged.size(); ++i) {
            if (d.staged[i].layer == li && d.staged[i].expert == e) {
                if (!d.staged[i].ref.ready()) {
                    staged = true;
                    return {};
                }
                llama_expert_ref ref = std::move(d.staged[i].ref);
                d.staged_bytes -= nbytes;
                d.staged.erase(d.staged.begin() + i);
                return ref;
            }
        }
        llama_expert_ref ref = mgr.request(L.il, e);
        if (!ref.valid() || ref.ready()) {
            return ref;
        }
        if (d.staged_bytes + nbytes <= staging_limit) {
            pending_upload p;
            p.layer  = li;
            p.expert = e;
            p.ref    = std::move(ref);
            d.staged.push_back(std::move(p));
            d.staged_bytes += nbytes;
            staged = true;
        }
        return {};
    }

    void plan_promotions(int32_t di) {
        device_rt & d = devices[di];
        if (d.n_slots == 0) {
            return;
        }

        struct cand { float heat; int32_t layer; int32_t expert; };
        std::vector<cand> cands;
        for (int32_t li = 0; li < (int32_t) layers.size(); ++li) {
            const layer_rt & L = layers[li];
            if (L.dev != di) {
                continue;
            }
            for (int32_t e = 0; e < L.n_expert; ++e) {
                if (L.slot_of[e] < 0 && L.heat[e] > 0.0f) {
                    cands.push_back({ L.heat[e], li, e });
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.heat > b.heat; });

        uint64_t budget = max_upload;
        for (const cand & c : cands) {
            layer_rt & L = layers[c.layer];
            uint64_t nbytes = 0;
            for (const auto & pb : L.parts) {
                nbytes += pb.nbytes;
            }
            if (nbytes > budget) {
                break;
            }

            // a slot: a free one, or the coldest resident if the candidate is clearly hotter
            int32_t cold_slot = -1;
            if (d.free_slots.empty()) {
                float cold_heat = 0.0f;
                for (int32_t s = 0; s < d.n_slots; ++s) {
                    const int64_t owner = d.slot_owner[s];
                    if (owner < 0) {
                        continue;
                    }
                    const float h = layers[owner >> 32].heat[owner & 0xffffffff];
                    if (cold_slot < 0 || h < cold_heat) {
                        cold_heat = h;
                        cold_slot = s;
                    }
                }
                if (cold_slot < 0 || c.heat <= HEAT_MARGIN*cold_heat + 1e-3f) {
                    break; // nothing colder left to replace
                }
            }

            // the T1 source of the upload
            pending_upload p;
            p.layer  = c.layer;
            p.expert = c.expert;
            if (sync) {
                bool staged = false;
                p.ref = take_source(d, c.layer, c.expert, nbytes, staged);
                if (!p.ref.valid()) {
                    continue; // loading into T1 (or no room), maybe next batch
                }
            } else if (!L.pins[c.expert].valid()) {
                continue;
            }

            if (cold_slot >= 0) {
                const int64_t owner = d.slot_owner[cold_slot];
                layer_rt & V = layers[owner >> 32];
                const int32_t ve = (int32_t) (owner & 0xffffffff);
                V.slot_of[ve] = -1;
                set_fallback(V, ve);
                d.slot_owner[cold_slot] = -1;
                st.demotions++;
                p.slot = cold_slot;
            } else {
                p.slot = d.free_slots.back();
                d.free_slots.pop_back();
            }

            d.slot_owner[p.slot] = ((int64_t) c.layer << 32) | (uint32_t) c.expert;
            budget -= nbytes;
            d.inflight.push_back(std::move(p));
        }

        // staged experts that cooled down are not worth keeping pinned
        for (size_t i = 0; i < d.staged.size(); ) {
            const pending_upload & p = d.staged[i];
            if (layers[p.layer].heat[p.expert] < 0.5f) {
                uint64_t nbytes = 0;
                for (const auto & pb : layers[p.layer].parts) {
                    nbytes += pb.nbytes;
                }
                d.staged_bytes -= nbytes;
                d.staged.erase(d.staged.begin() + i);
            } else {
                ++i;
            }
        }
    }

    void start_uploads() {
        for (auto & d : devices) {
            for (auto & p : d.inflight) {
                layer_rt & L = layers[p.layer];
                const llama_expert_ref & src = sync ? p.ref : L.pins[p.expert];
                for (auto & pb : L.parts) {
                    ggml_backend_tensor_set_async(d.upload.get(), d.pool, src.data(pb.part),
                            (size_t) p.slot*d.slot_bytes + pb.slot_off, pb.nbytes);
                    st.bytes_uploaded += pb.nbytes;
                }
            }
        }
    }
};

llama_expert_runtime::llama_expert_runtime(const llama_model & model, llama_expert_residency & mgr, uint64_t vram_size,
        bool t1_device_accessible, uint32_t n_ubatch)
    : pimpl(std::make_unique<impl>(model, mgr)) {
    auto & p = *pimpl;
    p.n_ubatch = n_ubatch;

    if (const char * env = getenv("LLAMA_EXPERT_UPLOAD_MIB")) {
        p.max_upload = (uint64_t) std::max(1, atoi(env)) << 20;
    }

    const llama_expert_catalog & cat = mgr.catalog();
    const uint32_t n_used_max = std::max<uint32_t>(1, model.hparams.n_expert_used());

    // model expert tensors by name
    std::unordered_map<std::string, const ggml_tensor *> by_name;
    for (const auto & [name, t] : model.tensors_by_name) {
        by_name.emplace(name, t);
    }

    // a dummy table MUL_MAT_ID to ask each device whether it supports tables for a part
    auto device_supports = [&](ggml_backend_dev_t dev, const llama_expert_part & part) {
        ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx_probe(ggml_init(ip));
        ggml_context * ctx = ctx_probe.get();
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, (ggml_type) part.type, part.ne[0], part.ne[1], part.ne[2]);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, part.ne[0], n_used_max, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used_max, 1);
        ggml_tensor * mm  = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_tensor * tab = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, part.ne[2]);
        ggml_mul_mat_id_set_expert_table(mm, tab);
        return ggml_backend_dev_supports_op(dev, mm);
    };

    // bind the layers
    std::map<ggml_backend_dev_t, int32_t> dev_index;
    p.layer_of_il.assign(model.hparams.n_layer_all, -1);

    for (const auto & cl : cat.layers) {
        if (cl.il < 0 || cl.il >= (int32_t) model.hparams.n_layer_all) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer(cl.il);
        if (dev == nullptr) {
            continue;
        }
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!is_cpu && !t1_device_accessible) {
            continue; // the GPU could not read T1
        }

        impl::layer_rt L;
        L.il       = cl.il;
        L.n_expert = cl.n_expert;

        bool ok = true;
        for (int32_t k = 0; k < (int32_t) cl.parts.size() && ok; ++k) {
            const llama_expert_part & part = cl.parts[k];
            if (part.ne[2] != cl.n_expert || part.ne[3] != 1) {
                continue; // biases and scales: not read by MUL_MAT_ID
            }
            auto it = by_name.find(part.name);
            if (it == by_name.end()) {
                continue; // not a tensor of this model instance (e.g. MTP layers not loaded)
            }
            if (!device_supports(dev, part)) {
                ok = false;
                break;
            }
            impl::part_binding pb;
            pb.part   = k;
            pb.nbytes = part.expert_nbytes;
            L.parts.push_back(std::move(pb));
        }
        if (!ok || L.parts.empty()) {
            continue;
        }

        auto [it, inserted] = dev_index.emplace(dev, (int32_t) p.devices.size());
        if (inserted) {
            impl::device_rt d;
            d.dev = dev;
            p.devices.push_back(std::move(d));
        }
        L.dev = it->second;
        L.slot_of.assign(L.n_expert, -1);
        L.heat.assign(L.n_expert, 0.0f);

        p.layer_of_il[cl.il] = (int32_t) p.layers.size();
        p.layers.push_back(std::move(L));
    }

    if (p.layers.empty()) {
        return;
    }

    // resident mode if T1 can keep every bound expert
    {
        uint64_t need = 0;
        for (const auto & L : p.layers) {
            const llama_expert_layer * cl = cat.layer(L.il);
            uint64_t per_expert = 0;
            for (const auto & part : cl->parts) {
                per_expert += llama_expert_io_align_up(part.expert_nbytes) + LLAMA_EXPERT_IO_ALIGN;
            }
            need += per_expert*L.n_expert;
        }
        const uint64_t budget = mgr.stats().ram_budget;
        p.sync = need > budget - budget/50;
        p.staging_limit = budget/8;
        LLAMA_LOG_INFO("%s: %zu expert layers bound on %zu device(s), %.2f MiB of experts, T1 %.2f MiB -> %s mode\n",
                __func__, p.layers.size(), p.devices.size(), need/1024.0/1024.0, budget/1024.0/1024.0,
                p.sync ? "sync" : "resident");
    }

    // device buffers: T0 pool, tables, id buffers; placeholders point into them
    p.ctx_meta.reset(ggml_init({ (p.layers.size()*4 + 4)*ggml_tensor_overhead(), nullptr, true }));

    for (int32_t di = 0; di < (int32_t) p.devices.size(); ++di) {
        auto & d = p.devices[di];

        // slot layout: the bound parts of one expert back to back
        size_t slot_bytes = 0;
        size_t n_tables   = 0;
        for (auto & L : p.layers) {
            if (L.dev != di) {
                continue;
            }
            size_t off = 0;
            for (auto & pb : L.parts) {
                pb.slot_off = off;
                off += align_up(pb.nbytes, T0_PART_ALIGN);
            }
            slot_bytes = std::max(slot_bytes, off);
            n_tables += L.parts.size() + 1;
        }
        d.slot_bytes = slot_bytes;
        d.n_slots    = slot_bytes > 0 ? (int32_t) std::min<uint64_t>(vram_size / slot_bytes, INT32_MAX) : 0;

        d.ctx.reset(ggml_init({ (n_tables + 2)*ggml_tensor_overhead(), nullptr, true }));
        d.pool = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_I8, (int64_t) d.n_slots*d.slot_bytes + T0_TAIL_PAD);
        ggml_format_name(d.pool, "expert_t0_pool.%s", ggml_backend_dev_name(d.dev));

        for (auto & L : p.layers) {
            if (L.dev != di) {
                continue;
            }
            for (auto & pb : L.parts) {
                pb.table = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_I64, L.n_expert);
                ggml_format_name(pb.table, "expert_table.%d.%d", L.il, pb.part);
                pb.mirror.assign(L.n_expert, 0);
            }
            L.ids_buf = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, n_used_max, std::max<uint32_t>(1, n_ubatch));
            ggml_format_name(L.ids_buf, "expert_ids.%d", L.il);
        }

        d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), ggml_backend_dev_buffer_type(d.dev)));
        if (!d.buf) {
            throw std::runtime_error(std::string("failed to allocate the expert T0 buffer on ") + ggml_backend_dev_name(d.dev));
        }
        // not WEIGHTS: the scheduler must neither offload these ops to another device nor treat the tables as host weights
        ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
        // id buffers start as -1 (no selection); the tables are written below
        ggml_backend_buffer_clear(d.buf.get(), 0xFF);

        d.upload.reset(ggml_backend_dev_init(d.dev, nullptr));
        if (!d.upload) {
            throw std::runtime_error(std::string("failed to create the expert upload backend on ") + ggml_backend_dev_name(d.dev));
        }

        d.slot_owner.assign(d.n_slots, -1);
        for (int32_t s = d.n_slots - 1; s >= 0; --s) {
            d.free_slots.push_back(s);
        }
        p.st.slots_total += d.n_slots;

        LLAMA_LOG_INFO("%s: %s: T0 %d slots of %.2f MiB (%.2f MiB)\n", __func__, ggml_backend_dev_name(d.dev),
                d.n_slots, d.slot_bytes/1024.0/1024.0, (double) d.n_slots*d.slot_bytes/1024.0/1024.0);
    }

    // placeholders: the shape and type of the model tensor, data inside the T0 buffer of the layer's device, never read
    for (int32_t li = 0; li < (int32_t) p.layers.size(); ++li) {
        auto & L = p.layers[li];
        auto & d = p.devices[L.dev];
        const llama_expert_layer * cl = cat.layer(L.il);
        for (int32_t bi = 0; bi < (int32_t) L.parts.size(); ++bi) {
            auto & pb = L.parts[bi];
            const llama_expert_part & part = cl->parts[pb.part];
            const ggml_tensor * w = by_name.at(part.name);

            ggml_tensor * t = ggml_new_tensor(p.ctx_meta.get(), w->type, GGML_MAX_DIMS, w->ne);
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                t->nb[i] = w->nb[i];
            }
            ggml_format_name(t, "%s.table_placeholder", w->name);
            t->buffer = d.buf.get();
            t->data   = d.pool->data;
            pb.experts = t;

            p.bindings.emplace(w, std::make_pair(li, bi));
        }
    }

    // resident mode: pin every expert in T1 now
    if (!p.sync) {
        for (auto & L : p.layers) {
            std::vector<int32_t> all(L.n_expert);
            for (int32_t e = 0; e < L.n_expert; ++e) {
                all[e] = e;
            }
            L.pins = mgr.request(L.il, all.data(), all.size());
        }
        bool ok = true;
        for (auto & L : p.layers) {
            for (auto & ref : L.pins) {
                ok = ok && ref.valid() && ref.wait();
            }
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: could not keep every expert in T1, switching to sync mode\n", __func__);
            for (auto & L : p.layers) {
                L.pins.clear();
            }
            p.sync = true;
        }
    }
    for (auto & L : p.layers) {
        if (L.pins.size() != (size_t) L.n_expert) {
            L.pins.resize(L.n_expert);
        }
        for (int32_t e = 0; e < L.n_expert; ++e) {
            p.set_fallback(L, e);
        }
        p.write_tables(L);
    }
}

llama_expert_runtime::~llama_expert_runtime() {
    if (!pimpl || pimpl->layers.empty()) {
        return;
    }
    for (auto & d : pimpl->devices) {
        if (d.upload) {
            ggml_backend_synchronize(d.upload.get());
        }
    }
    const auto s = stats();
    LLAMA_LOG_INFO("%s: %llu batches, %llu selections, T0 hit rate %.1f%%, %llu promotions, %llu demotions, %.2f MiB uploaded, "
            "%llu sync layers, %llu sync loads, %u/%u slots used\n", __func__,
            (unsigned long long) s.batches, (unsigned long long) s.selections,
            s.selections ? 100.0*s.hits_t0/s.selections : 0.0,
            (unsigned long long) s.promotions, (unsigned long long) s.demotions, s.bytes_uploaded/1024.0/1024.0,
            (unsigned long long) s.sync_layers, (unsigned long long) s.sync_loads, s.slots_used, s.slots_total);
}

bool llama_expert_runtime::empty() const {
    return pimpl->layers.empty();
}

bool llama_expert_runtime::sync_mode() const {
    return pimpl->sync;
}

bool llama_expert_runtime::bind(const ggml_tensor * w, ggml_tensor ** experts, ggml_tensor ** table) const {
    auto it = pimpl->bindings.find(w);
    if (it == pimpl->bindings.end()) {
        return false;
    }
    const auto & pb = pimpl->layers[it->second.first].parts[it->second.second];
    *experts = pb.experts;
    *table   = pb.table;
    return true;
}

ggml_tensor * llama_expert_runtime::observe_ids(ggml_context * ctx, int il, ggml_tensor * ids) {
    auto & p = *pimpl;
    if (il < 0 || il >= (int) p.layer_of_il.size() || p.layer_of_il[il] < 0) {
        return nullptr;
    }
    auto & L = p.layers[p.layer_of_il[il]];
    if (ids->type != GGML_TYPE_I32 || ids->ne[0] > L.ids_buf->ne[0] || ids->ne[1] > L.ids_buf->ne[1] ||
            ids->ne[2] != 1 || ids->ne[3] != 1) {
        L.ids_node = nullptr;
        L.ids_n    = 0;
        return nullptr;
    }
    ggml_tensor * dst = ggml_view_2d(ctx, L.ids_buf, ids->ne[0], ids->ne[1], ids->ne[0]*sizeof(int32_t), 0);
    L.ids_node = ggml_cpy(ctx, ids, dst);
    L.ids_n    = ggml_nelements(ids);
    return L.ids_node;
}

void llama_expert_runtime::begin_batch() {
    auto & p = *pimpl;
    if (p.layers.empty()) {
        return;
    }
    p.st.batches++;

    // the previous batch is done: its sync-mode T1 references can go
    p.held.clear();

    for (auto & L : p.layers) {
        for (auto & h : L.heat) {
            h *= HEAT_DECAY;
        }
    }

    // resident mode: the ids of the last ubatch, for promotion (sync mode counted them in eval)
    if (!p.sync) {
        std::vector<int32_t> ids;
        for (auto & L : p.layers) {
            if (L.ids_n <= 0) {
                continue;
            }
            ids.resize(L.ids_n);
            ggml_backend_tensor_get(L.ids_buf, ids.data(), 0, L.ids_n*sizeof(int32_t));
            p.account_ids(L, ids.data(), L.ids_n);
        }
    }

    p.finish_uploads();
    for (int32_t di = 0; di < (int32_t) p.devices.size(); ++di) {
        p.plan_promotions(di);
    }
    for (auto & L : p.layers) {
        p.write_tables(L);
    }
    p.start_uploads();

    uint32_t used = 0;
    for (const auto & d : p.devices) {
        used += d.n_slots - (uint32_t) d.free_slots.size();
    }
    p.st.slots_used = used;
}

bool llama_expert_runtime::eval_ask(const ggml_tensor * t) const {
    if (!pimpl->sync) {
        return false;
    }
    for (const auto & L : pimpl->layers) {
        if (L.ids_node == t) {
            return true;
        }
    }
    return false;
}

void llama_expert_runtime::eval(const ggml_tensor * t) {
    auto & p = *pimpl;
    impl::layer_rt * Lp = nullptr;
    for (auto & L : p.layers) {
        if (L.ids_node == t) {
            Lp = &L;
            break;
        }
    }
    if (Lp == nullptr) {
        return;
    }
    impl::layer_rt & L = *Lp;
    p.st.sync_layers++;

    // every earlier layer has finished: their T1 references can go
    p.held.clear();

    std::vector<int32_t> ids(L.ids_n);
    ggml_backend_tensor_get(L.ids_buf, ids.data(), 0, L.ids_n*sizeof(int32_t));
    p.account_ids(L, ids.data(), L.ids_n);

    std::vector<int32_t> missing;
    std::vector<bool>    seen(L.n_expert, false);
    for (int32_t e : ids) {
        if (e < 0 || e >= L.n_expert || seen[e]) {
            continue;
        }
        seen[e] = true;
        if (L.slot_of[e] < 0) {
            missing.push_back(e);
        }
    }

    if (!missing.empty()) {
        std::vector<llama_expert_ref> refs = p.mgr.request(L.il, missing.data(), missing.size());
        for (size_t i = 0; i < refs.size(); ++i) {
            if (!refs[i].valid() || !refs[i].wait()) {
                LLAMA_LOG_ERROR("%s: layer %d: expert %d could not be loaded into the T1 tier "
                        "(the RAM budget must hold the experts one layer selects)\n", __func__, L.il, missing[i]);
                GGML_ABORT("expert residency: T1 too small");
            }
            for (auto & pb : L.parts) {
                pb.mirror[missing[i]] = p.addr_t1(refs[i], pb);
            }
            p.st.sync_loads++;
        }
        L.dirty = true;
        p.write_tables(L);
        p.held = std::move(refs);
    }
}

llama_expert_runtime_stats llama_expert_runtime::stats() const {
    return pimpl->st;
}
