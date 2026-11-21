#include "llama-expert-runtime.h"

#include "llama-expert-prefetch.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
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
    ggml_backend_reg_t    reg  = nullptr; // the backend whose devices can read the arena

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

    // pinned memory of a backend with unified addressing: every device of that backend reads it through its host
    // addresses (CUDA: cudaMallocHost memory is portable and mapped under UVA), the CPU always can
    bool device_accessible(ggml_backend_dev_t dev) const override {
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return true;
        }
        return reg != nullptr && ggml_backend_dev_backend_reg(dev) == reg;
    }
};

} // namespace

std::shared_ptr<llama_expert_host_allocator> llama_expert_pinned_allocator(ggml_backend_dev_t dev, ggml_backend_buffer_type_t host_buft, size_t size) {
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
    a->reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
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

constexpr float HEAT_MARGIN  = 1.25f; // a candidate must be this much hotter than the coldest resident to replace it
constexpr float HEAT_ZC_MIN  = 0.05f; // stream mode: below this heat a zero-copy pin is released

constexpr int ID_RING = 8; // id readbacks in flight per device before end_ubatch consumes them early

size_t align_up(size_t n, size_t a) {
    return (n + a - 1) / a * a;
}

} // namespace

struct llama_expert_runtime::impl {
    struct part_binding {
        int32_t       part        = -1;      // index in llama_expert_layer::parts
        ggml_tensor * experts     = nullptr; // device branch placeholder `as`
        ggml_tensor * cpu_experts = nullptr; // stream mode: CPU miss branch placeholder
        ggml_tensor * table       = nullptr; // I64 [n_expert] in device memory
        size_t        slot_off    = 0;       // offset of this part inside a T0 slot
        uint64_t      nbytes      = 0;       // bytes of one expert of this part
        std::vector<int64_t> mirror;         // host copy of the table

        // slot-remap flavor: `experts` views the T0 pool as an array of slots, `host_experts` aliases the model's pinned
        // expert tensor as device memory
        ggml_tensor *          host_experts = nullptr;
        ggml_backend_buffer_ptr alias_buf;
        void *                 alias_base   = nullptr;
    };

    struct layer_rt {
        impl *    owner    = nullptr;
        int32_t   li       = -1; // index into layers
        int32_t   il       = -1;
        int32_t   dev      = -1; // index into devices
        int32_t   n_expert = 0;
        uint64_t  expert_bytes = 0;            // all bound parts of one expert
        ggml_type type     = GGML_TYPE_COUNT;  // type of the largest part, for the cost model

        std::vector<part_binding> parts;

        // slot-remap flavor: expert -> T0 slot (-1 = not in T0) and expert -> expert (-1 = in T0), as I32 [1, n_expert]
        bool                 remap = false;
        ggml_tensor *        remap_dev  = nullptr;
        ggml_tensor *        remap_host = nullptr;
        std::vector<int32_t> rd_m, rh_m; // host copies

        std::vector<int32_t> slot_of; // expert -> T0 slot, -1 if not in T0
        std::vector<float>   heat;
        std::vector<float>   uses;    // selections since the start, plus half of the saved counts (heat_file)

        // resident mode: every expert, by id; stream mode: the experts the device reads zero-copy in this batch
        std::vector<llama_expert_ref> pins;

        ggml_tensor * ids_buf  = nullptr; // view of the device's id buffer: I32 [n_used_max, n_ubatch]
        size_t        ids_off  = 0;       // byte offset of ids_buf in the device's id buffer
        ggml_tensor * ids_node = nullptr; // the copy node of the graph built last
        int64_t       ids_n    = 0;       // ids in ids_node

        // the router weights of the same selections (eviction score): F32 view of the device's weight buffer
        ggml_tensor * w_buf    = nullptr;
        size_t        w_off    = 0;
        ggml_tensor * w_node   = nullptr;
        int64_t       w_n      = 0;

        // graph build, stream mode
        ggml_tensor * ids_src = nullptr; // the selected experts of the graph built last
        ggml_tensor * fetch   = nullptr; // the fetch op of that graph

        std::vector<uint8_t> seen; // fetch op scratch

        // prefill route: the graph built last uploads busy misses into T0 scratch slots (device table from the fetch op)
        bool prefill = false;

        // prefetch: this layer's router (for the lookahead from earlier layers) and, for the graph built last, the
        // router weights of the selection and the lookahead predictions of later layers
        const ggml_tensor * router   = nullptr;
        const ggml_tensor * router_b = nullptr;
        ggml_tensor *       weights_src = nullptr;
        struct pred {
            ggml_tensor * top    = nullptr; // I32 [K, n_tokens]
            ggml_tensor * score  = nullptr; // F32 [1, K, n_tokens]
            int32_t       target = -1;      // index into layers
        };
        std::vector<pred> preds;

        // waves
        uint64_t      t1_bytes     = 0;       // T1 bytes of one expert as the RAM tier accounts it
        ggml_tensor * last_wave_mm = nullptr; // graph build: the last CPU wave matmul of the previous expert tensor

        bool dirty = false;

        bool on_device(int32_t e) const {
            return slot_of[e] >= 0 || pins[e].valid();
        }
    };

    // the inputs of one fetch op layout (userdata): src[0] ids, then the router weights if `weights`, then a (top, score)
    // pair per lookahead target; stable address
    struct fetch_ctx {
        layer_rt *           L       = nullptr;
        bool                 weights = false;
        std::vector<int32_t> targets;
    };

    // one wave of one expert tensor of a layer (userdata of a wave fetch op); stable address
    struct wave_ctx {
        layer_rt * L   = nullptr;
        int32_t    bi  = 0; // part binding
        int32_t    k   = 0; // wave
        int32_t    cap = 1; // experts per wave
    };

    struct pending_upload {
        int32_t          layer = -1; // index into layers
        int32_t          expert = -1;
        int32_t          slot   = -1;
        llama_expert_ref ref;        // stream mode: keeps the T1 source pinned until the upload is done
    };

    struct id_readback {
        int32_t              slot = -1;
        std::vector<int64_t> ids_n; // per layer of the device, ids copied
        std::vector<int64_t> w_n;   // per layer of the device, weights copied (0 = none)
    };

    struct device_rt {
        ggml_backend_dev_t dev    = nullptr;
        bool               is_cpu = false;
        bool               remap  = false;    // slot-remap flavor (no pointer tables on this device)
        int32_t            n_pools = 1;       // slot-remap flavor: the T0 budget of one physical device is split over this many
                                              // pools (a pool is one buffer binding, at most ~4 GiB); each pool is a device_rt
                                              // here, with its own layers (il % n_pools), slots, uploads and id buffers
        ggml_backend_ptr   upload;            // own backend instance (own stream) for T0 uploads
        ggml_context_ptr   ctx;               // pool + zero matrix + tables + id buffer
        ggml_backend_buffer_ptr buf;
        ggml_tensor *      pool   = nullptr;  // I8 [n_slots*slot_bytes + pad]
        ggml_context_ptr        pool_ctx;     // slot-remap flavor: the pool is its own buffer (one tensor, up to the device limit)
        ggml_backend_buffer_ptr pool_buf;
        ggml_tensor *      zero   = nullptr;  // stream mode, GPU: one expert part of zeros
        int64_t            zero_addr = 0;     // table entry of an expert the device branch does not compute
        size_t             slot_bytes = 0;
        int32_t            n_slots    = 0;
        int32_t            n_scratch  = 0;    // stream mode: slots after n_slots for in-graph uploads of prefill misses
        ggml_backend_ptr   upload_ib;         // own backend instance for those uploads (blocking, from the fetch op)

        std::vector<int32_t> layers;          // indices into layers, in device order

        ggml_tensor * ids_all  = nullptr;     // I32 [n_used_max, n_ubatch, n_layers of the device]
        size_t        ids_size = 0;           // bytes of ids_all
        ggml_tensor * w_all    = nullptr;     // F32 [n_used_max, n_ubatch, n_layers of the device]
        size_t        w_size   = 0;

        // id readbacks of the ubatches since the last begin_batch
        ggml_backend_buffer_ptr  ids_host;    // pinned ring of ID_RING copies of ids_all (GPU)
        std::vector<uint8_t>     ids_host_mem;// the ring in plain memory (CPU device, or no pinned host buffer type)
        std::vector<id_readback> readbacks;
        ggml_backend_t           readback_backend = nullptr;

        std::vector<int64_t> slot_owner;      // (layer << 32 | expert), -1 = free
        std::vector<int32_t> free_slots;
        std::vector<pending_upload> inflight;

        std::vector<pending_upload> staged;   // stream mode: candidates loading into T1, no slot yet
        uint64_t                    staged_bytes   = 0;
        uint64_t                    inflight_bytes = 0; // stream mode: T1 bytes pinned as sources of uploads in flight

        // ring slot: the ids, then the weights
        uint8_t * ring(int32_t slot) {
            uint8_t * base = ids_host ? (uint8_t *) ggml_backend_buffer_get_base(ids_host.get()) : ids_host_mem.data();
            return base + (size_t) slot*(ids_size + w_size);
        }
    };

    const llama_model &      model;
    llama_expert_residency & mgr;

    bool     stream       = false;
    uint32_t n_ubatch     = 0;
    uint32_t n_used_max   = 1;
    uint32_t remap_max_tokens = 16; // slot-remap flavor: graphs of more tokens read the model tensors (offload as before)
    // table flavor, resident mode: graphs of at least this many tokens read the model tensors (offload), 0 = never.
    // 32 is the CUDA backend's op offload batch size: a smaller graph would leave the matmul on the CPU
    uint32_t offload_min_tokens = 32;
    ggml_context_ptr ctx_views; // copy_experts: views of the T0 slot array and of the destination
    uint64_t max_upload   = 512ull << 20; // bytes uploaded per device per batch
    // recency-weighted heat: decayed per batch, so it tracks recent reuse rather than all-time frequency (upstream
    // #27861 found strong temporal reuse but no useful static hot set for large expert counts)
    float    heat_decay   = 0.9f;

    // warm start (the idea of InferSSD #194/#170, own implementation): the selections of each expert are saved at the
    // end (heat_file / LLAMA_EXPERT_HEAT_FILE) and seed the heat of the next start, so its first batch fills T0 with
    // the experts used most last time, and the stream mode starts loading them into T1
    std::string heat_file;
    bool        warm_pending = false; // the next promotions have no per-batch budget (the seeded heat)
    // hybrid heat: each selection adds 1 + score_gain * its router weight (LLAMA_EXPERT_SCORE_GAIN, 0 = counts only)
    float    score_gain   = 1.0f;
    // stream mode: misses whose router weight is below this are not computed (LLAMA_EXPERT_SKIP_MISS_WEIGHT, 0 = off)
    float    skip_weight  = 0.0f;
    uint32_t max_upload_per_layer = 0;    // promotions per layer per batch, 0 = n_used_max
    uint64_t staging_limit = 0;            // stream mode: T1 bytes a device may pin for candidates that are still loading
    uint64_t zc_budget     = 0;            // stream mode: T1 bytes pinned for zero-copy reads by the devices
    uint64_t zc_bytes      = 0;

    llama_expert_cost_model cost;
    int                     force_route = -1; // LLAMA_EXPERT_ROUTE=zero-copy|cpu overrides the zero-copy decisions

    // prefetch
    llama_expert_prefetch_params  pf;
    llama_expert_prefetch_tracker pf_tr;
    std::map<std::string, std::unique_ptr<fetch_ctx>> fetch_ctxs; // layout key -> ctx

    // prefill route
    uint32_t prefill_min_tokens = 32; // LLAMA_EXPERT_PREFILL_MIN_TOKENS
    int      force_prefill      = -1; // LLAMA_EXPERT_PREFILL_ROUTE=upload|cpu overrides the per-expert decisions

    std::vector<device_rt> devices;
    std::vector<layer_rt>  layers;
    std::vector<int32_t>   layer_of_il; // il -> index into layers, -1 if unbound

    ggml_context_ptr        ctx_meta; // placeholders (no data of their own)
    ggml_backend_buffer_ptr buf_cpu;  // stream mode: backing of the CPU branch placeholders, never read

    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> bindings; // model expert tensor -> (layer, part binding)

    std::vector<llama_expert_ref> cpu_held; // stream mode: T1 refs of the CPU miss branch of the layer computing

    uint64_t miss_room = 0; // stream mode: T1 bytes left for the experts of the CPU miss branch of one layer
    std::map<int64_t, std::unique_ptr<wave_ctx>> wave_ctxs; // (layer, part, wave) -> ctx; graphs keep pointers to them

    // experts per wave: what fits in the miss room, with slack for allocator fragmentation
    int32_t wave_cap(const layer_rt & L) const {
        if (L.t1_bytes == 0) {
            return INT32_MAX;
        }
        return (int32_t) std::max<uint64_t>(1, std::min<uint64_t>(INT32_MAX, (miss_room - miss_room/10) / L.t1_bytes));
    }

    // the selected experts of a ubatch that the device branch does not compute, in first-seen order
    static void collect_missing(layer_rt & L, const ggml_tensor * ids, std::vector<int32_t> & missing,
            std::vector<int32_t> * selected = nullptr) {
        missing.clear();
        if (selected) {
            selected->clear();
        }
        L.seen.assign(L.n_expert, 0);
        for (int64_t t = 0; t < ids->ne[1]; ++t) {
            for (int64_t k = 0; k < ids->ne[0]; ++k) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + k*ids->nb[0] + t*ids->nb[1]);
                if (e < 0 || e >= L.n_expert || L.seen[e]) {
                    continue;
                }
                L.seen[e] = 1;
                if (selected) {
                    selected->push_back(e);
                }
                if (!L.on_device(e)) {
                    missing.push_back(e);
                }
            }
        }
    }

    bool pf_skip(const layer_rt & L, const ggml_tensor * ids) const {
        return (double) ids->ne[0]*ids->ne[1] >= pf.prefill_theta*L.n_expert;
    }

    // start T2/T3 -> T1 loads for the experts predicted for the layers after L (fetch op, after the misses of L)
    void issue_prefetch(const fetch_ctx & fc, const ggml_tensor * dst) {
        layer_rt & L = *fc.L;
        const ggml_tensor * ids = dst->src[0];
        if (pf_skip(L, ids)) {
            return;
        }
        const uint32_t n_max = pf.max_per_layer > 0 ? pf.max_per_layer : 2*n_used_max;

        auto issue = [&](layer_rt & T, std::vector<int32_t> & list) {
            list.erase(std::remove_if(list.begin(), list.end(), [&T](int32_t e) { return T.on_device(e); }), list.end());
            if (list.empty()) {
                return;
            }
            st.pf_issued += mgr.prefetch(T.il, list.data(), list.size());
            pf_tr.record(T.li, list.data(), list.size());
        };

        // router lookahead (+ temporal score of the same target)
        int s = 1 + (fc.weights ? 1 : 0);
        for (size_t j = 0; j < fc.targets.size(); ++j, s += 2) {
            layer_rt & T = layers[fc.targets[j]];
            const ggml_tensor * top = dst->src[s];
            const ggml_tensor * sc  = dst->src[s + 1];
            std::vector<float> agg(T.n_expert, 0.0f);
            for (int64_t t = 0; t < top->ne[1]; ++t) {
                for (int64_t k = 0; k < top->ne[0]; ++k) {
                    const int32_t e = *(const int32_t *) ((const char *) top->data + k*top->nb[0] + t*top->nb[1]);
                    const float   v = *(const float *)   ((const char *) sc->data  + k*sc->nb[1]  + t*sc->nb[2]);
                    if (e >= 0 && e < T.n_expert && v >= pf.tau) {
                        agg[e] += pf.w_router*v;
                    }
                }
            }
            if (pf.temporal()) {
                for (int32_t e = 0; e < T.n_expert; ++e) {
                    const float h = pf_tr.temporal(T.li, e);
                    if (h >= pf.t_min) {
                        agg[e] += pf.w_temporal*h;
                    }
                }
            }
            std::vector<int32_t> list;
            for (int32_t e = 0; e < T.n_expert; ++e) {
                if (agg[e] > 0.0f) {
                    list.push_back(e);
                }
            }
            std::stable_sort(list.begin(), list.end(), [&agg](int32_t a, int32_t b) { return agg[a] > agg[b]; });
            if (list.size() > n_max) {
                list.resize(n_max);
            }
            issue(T, list);
        }

        // temporal: a layer t_depth ahead, wrapping into the first layers of the next token
        if (pf.temporal() && !layers.empty()) {
            layer_rt & T = layers[(L.li + pf.t_depth) % (int32_t) layers.size()];
            std::vector<int32_t> list = pf_tr.temporal_top(T.li, n_max, pf.t_min);
            issue(T, list);
        }
    }

    // heat file: "QXH1", u32 n_layers, then per layer i32 il, i32 n_expert, u64 expert_bytes, f32 uses[n_expert]
    bool load_heat() {
        FILE * f = fopen(heat_file.c_str(), "rb");
        if (f == nullptr) {
            LLAMA_LOG_INFO("%s: no expert heat file %s yet, it is written at the end\n", __func__, heat_file.c_str());
            return false;
        }
        bool ok = false;
        char magic[4] = {};
        uint32_t n_layers = 0;
        if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "QXH1", 4) == 0 && fread(&n_layers, sizeof(n_layers), 1, f) == 1 &&
                n_layers == layers.size()) {
            std::vector<std::vector<float>> uses(layers.size());
            ok = true;
            for (size_t li = 0; li < layers.size() && ok; ++li) {
                int32_t il = -1, n_expert = 0;
                uint64_t expert_bytes = 0;
                ok = fread(&il, sizeof(il), 1, f) == 1 && fread(&n_expert, sizeof(n_expert), 1, f) == 1 &&
                     fread(&expert_bytes, sizeof(expert_bytes), 1, f) == 1 &&
                     il == layers[li].il && n_expert == layers[li].n_expert && expert_bytes == layers[li].expert_bytes;
                if (ok) {
                    uses[li].resize(n_expert);
                    ok = fread(uses[li].data(), sizeof(float), n_expert, f) == (size_t) n_expert;
                }
            }
            if (ok) {
                for (size_t li = 0; li < layers.size(); ++li) {
                    for (int32_t e = 0; e < layers[li].n_expert; ++e) {
                        const float u = uses[li][e];
                        layers[li].uses[e] = std::isfinite(u) && u > 0.0f ? 0.5f*u : 0.0f; // older runs count half
                    }
                }
            }
        }
        fclose(f);
        if (!ok) {
            LLAMA_LOG_WARN("%s: expert heat file %s does not match this model's bound layers, ignored\n", __func__, heat_file.c_str());
        }
        return ok;
    }

    void save_heat() const {
        const std::string tmp = heat_file + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("%s: cannot write the expert heat file %s\n", __func__, tmp.c_str());
            return;
        }
        bool ok = fwrite("QXH1", 1, 4, f) == 4;
        const uint32_t n_layers = (uint32_t) layers.size();
        ok = ok && fwrite(&n_layers, sizeof(n_layers), 1, f) == 1;
        for (const auto & L : layers) {
            const uint64_t expert_bytes = L.expert_bytes;
            ok = ok && fwrite(&L.il, sizeof(L.il), 1, f) == 1 && fwrite(&L.n_expert, sizeof(L.n_expert), 1, f) == 1 &&
                 fwrite(&expert_bytes, sizeof(expert_bytes), 1, f) == 1 &&
                 fwrite(L.uses.data(), sizeof(float), L.n_expert, f) == (size_t) L.n_expert;
        }
        ok = (fclose(f) == 0) && ok;
        if (!ok || std::rename(tmp.c_str(), heat_file.c_str()) != 0) {
            LLAMA_LOG_WARN("%s: cannot write the expert heat file %s\n", __func__, heat_file.c_str());
            std::remove(tmp.c_str());
            return;
        }
        LLAMA_LOG_INFO("%s: expert heat saved to %s\n", __func__, heat_file.c_str());
    }

    // seed the heat from the saved selections (the most used expert gets 1, a fresh selection adds 1 and the seed decays
    // with the heat), so the first promotions fill T0 with the experts used most last time; the stream mode also starts
    // loading the hottest experts that fit in half of T1
    void warm_start() {
        if (!load_heat()) {
            return;
        }
        float u_max = 0.0f;
        for (const auto & L : layers) {
            for (float u : L.uses) {
                u_max = std::max(u_max, u);
            }
        }
        if (!(u_max > 0.0f)) {
            return;
        }
        struct cand { float u; int32_t li; int32_t e; };
        std::vector<cand> cands;
        for (auto & L : layers) {
            for (int32_t e = 0; e < L.n_expert; ++e) {
                L.heat[e] = L.uses[e]/u_max;
                if (L.uses[e] > 0.0f) {
                    cands.push_back({ L.uses[e], L.li, e });
                }
            }
        }
        warm_pending = true;
        size_t n_load = 0;
        if (stream) {
            std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.u > b.u; });
            uint64_t room = mgr.params().ram_size/2;
            std::vector<std::vector<int32_t>> per_layer(layers.size());
            for (const cand & c : cands) {
                const uint64_t nbytes = layers[c.li].expert_bytes;
                if (nbytes > room) {
                    break;
                }
                room -= nbytes;
                per_layer[c.li].push_back(c.e);
            }
            for (size_t li = 0; li < layers.size(); ++li) {
                if (!per_layer[li].empty()) {
                    n_load += mgr.prefetch(layers[li].il, per_layer[li].data(), per_layer[li].size());
                }
            }
        }
        LLAMA_LOG_INFO("%s: warm start from %s: %zu experts with saved selections%s\n", __func__, heat_file.c_str(), cands.size(),
                stream ? (", " + std::to_string(n_load) + " queued for T1").c_str() : "");
    }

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
        if (L.remap) {
            ggml_backend_tensor_set(L.remap_dev,  L.rd_m.data(), 0, L.rd_m.size()*sizeof(int32_t));
            ggml_backend_tensor_set(L.remap_host, L.rh_m.data(), 0, L.rh_m.size()*sizeof(int32_t));
            L.dirty = false;
            return;
        }
        for (auto & pb : L.parts) {
            ggml_backend_tensor_set(pb.table, pb.mirror.data(), 0, pb.mirror.size()*sizeof(int64_t));
        }
        L.dirty = false;
    }

    // the entry of expert e when it is not in T0
    void set_fallback(layer_rt & L, int32_t e) {
        if (L.remap) {
            // resident mode: every expert is readable by the device in the model's pinned memory
            L.rd_m[e] = -1;
            L.rh_m[e] = e;
            L.dirty = true;
            return;
        }
        const int64_t zero = devices[L.dev].zero_addr;
        for (auto & pb : L.parts) {
            pb.mirror[e] = L.pins[e].valid() ? addr_t1(L.pins[e], pb) : zero;
        }
        L.dirty = true;
    }

    void account_ids(layer_rt & L, const int32_t * ids, const float * w, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= L.n_expert) {
                continue;
            }
            const float wi = w && std::isfinite(w[i]) ? std::max(0.0f, w[i]) : 0.0f;
            L.heat[e] += 1.0f + score_gain*wi;
            L.uses[e] += 1.0f;
            st.selections++;
            if (L.slot_of[e] >= 0) {
                st.hits_t0++;
            } else if (stream && L.pins[e].valid()) {
                st.hits_zc++;
            }
        }
    }

    void consume_readbacks(device_rt & d) {
        if (d.readbacks.empty()) {
            return;
        }
        if (d.readback_backend) {
            ggml_backend_synchronize(d.readback_backend);
        }
        for (const auto & rb : d.readbacks) {
            const uint8_t * base = d.ring(rb.slot);
            for (size_t k = 0; k < d.layers.size(); ++k) {
                layer_rt & L = layers[d.layers[k]];
                if (rb.ids_n[k] > 0) {
                    const float * w = rb.w_n[k] == rb.ids_n[k] ? (const float *) (base + d.ids_size + L.w_off) : nullptr;
                    account_ids(L, (const int32_t *) (base + L.ids_off), w, rb.ids_n[k]);
                }
            }
        }
        d.readbacks.clear();
    }

    void finish_uploads() {
        for (auto & d : devices) {
            if (d.inflight.empty()) {
                continue;
            }
            ggml_backend_synchronize(d.upload.get());
            d.inflight_bytes = 0;
            for (auto & p : d.inflight) {
                layer_rt & L = layers[p.layer];
                L.slot_of[p.expert] = p.slot;
                // the T0 copy replaces a zero-copy pin
                if (stream && L.pins[p.expert].valid()) {
                    zc_bytes -= L.expert_bytes;
                    L.pins[p.expert].release();
                }
                if (L.remap) {
                    L.rd_m[p.expert] = p.slot;
                    L.rh_m[p.expert] = -1;
                } else {
                    for (auto & pb : L.parts) {
                        pb.mirror[p.expert] = addr_t0(d, p.slot, pb);
                    }
                }
                L.dirty = true;
                st.promotions++;
            }
            d.inflight.clear();
        }
    }

    // stream mode: a candidate must be in T1 to be uploaded; one that is not yet is requested now (staged, pinned while
    // it loads) and uploaded in a later batch, within a share of T1 so the layers still find room for their experts
    llama_expert_ref take_source(device_rt & d, int32_t li, int32_t e, uint64_t nbytes, bool & staged) {
        staged = false;
        layer_rt & L = layers[li];
        if (!stream) {
            return {};
        }
        for (size_t i = 0; i < d.staged.size(); ++i) {
            if (d.staged[i].layer == li && d.staged[i].expert == e) {
                if (!d.staged[i].ref.ready()) {
                    staged = true;
                    return {};
                }
                llama_expert_ref ref = std::move(d.staged[i].ref);
                d.staged_bytes   -= nbytes;
                d.inflight_bytes += nbytes;
                d.staged.erase(d.staged.begin() + i);
                return ref;
            }
        }
        // every T1 byte pinned for T0 (staged or uploading) counts against the staging limit
        if (d.staged_bytes + d.inflight_bytes + nbytes > staging_limit) {
            return {};
        }
        // already in T1: no load needed
        llama_expert_ref ref = mgr.try_pin(L.il, e);
        if (ref.valid()) {
            d.inflight_bytes += nbytes;
            return ref;
        }
        ref = mgr.request(L.il, e);
        if (!ref.valid()) {
            return ref;
        }
        if (ref.ready()) {
            d.inflight_bytes += nbytes;
            return ref;
        }
        pending_upload p;
        p.layer  = li;
        p.expert = e;
        p.ref    = std::move(ref);
        d.staged.push_back(std::move(p));
        d.staged_bytes += nbytes;
        staged = true;
        return {};
    }

    void plan_promotions(int32_t di, uint32_t n_tokens) {
        device_rt & d = devices[di];
        if (d.n_slots == 0) {
            return;
        }
        const std::string dev_name = ggml_backend_dev_name(d.dev);

        struct cand { float heat; int32_t layer; int32_t expert; };
        std::vector<cand> cands;
        for (int32_t li : d.layers) {
            const layer_rt & L = layers[li];
            for (int32_t e = 0; e < L.n_expert; ++e) {
                if (L.slot_of[e] < 0 && L.heat[e] > 0.0f) {
                    cands.push_back({ L.heat[e], li, e });
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.heat > b.heat; });

        uint64_t budget = warm_pending ? UINT64_MAX : max_upload;
        std::vector<uint32_t> per_layer(layers.size(), 0);
        const uint32_t layer_cap = warm_pending ? UINT32_MAX : max_upload_per_layer > 0 ? max_upload_per_layer : n_used_max;
        for (const cand & c : cands) {
            layer_rt & L = layers[c.layer];
            const uint64_t nbytes = L.expert_bytes;
            if (nbytes > budget) {
                break;
            }
            // a per-layer cap per step: a burst of new experts in one layer does not evict every other layer's set
            if (per_layer[c.layer] >= layer_cap) {
                continue;
            }

            // a slot: a free one, or the coldest resident if the candidate is clearly hotter and the cost model says
            // the upload pays off against computing it from T1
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
                const uint32_t tok = std::max<uint32_t>(1, n_tokens*n_used_max/std::max(1, L.n_expert));
                const llama_expert_route r = cost.decide(dev_name, L.type, nbytes, tok, n_used_max, c.heat, true);
                if (r != LLAMA_EXPERT_ROUTE_UPLOAD) {
                    continue;
                }
            }
            st.route_upload++;

            // the T1 source of the upload
            pending_upload p;
            p.layer  = c.layer;
            p.expert = c.expert;
            if (stream) {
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
            per_layer[c.layer]++;
            d.inflight.push_back(std::move(p));
        }

        // staged experts that cooled down are not worth keeping pinned
        for (size_t i = 0; i < d.staged.size(); ) {
            const pending_upload & p = d.staged[i];
            if (layers[p.layer].heat[p.expert] < 0.5f) {
                d.staged_bytes -= layers[p.layer].expert_bytes;
                d.staged.erase(d.staged.begin() + i);
            } else {
                ++i;
            }
        }
    }

    // stream mode: which T1 experts the device branch reads zero-copy in the next batch (the rest of the T1 experts a
    // layer selects run on the CPU miss branch)
    void plan_zero_copy(uint32_t n_tokens) {
        struct cand { float heat; int32_t layer; int32_t expert; };
        std::vector<cand> cands;
        for (int32_t li = 0; li < (int32_t) layers.size(); ++li) {
            layer_rt & L = layers[li];
            for (int32_t e = 0; e < L.n_expert; ++e) {
                if (L.slot_of[e] >= 0) {
                    continue;
                }
                if (L.heat[e] >= HEAT_ZC_MIN) {
                    cands.push_back({ L.heat[e], li, e });
                } else if (L.pins[e].valid()) {
                    // cooled down
                    zc_bytes -= L.expert_bytes;
                    L.pins[e].release();
                    set_fallback(L, e);
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.heat > b.heat; });

        // the hottest candidates that the cost model sends to the device, within the zero-copy budget
        std::vector<uint8_t> keep(cands.size(), 0);
        uint64_t planned = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            const cand & c = cands[i];
            layer_rt & L = layers[c.layer];
            const std::string dev_name = ggml_backend_dev_name(devices[L.dev].dev);
            const uint32_t tok = std::max<uint32_t>(1, n_tokens*n_used_max/std::max(1, L.n_expert));
            const llama_expert_route r = force_route >= 0 ? (llama_expert_route) force_route :
                cost.decide(dev_name, L.type, L.expert_bytes, tok, n_used_max, c.heat, false);
            if (r != LLAMA_EXPERT_ROUTE_ZERO_COPY) {
                st.route_cpu++;
                continue;
            }
            if (planned + L.expert_bytes > zc_budget) {
                st.route_cpu++;
                continue;
            }
            st.route_zero_copy++;
            planned += L.expert_bytes;
            keep[i] = 1;
        }

        // release the pins that lost their place first, so the new ones fit
        for (size_t i = 0; i < cands.size(); ++i) {
            layer_rt & L = layers[cands[i].layer];
            const int32_t e = cands[i].expert;
            if (!keep[i] && L.pins[e].valid()) {
                zc_bytes -= L.expert_bytes;
                L.pins[e].release();
                set_fallback(L, e);
            }
        }
        for (size_t i = 0; i < cands.size(); ++i) {
            if (!keep[i]) {
                continue;
            }
            layer_rt & L = layers[cands[i].layer];
            const int32_t e = cands[i].expert;
            if (L.pins[e].valid()) {
                continue;
            }
            // only experts already in T1: a load would be started anyway by the CPU branch when it is selected
            llama_expert_ref ref = mgr.try_pin(L.il, e);
            if (!ref.valid()) {
                continue;
            }
            L.pins[e] = std::move(ref);
            zc_bytes += L.expert_bytes;
            set_fallback(L, e);
        }

        uint64_t n_pinned = 0;
        for (const auto & L : layers) {
            for (const auto & r : L.pins) {
                n_pinned += r.valid();
            }
        }
        st.zc_pinned = n_pinned;
        st.zc_bytes  = zc_bytes;
    }

    void start_uploads() {
        for (auto & d : devices) {
            for (auto & p : d.inflight) {
                layer_rt & L = layers[p.layer];
                const llama_expert_ref & src = stream ? p.ref : L.pins[p.expert];
                for (auto & pb : L.parts) {
                    ggml_backend_tensor_set_async(d.upload.get(), d.pool, src.data(pb.part),
                            (size_t) p.slot*d.slot_bytes + pb.slot_off, pb.nbytes);
                    st.bytes_uploaded += pb.nbytes;
                }
            }
        }
    }

    // CPU miss branch of a layer (stream mode), on the CPU backend: load the selected experts that the device branch
    // does not compute into T1 and point the CPU table at them; every other entry stays NULL (skipped)
    static void fetch_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        const fetch_ctx & fc = *(const fetch_ctx *) userdata;
        layer_rt & L = *fc.L;
        impl &     p = *L.owner;

        const ggml_tensor * ids = dst->src[0];
        int64_t * out = (int64_t *) dst->data;
        memset(out, 0, ggml_nbytes(dst));

        // every earlier CPU branch has finished (the CPU backend computes in graph order): its experts can go
        p.cpu_held.clear();

        const int64_t n_parts = (int64_t) L.parts.size();
        // a prefill graph (two table columns per part); not L.prefill, which describes the graph built last
        const bool prefill = dst->ne[1] == 2*n_parts;

        // prefill graph: the device tables come from here, starting from the tables of the batch
        if (prefill) {
            for (int64_t bi = 0; bi < n_parts; ++bi) {
                memcpy(out + (n_parts + bi)*L.n_expert, L.parts[bi].mirror.data(), L.n_expert*sizeof(int64_t));
            }
        }

        const bool pf_on = p.pf.mode != LLAMA_EXPERT_PREFETCH_OFF;

        std::vector<int32_t> missing;
        std::vector<int32_t> selected;
        collect_missing(L, ids, missing, pf_on ? &selected : nullptr);

        if (pf_on) {
            p.mgr.pump_prefetch();
            // the real selection of this layer: predictions it did not confirm are dropped if still queued
            const std::vector<int32_t> cancel = p.pf_tr.resolve(L.li, selected.data(), selected.size());
            if (!cancel.empty()) {
                p.st.pf_cancelled += p.mgr.cancel_prefetch(L.il, cancel.data(), cancel.size());
            }
            p.pf_tr.observe(L.li, selected.data(), selected.size());
        }

        // router weights of the selections: T1 eviction score, and the low-weight miss skip
        if (fc.weights) {
            const ggml_tensor * w = dst->src[1];
            std::vector<int32_t> sids;
            std::vector<float>   sw;
            std::vector<float>   wmax(p.skip_weight > 0.0f ? L.n_expert : 0, 0.0f);
            for (int64_t t = 0; t < ids->ne[1]; ++t) {
                for (int64_t k = 0; k < ids->ne[0]; ++k) {
                    const int32_t e  = *(const int32_t *) ((const char *) ids->data + k*ids->nb[0] + t*ids->nb[1]);
                    const float   wk = *(const float *)   ((const char *) w->data   + k*w->nb[1]   + t*w->nb[2]);
                    if (e < 0 || e >= L.n_expert) {
                        continue;
                    }
                    sids.push_back(e);
                    sw.push_back(std::isfinite(wk) ? wk : 0.0f);
                    if (!wmax.empty()) {
                        wmax[e] = std::max(wmax[e], sw.back());
                    }
                }
            }
            p.mgr.add_scores(L.il, sids.data(), sw.data(), sids.size());

            // approximation, off by default: a miss that no token weights above the threshold is left out (zero)
            if (!wmax.empty()) {
                const size_t n0 = missing.size();
                missing.erase(std::remove_if(missing.begin(), missing.end(),
                            [&](int32_t e) { return wmax[e] < p.skip_weight; }), missing.end());
                p.st.skipped_misses += n0 - missing.size();
            }
        }

        if (missing.empty()) {
            if (pf_on) {
                p.issue_prefetch(fc, dst);
            }
            return;
        }

        std::vector<llama_expert_ref> refs = p.mgr.request(L.il, missing.data(), missing.size());
        for (size_t i = 0; i < refs.size(); ++i) {
            if (refs[i].valid() && !refs[i].ready()) {
                p.st.cpu_loads++;
            }
        }
        for (size_t i = 0; i < refs.size(); ++i) {
            const bool ready = refs[i].valid() && refs[i].ready();
            const auto t0    = std::chrono::steady_clock::now();
            if (!refs[i].valid() || !refs[i].wait()) {
                LLAMA_LOG_ERROR("%s: layer %d: expert %d could not be loaded into the T1 tier "
                        "(the RAM budget must hold the experts one layer selects next to the zero-copy set)\n",
                        __func__, L.il, missing[i]);
                GGML_ABORT("expert residency: T1 too small");
            }
            if (pf_on) {
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                p.pf_tr.demand(p.pf_tr.predicted(L.li, missing[i]), ready, us);
            }
        }

        // prefill: the busiest misses go to scratch slots of the device, if the copy beats the CPU for their tokens
        std::vector<uint8_t> uploaded(missing.size(), 0);
        if (prefill) {
            device_rt & d = p.devices[L.dev];
            const std::string dev_name = ggml_backend_dev_name(d.dev);

            std::vector<int32_t> count(L.n_expert, 0);
            for (int64_t t = 0; t < ids->ne[1]; ++t) {
                for (int64_t k = 0; k < ids->ne[0]; ++k) {
                    const int32_t e = *(const int32_t *) ((const char *) ids->data + k*ids->nb[0] + t*ids->nb[1]);
                    if (e >= 0 && e < L.n_expert) {
                        count[e]++;
                    }
                }
            }
            std::vector<size_t> order(missing.size());
            for (size_t i = 0; i < order.size(); ++i) {
                order[i] = i;
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return count[missing[a]] > count[missing[b]];
            });

            int32_t next = 0;
            bool    any  = false;
            for (size_t oi = 0; oi < order.size() && next < d.n_scratch; ++oi) {
                const size_t  i = order[oi];
                const int32_t e = missing[i];
                const llama_expert_route r = p.force_prefill >= 0 ? (llama_expert_route) p.force_prefill :
                    p.cost.decide_in_batch(dev_name, L.type, L.expert_bytes, (uint32_t) count[e], p.n_used_max);
                if (r != LLAMA_EXPERT_ROUTE_UPLOAD) {
                    continue;
                }
                const int32_t slot = d.n_slots + next++;
                for (int64_t bi = 0; bi < n_parts; ++bi) {
                    const part_binding & pb = L.parts[bi];
                    ggml_backend_tensor_set_async(d.upload_ib.get(), d.pool, refs[i].data(pb.part),
                            (size_t) slot*d.slot_bytes + pb.slot_off, pb.nbytes);
                    out[(n_parts + bi)*L.n_expert + e] = p.addr_t0(d, slot, pb);
                }
                uploaded[i] = 1;
                any = true;
                p.st.inbatch_uploads++;
                p.st.inbatch_upload_bytes += L.expert_bytes;
            }
            // the device branch reads the slots right after this op: the copies must be done
            if (any) {
                ggml_backend_synchronize(d.upload_ib.get());
            }
        }

        size_t n_cpu = 0;
        for (size_t i = 0; i < refs.size(); ++i) {
            if (uploaded[i]) {
                continue;
            }
            for (int64_t bi = 0; bi < n_parts; ++bi) {
                out[bi*L.n_expert + missing[i]] = p.addr_t1(refs[i], L.parts[bi]);
            }
            n_cpu++;
        }
        if (n_cpu > 0) {
            p.st.cpu_layers++;
            p.st.cpu_experts += n_cpu;
        }
        p.cpu_held = std::move(refs);

        if (pf_on) {
            p.issue_prefetch(fc, dst);
        }
    }

    // wave k of the CPU miss branch of one expert tensor: load the k-th group of the missing experts into T1 and point
    // the table of this tensor at them; everything else stays NULL. src[1], if any, is the matmul that must be done
    // before the previous group's experts can be released.
    static void wave_fetch_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        const wave_ctx & wc = *(const wave_ctx *) userdata;
        layer_rt &       L  = *wc.L;
        impl &           p  = *L.owner;

        int64_t * out = (int64_t *) dst->data;
        memset(out, 0, ggml_nbytes(dst));

        // the previous wave (of this or the previous expert tensor) has been computed: it is an input of this op
        p.cpu_held.clear();

        std::vector<int32_t> missing;
        collect_missing(L, dst->src[0], missing);

        const size_t beg = (size_t) wc.k*wc.cap;
        if (beg >= missing.size()) {
            return;
        }
        const size_t end = std::min(missing.size(), beg + wc.cap);

        std::vector<llama_expert_ref> refs = p.mgr.request(L.il, missing.data() + beg, end - beg);
        for (size_t i = 0; i < refs.size(); ++i) {
            if (refs[i].valid() && !refs[i].ready()) {
                p.st.cpu_loads++;
            }
        }
        for (size_t i = 0; i < refs.size(); ++i) {
            if (!refs[i].valid() || !refs[i].wait()) {
                LLAMA_LOG_ERROR("%s: layer %d: expert %d could not be loaded into the T1 tier (wave %d of %d experts)\n",
                        __func__, L.il, missing[beg + i], wc.k, wc.cap);
                GGML_ABORT("expert residency: T1 too small for one expert wave");
            }
            out[missing[beg + i]] = p.addr_t1(refs[i], L.parts[wc.bi]);
        }
        p.st.waves++;
        if (wc.bi == 0 && wc.k == 0) {
            p.st.cpu_layers++;
            p.st.cpu_experts += missing.size();
            if (missing.size() > (size_t) wc.cap) {
                p.st.wave_layers++;
            }
        }
        p.cpu_held = std::move(refs);
    }
};

llama_expert_runtime::llama_expert_runtime(const llama_model & model, llama_expert_residency & mgr, uint64_t vram_size,
        const llama_expert_host_allocator * t1_alloc, uint32_t n_ubatch, int n_threads, const llama_expert_opts & opts)
    : pimpl(std::make_unique<impl>(model, mgr)) {
    auto & p = *pimpl;
    p.n_ubatch = n_ubatch;

    if (const char * env = opts.get("upload_mib", "LLAMA_EXPERT_UPLOAD_MIB")) {
        p.max_upload = (uint64_t) std::max(1, atoi(env)) << 20;
    }
    if (const char * env = opts.get("heat_decay", "LLAMA_EXPERT_HEAT_DECAY")) {
        p.heat_decay = std::min(1.0f, std::max(0.0f, (float) atof(env)));
    }
    if (const char * env = opts.get("score_gain", "LLAMA_EXPERT_SCORE_GAIN")) {
        p.score_gain = std::max(0.0f, (float) atof(env));
    }
    if (const char * env = opts.get("skip_weight", "LLAMA_EXPERT_SKIP_MISS_WEIGHT")) {
        p.skip_weight = std::max(0.0f, (float) atof(env));
    }
    if (const char * env = opts.get("upload_per_layer", "LLAMA_EXPERT_UPLOAD_PER_LAYER")) {
        p.max_upload_per_layer = (uint32_t) std::max(0, atoi(env));
    }
    if (const char * env = opts.get("prefill_min_tokens", "LLAMA_EXPERT_PREFILL_MIN_TOKENS")) {
        p.prefill_min_tokens = (uint32_t) std::max(1, atoi(env));
    }
    if (const char * env = opts.get("prefill_route", "LLAMA_EXPERT_PREFILL_ROUTE")) {
        if (strcmp(env, "upload") == 0) {
            p.force_prefill = LLAMA_EXPERT_ROUTE_UPLOAD;
        } else if (strcmp(env, "cpu") == 0) {
            p.force_prefill = LLAMA_EXPERT_ROUTE_CPU;
        } else if (strcmp(env, "auto") != 0) {
            LLAMA_LOG_WARN("%s: unknown LLAMA_EXPERT_PREFILL_ROUTE '%s' (auto, upload, cpu)\n", __func__, env);
        }
    }
    if (const char * env = opts.get("route", "LLAMA_EXPERT_ROUTE")) {
        if (strcmp(env, "zero-copy") == 0) {
            p.force_route = LLAMA_EXPERT_ROUTE_ZERO_COPY;
        } else if (strcmp(env, "cpu") == 0) {
            p.force_route = LLAMA_EXPERT_ROUTE_CPU;
        } else if (strcmp(env, "auto") != 0) {
            LLAMA_LOG_WARN("%s: unknown LLAMA_EXPERT_ROUTE '%s' (auto, zero-copy, cpu)\n", __func__, env);
        }
    }

    const llama_expert_catalog & cat = mgr.catalog();
    const uint32_t n_used_max = std::max<uint32_t>(1, model.hparams.n_expert_used());
    p.n_used_max = n_used_max;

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

    // slot-remap flavor, for a device that cannot read pointer tables: a plain MUL_MAT_ID over a slot array (an id of -1
    // selects no expert), plus an alias of the model's pinned expert tensor as device memory for the zero-copy branch
    auto device_supports_remap = [&](ggml_backend_dev_t dev, const llama_expert_part & part) {
        ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx_probe(ggml_init(ip));
        ggml_context * ctx = ctx_probe.get();
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, (ggml_type) part.type, part.ne[0], part.ne[1], part.ne[2]);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, part.ne[0], n_used_max, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used_max, 1);
        return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx, as, b, ids));
    };
    auto dev_proc = [&](ggml_backend_dev_t dev, const char * name) -> void * {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
    };
    using alias_fn_t = ggml_backend_buffer_t (*)(ggml_backend_dev_t, void *, size_t, void **);
    bool allow_remap = true;
    if (const char * env = opts.get("remap", "LLAMA_EXPERT_REMAP")) {
        allow_remap = atoi(env) != 0;
    }
    if (const char * env = opts.get("remap_max_tokens", "LLAMA_EXPERT_REMAP_MAX_TOKENS")) {
        p.remap_max_tokens = (uint32_t) std::max(1, atoi(env));
    }
    if (const char * env = opts.get("offload_min_tokens", "LLAMA_EXPERT_OFFLOAD_MIN_TOKENS")) {
        p.offload_min_tokens = (uint32_t) std::max(0, atoi(env));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    // bind the layers
    std::map<std::pair<ggml_backend_dev_t, int32_t>, int32_t> dev_index;
    // one slot array is one buffer binding: bigger T0 budgets are split over several pools
    const uint64_t max_pool_bytes = (uint64_t) 0xFFFFFFFFull - T0_TAIL_PAD - ((uint64_t) 64 << 20);
    const int32_t  n_pools_remap  = (int32_t) std::max<uint64_t>(1, (vram_size + max_pool_bytes - 1)/max_pool_bytes);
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
        bool remap = false;
        if (!is_cpu && (t1_alloc == nullptr || !t1_alloc->device_accessible(dev))) {
            // the GPU cannot read T1 through pointers: slot-remap flavor if it can skip ids and alias pinned host memory
            remap = allow_remap && dev_proc(dev, "ggml_backend_mul_mat_id_skip_ids") != nullptr &&
                dev_proc(dev, "ggml_backend_alias_pinned_host") != nullptr;
            if (!remap) {
                continue; // the GPU could not read T1
            }
        }

        impl::layer_rt L;
        L.il       = cl.il;
        L.n_expert = cl.n_expert;
        L.remap    = remap;

        bool ok = true;
        uint64_t largest = 0;
        for (int32_t k = 0; k < (int32_t) cl.parts.size() && ok; ++k) {
            const llama_expert_part & part = cl.parts[k];
            if (part.ne[2] != cl.n_expert || part.ne[3] != 1) {
                continue; // biases and scales: not read by MUL_MAT_ID
            }
            auto it = by_name.find(part.name);
            if (it == by_name.end()) {
                continue; // not a tensor of this model instance (e.g. MTP layers not loaded)
            }
            impl::part_binding pb;
            if (remap) {
                // the model's expert tensor must sit in pinned host memory the device can alias
                void * base = nullptr;
                auto alias = (alias_fn_t) dev_proc(dev, "ggml_backend_alias_pinned_host");
                ggml_backend_buffer_t ab = it->second->data != nullptr && it->second->buffer != nullptr &&
                        ggml_backend_buffer_is_host(it->second->buffer) ?
                    alias(dev, it->second->data, ggml_nbytes(it->second), &base) : nullptr;
                if (ab == nullptr || !device_supports_remap(dev, part)) {
                    if (ab != nullptr) {
                        ggml_backend_buffer_free(ab);
                    }
                    ok = false;
                    break;
                }
                pb.alias_buf.reset(ab);
                pb.alias_base = base;
            } else if (!device_supports(dev, part) || (cpu_dev && !device_supports(cpu_dev, part))) {
                // the device branch, and the CPU miss branch of the stream mode
                ok = false;
                break;
            }
            pb.part   = k;
            pb.nbytes = part.expert_nbytes;
            L.expert_bytes += part.expert_nbytes;
            if (part.expert_nbytes > largest) {
                largest = part.expert_nbytes;
                L.type  = (ggml_type) part.type;
            }
            L.parts.push_back(std::move(pb));
        }
        if (!ok || L.parts.empty()) {
            continue;
        }

        const int32_t pool_idx = remap ? cl.il % n_pools_remap : 0;
        auto [it, inserted] = dev_index.emplace(std::make_pair(dev, pool_idx), (int32_t) p.devices.size());
        if (inserted) {
            impl::device_rt d;
            d.dev    = dev;
            d.is_cpu = is_cpu;
            d.remap  = remap;
            d.n_pools = remap ? n_pools_remap : 1;
            p.devices.push_back(std::move(d));
        }
        L.dev = it->second;
        L.slot_of.assign(L.n_expert, -1);
        L.heat.assign(L.n_expert, 0.0f);
        L.uses.assign(L.n_expert, 0.0f);

        p.layer_of_il[cl.il] = (int32_t) p.layers.size();
        p.devices[L.dev].layers.push_back((int32_t) p.layers.size());
        p.layers.push_back(std::move(L));
    }

    if (p.layers.empty()) {
        return;
    }
    for (int32_t li = 0; li < (int32_t) p.layers.size(); ++li) {
        auto & L = p.layers[li];
        L.owner = &p; // stable from here on: layers is not resized any more
        L.li    = li;
        if (L.il < (int32_t) model.layers.size()) {
            L.router   = model.layers[L.il].ffn_gate_inp;
            L.router_b = model.layers[L.il].ffn_exp_probs_b;
        }
    }

    // resident mode if T1 can keep every bound expert
    const uint64_t budget = mgr.stats().ram_budget;
    {
        uint64_t need      = 0;
        uint64_t layer_max = 0;
        for (auto & L : p.layers) {
            const llama_expert_layer * cl = cat.layer(L.il);
            uint64_t per_expert = 0;
            for (const auto & part : cl->parts) {
                per_expert += llama_expert_io_align_up(part.expert_nbytes) + LLAMA_EXPERT_IO_ALIGN;
            }
            L.t1_bytes = per_expert;
            need     += per_expert*L.n_expert;
            layer_max = std::max(layer_max, per_expert*L.n_expert);
        }
        p.stream = need > budget - budget/50;

        // stream mode: T1 must keep the experts one layer selects for the CPU branch; what is left is shared by the
        // zero-copy set and the candidates staged for T0
        const uint64_t reserve = layer_max + layer_max/4;
        const uint64_t spare   = budget > reserve ? budget - reserve : 0;
        p.staging_limit = std::min<uint64_t>(budget/8, spare/4);
        p.zc_budget     = spare > p.staging_limit ? spare - p.staging_limit : 0;
        p.miss_room     = budget > p.staging_limit + p.zc_budget ? budget - p.staging_limit - p.zc_budget : 0;

        LLAMA_LOG_INFO("%s: %zu expert layers bound on %zu device(s), %.2f MiB of experts, T1 %.2f MiB -> %s mode\n",
                __func__, p.layers.size(), p.devices.size(), need/1024.0/1024.0, budget/1024.0/1024.0,
                p.stream ? "stream" : "resident");
        if (p.stream) {
            LLAMA_LOG_INFO("%s: stream mode: %.2f MiB zero-copy budget, %.2f MiB T0 staging\n", __func__,
                    p.zc_budget/1024.0/1024.0, p.staging_limit/1024.0/1024.0);
        }
    }

    // the slot-remap flavor reads every expert of a layer from the model's own pinned memory: resident mode only
    if (p.stream) {
        bool any_remap = false;
        for (const auto & d : p.devices) {
            any_remap |= d.remap;
        }
        if (any_remap) {
            LLAMA_LOG_WARN("%s: T1 cannot hold every expert and a device cannot read pointer tables: expert residency is "
                    "not used on it (raise --expert-ram-mib to the expert size, or use --moe-cache-mib)\n", __func__);
            p.bindings.clear();
            p.layers.clear();
            p.layer_of_il.assign(model.hparams.n_layer_all, -1);
            p.devices.clear();
            return;
        }
    }

    // prefetch: only the stream mode has experts to prefetch
    p.pf = llama_expert_prefetch_params::from_opts(opts);
    if (!p.stream) {
        p.pf.mode = LLAMA_EXPERT_PREFETCH_OFF;
    }
    {
        std::vector<int32_t> n_expert;
        for (const auto & L : p.layers) {
            n_expert.push_back(L.n_expert);
        }
        p.pf_tr.init(n_expert, p.pf.t_decay);
        if (const char * env = opts.get("prefetch_inflight", "LLAMA_EXPERT_PREFETCH_INFLIGHT")) {
            mgr.set_prefetch_limit(atoi(env));
        }
        if (p.pf.mode != LLAMA_EXPERT_PREFETCH_OFF) {
            LLAMA_LOG_INFO("%s: prefetch %s (router lookahead %d layers, temporal %d layers ahead)\n", __func__,
                    llama_expert_prefetch_mode_name(p.pf.mode), p.pf.depth, p.pf.t_depth);
        }
    }

    // cost model constants
    {
        llama_expert_cost_bench_params bp;
        for (const auto & d : p.devices) {
            if (!d.is_cpu && std::find(bp.devices.begin(), bp.devices.end(), d.dev) == bp.devices.end()) {
                bp.devices.push_back(d.dev);
            }
        }
        int64_t ne0 = 0;
        for (const auto & L : p.layers) {
            const llama_expert_layer * cl = cat.layer(L.il);
            for (const auto & pb : L.parts) {
                const llama_expert_part & part = cl->parts[pb.part];
                if (std::find(bp.types.begin(), bp.types.end(), (ggml_type) part.type) == bp.types.end()) {
                    bp.types.push_back((ggml_type) part.type);
                }
                ne0 = std::max<int64_t>(ne0, part.ne[0]);
            }
        }
        bp.ne0       = ne0 > 0 ? ne0 : 4096;
        bp.n_threads = std::max(1, n_threads);
        if (p.stream && !cat.files.empty()) {
            bp.gguf_path = cat.files[0];
            bp.blob_dir  = mgr.params().blob_dir;
        }
        p.cost = llama_expert_cost_model(llama_expert_cost_measure(bp));
    }

    // device buffers: T0 pool, zero matrix, tables, id buffer; placeholders point into them
    p.ctx_meta.reset(ggml_init({ (p.layers.size()*10 + 8)*ggml_tensor_overhead(), nullptr, true }));

    for (int32_t di = 0; di < (int32_t) p.devices.size(); ++di) {
        auto & d = p.devices[di];

        // slot layout: the bound parts of one expert back to back
        size_t slot_bytes = 0;
        size_t n_tables   = 0;
        uint64_t part_max = 0;
        // the slot-remap flavor views the pool as an array of slots, so the slot stride and every part offset must be a
        // multiple of the block size of each type (the shaders index whole blocks)
        size_t unit = T0_PART_ALIGN;
        if (d.remap) {
            for (int32_t li : d.layers) {
                const llama_expert_layer * cl = cat.layer(p.layers[li].il);
                for (auto & pb : p.layers[li].parts) {
                    const size_t ts = ggml_type_size((ggml_type) cl->parts[pb.part].type);
                    unit = unit / std::gcd(unit, ts) * ts;
                }
            }
        }
        for (int32_t li : d.layers) {
            auto & L = p.layers[li];
            size_t off = 0;
            for (auto & pb : L.parts) {
                pb.slot_off = off;
                off += align_up(pb.nbytes, unit);
                part_max = std::max<uint64_t>(part_max, pb.nbytes);
            }
            slot_bytes = std::max(slot_bytes, off);
            n_tables += L.parts.size() + 1;
        }
        slot_bytes = align_up(slot_bytes, unit);
        d.slot_bytes = slot_bytes;
        d.n_slots    = slot_bytes > 0 ? (int32_t) std::min<uint64_t>(vram_size / d.n_pools / slot_bytes, INT32_MAX) : 0;
        if (d.remap && d.n_slots > 0) {
            // the slot array is one tensor read through one descriptor, so it cannot exceed what one binding can address
            // (4 GiB on common Vulkan drivers); a larger T0 budget is capped here
            const size_t max_pool = (size_t) 0xFFFFFFFFull - T0_TAIL_PAD - 64u*unit;
            const size_t cap = max_pool/slot_bytes;
            if ((size_t) d.n_slots > cap) {
                LLAMA_LOG_WARN("%s: %s: T0 capped to %zu slots (%.2f MiB): the slot array is one buffer binding\n", __func__,
                        ggml_backend_dev_name(d.dev), cap, cap*slot_bytes/1024.0/1024.0);
                d.n_slots = (int32_t) cap;
            }
        }
        if (d.remap && d.n_slots == 0) {
            // the T0 pool is the slot array of the device branch: without slots there is nothing to remap
            LLAMA_LOG_WARN("%s: %s: no T0 budget (--moe-cache-mib / --expert-vram-mib), expert residency is not used\n",
                    __func__, ggml_backend_dev_name(d.dev));
            p.bindings.clear();
            p.layers.clear();
            p.layer_of_il.assign(model.hparams.n_layer_all, -1);
            p.devices.clear();
            return;
        }

        // stream mode: a few T0 slots become scratch for the misses that prefill graphs upload in-graph
        if (p.stream && d.n_slots > 0) {
            int32_t n_scratch = std::min<int32_t>(2*(int32_t) n_used_max, d.n_slots/4);
            if (const char * env = opts.get("prefill_slots", "LLAMA_EXPERT_PREFILL_SLOTS")) {
                n_scratch = std::min<int32_t>(std::max(0, atoi(env)), d.n_slots);
            }
            d.n_scratch = n_scratch;
            d.n_slots  -= n_scratch;
        }

        d.ctx.reset(ggml_init({ (n_tables + 5)*ggml_tensor_overhead(), nullptr, true }));
        if (d.remap) {
            // own buffer: ggml_backend_alloc_ctx_tensors_from_buft would refuse a tensor above the buffer type's chunk size
            d.pool_ctx.reset(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
            d.pool = ggml_new_tensor_1d(d.pool_ctx.get(), GGML_TYPE_I8, (int64_t) d.n_slots*d.slot_bytes + T0_TAIL_PAD);
            d.pool_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(d.dev), ggml_nbytes(d.pool)));
            if (!d.pool_buf) {
                throw std::runtime_error(std::string("failed to allocate the expert T0 slot array on ") + ggml_backend_dev_name(d.dev));
            }
            ggml_backend_buffer_set_usage(d.pool_buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
            ggml_backend_tensor_alloc(d.pool_buf.get(), d.pool, ggml_backend_buffer_get_base(d.pool_buf.get()));
        } else {
            d.pool = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_I8, (int64_t) (d.n_slots + d.n_scratch)*d.slot_bytes + T0_TAIL_PAD);
        }
        ggml_format_name(d.pool, "expert_t0_pool.%s", ggml_backend_dev_name(d.dev));

        // stream mode on a GPU: the device branch reads the experts it does not compute from a matrix of zeros (zero
        // weights give exactly zero outputs); the CPU skips NULL entries instead
        if (p.stream && !d.is_cpu) {
            d.zero = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_I8, (int64_t) align_up(part_max, T0_PART_ALIGN) + T0_TAIL_PAD);
            ggml_format_name(d.zero, "expert_zero.%s", ggml_backend_dev_name(d.dev));
        }

        for (int32_t li : d.layers) {
            auto & L = p.layers[li];
            if (L.remap) {
                L.remap_dev  = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, 1, L.n_expert);
                L.remap_host = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, 1, L.n_expert);
                ggml_format_name(L.remap_dev,  "expert_remap_dev.%d",  L.il);
                ggml_format_name(L.remap_host, "expert_remap_host.%d", L.il);
                L.rd_m.assign(L.n_expert, -1);
                L.rh_m.assign(L.n_expert, -1);
                continue;
            }
            for (auto & pb : L.parts) {
                pb.table = ggml_new_tensor_1d(d.ctx.get(), GGML_TYPE_I64, L.n_expert);
                ggml_format_name(pb.table, "expert_table.%d.%d", L.il, pb.part);
                pb.mirror.assign(L.n_expert, 0);
            }
        }
        // one id buffer for every layer of the device: one copy reads all of them back
        d.ids_all = ggml_new_tensor_3d(d.ctx.get(), GGML_TYPE_I32, n_used_max, std::max<uint32_t>(1, n_ubatch),
                (int64_t) d.layers.size());
        ggml_format_name(d.ids_all, "expert_ids.%s", ggml_backend_dev_name(d.dev));
        d.ids_size = ggml_nbytes(d.ids_all);
        d.w_all = ggml_new_tensor_3d(d.ctx.get(), GGML_TYPE_F32, n_used_max, std::max<uint32_t>(1, n_ubatch),
                (int64_t) d.layers.size());
        ggml_format_name(d.w_all, "expert_weights.%s", ggml_backend_dev_name(d.dev));
        d.w_size = ggml_nbytes(d.w_all);

        d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), ggml_backend_dev_buffer_type(d.dev)));
        if (!d.buf) {
            throw std::runtime_error(std::string("failed to allocate the expert T0 buffer on ") + ggml_backend_dev_name(d.dev));
        }
        // not WEIGHTS: the scheduler must neither offload these ops to another device nor treat the tables as host weights
        ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
        // id buffers start as -1 (no selection); the tables are written below
        ggml_backend_buffer_clear(d.buf.get(), 0xFF);
        if (d.zero) {
            ggml_backend_tensor_memset(d.zero, 0, 0, ggml_nbytes(d.zero));
            d.zero_addr = (int64_t) (uintptr_t) d.zero->data;
        }

        // per-layer views of the id buffer
        for (size_t k = 0; k < d.layers.size(); ++k) {
            auto & L = p.layers[d.layers[k]];
            L.ids_off = k*d.ids_all->nb[2];
            L.ids_buf = ggml_view_2d(p.ctx_meta.get(), d.ids_all, n_used_max, d.ids_all->ne[1], d.ids_all->nb[1], L.ids_off);
            L.ids_buf->buffer = d.buf.get();
            L.ids_buf->data   = (char *) d.ids_all->data + L.ids_off;
            ggml_format_name(L.ids_buf, "expert_ids.%d", L.il);

            L.w_off = k*d.w_all->nb[2];
            L.w_buf = ggml_view_2d(p.ctx_meta.get(), d.w_all, n_used_max, d.w_all->ne[1], d.w_all->nb[1], L.w_off);
            L.w_buf->buffer = d.buf.get();
            L.w_buf->data   = (char *) d.w_all->data + L.w_off;
            ggml_format_name(L.w_buf, "expert_weights.%d", L.il);
        }

        // host ring of id readbacks
        if (!d.is_cpu) {
            if (ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(d.dev)) {
                d.ids_host.reset(ggml_backend_buft_alloc_buffer(hb, ID_RING*(d.ids_size + d.w_size)));
            }
        }
        if (!d.ids_host) {
            d.ids_host_mem.resize(ID_RING*(d.ids_size + d.w_size));
        }

        d.upload.reset(ggml_backend_dev_init(d.dev, nullptr));
        if (!d.upload) {
            throw std::runtime_error(std::string("failed to create the expert upload backend on ") + ggml_backend_dev_name(d.dev));
        }
        if (d.n_scratch > 0) {
            d.upload_ib.reset(ggml_backend_dev_init(d.dev, nullptr));
            if (!d.upload_ib) {
                d.n_slots  += d.n_scratch;
                d.n_scratch = 0;
            }
        }

        d.slot_owner.assign(d.n_slots, -1);
        for (int32_t s = d.n_slots - 1; s >= 0; --s) {
            d.free_slots.push_back(s);
        }
        p.st.slots_total += d.n_slots;

        LLAMA_LOG_INFO("%s: %s: T0 %d slots of %.2f MiB (%.2f MiB), %d prefill scratch slots\n", __func__,
                ggml_backend_dev_name(d.dev), d.n_slots, d.slot_bytes/1024.0/1024.0,
                (double) d.n_slots*d.slot_bytes/1024.0/1024.0, d.n_scratch);
    }

    // stream mode: the CPU branch placeholders sit in a small CPU buffer (never read, the table always is)
    if (p.stream) {
        p.buf_cpu.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096));
        if (!p.buf_cpu) {
            throw std::runtime_error("failed to allocate the expert CPU placeholder buffer");
        }
        ggml_backend_buffer_set_usage(p.buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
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

            auto placeholder = [&](ggml_backend_buffer_t buf, void * data, const char * suffix) {
                ggml_tensor * t = ggml_new_tensor(p.ctx_meta.get(), w->type, GGML_MAX_DIMS, w->ne);
                for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                    t->nb[i] = w->nb[i];
                }
                ggml_format_name(t, "%s.%s", w->name, suffix);
                t->buffer = buf;
                t->data   = data;
                return t;
            };
            if (L.remap) {
                // T0 slot array: the part of every slot of the pool, one expert per slot
                ggml_tensor * v = placeholder(d.pool_buf.get(), (char *) d.pool->data + pb.slot_off, "t0_slots");
                v->ne[2] = d.n_slots;
                v->nb[2] = d.slot_bytes;
                v->nb[3] = v->nb[2]*v->ne[2];
                pb.experts = v;
                // the model's pinned experts, read by the device over PCIe
                pb.host_experts = placeholder(pb.alias_buf.get(), pb.alias_base, "zero_copy");
            } else {
                pb.experts = placeholder(d.buf.get(), d.pool->data, "table_placeholder");
            }
            if (p.stream) {
                pb.cpu_experts = placeholder(p.buf_cpu.get(), ggml_backend_buffer_get_base(p.buf_cpu.get()), "cpu_placeholder");
            }

            p.bindings.emplace(w, std::make_pair(li, bi));
        }
    }

    // resident mode: pin every expert in T1 now
    if (!p.stream) {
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
            // the CPU branch placeholders and the zero matrices of the stream mode were not created: leave the
            // layers unbound rather than half-configured
            LLAMA_LOG_WARN("%s: could not keep every expert in T1, expert residency disabled for this context "
                    "(lower the T1 budget below the expert size to use the stream mode)\n", __func__);
            p.bindings.clear();
            p.layers.clear();
            p.layer_of_il.assign(model.hparams.n_layer_all, -1);
            p.devices.clear();
            return;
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

    if (const char * hf = opts.get("heat_file", "LLAMA_EXPERT_HEAT_FILE"); hf != nullptr && *hf != '\0') {
        p.heat_file = hf;
        p.warm_start();
    }
}

llama_expert_runtime::~llama_expert_runtime() {
    if (!pimpl || pimpl->layers.empty()) {
        return;
    }
    if (!pimpl->heat_file.empty() && pimpl->st.selections > 0) {
        pimpl->save_heat();
    }
    for (auto & d : pimpl->devices) {
        if (d.upload) {
            ggml_backend_synchronize(d.upload.get());
        }
        if (d.readback_backend) {
            ggml_backend_synchronize(d.readback_backend);
        }
    }
    pimpl->cpu_held.clear();
    const auto s = stats();
    LLAMA_LOG_INFO("%s: %llu batches, %llu ubatches, %llu selections, T0 hit rate %.1f%%, zero-copy %.1f%%, %llu promotions, "
            "%llu demotions, %.2f MiB uploaded, %u/%u slots used\n", __func__,
            (unsigned long long) s.batches, (unsigned long long) s.ubatches, (unsigned long long) s.selections,
            s.selections ? 100.0*s.hits_t0/s.selections : 0.0,
            s.selections ? 100.0*s.hits_zc/s.selections : 0.0,
            (unsigned long long) s.promotions, (unsigned long long) s.demotions, s.bytes_uploaded/1024.0/1024.0,
            s.slots_used, s.slots_total);
    if (s.bytes_copied_t0 > 0) {
        // graphs that read the model tensors (prompt sizes, slot-remap flavor): experts taken from T0 on the device
        LLAMA_LOG_INFO("%s: offloaded graphs: %.2f MiB of experts copied from T0 on the device\n", __func__, s.bytes_copied_t0/1024.0/1024.0);
    }
    if (pimpl->stream) {
        LLAMA_LOG_INFO("%s: stream: %llu CPU layer computes, %llu CPU experts (%llu loaded), routes: %llu zero-copy, %llu cpu, "
                "%llu upload\n", __func__,
                (unsigned long long) s.cpu_layers, (unsigned long long) s.cpu_experts, (unsigned long long) s.cpu_loads,
                (unsigned long long) s.route_zero_copy, (unsigned long long) s.route_cpu, (unsigned long long) s.route_upload);
        LLAMA_LOG_INFO("%s: prefill: %llu in-graph uploads (%.2f MiB), waves: %llu layer computes, %llu waves\n", __func__,
                (unsigned long long) s.inbatch_uploads, s.inbatch_upload_bytes/1024.0/1024.0,
                (unsigned long long) s.wave_layers, (unsigned long long) s.waves);
        if (pimpl->pf.mode != LLAMA_EXPERT_PREFETCH_OFF) {
            LLAMA_LOG_INFO("%s: prefetch: %llu predicted, precision %.1f%%, recall %.1f%%, %llu queued, %llu cancelled, "
                    "%llu timely, %llu late (%.1f us avg wait)\n", __func__,
                    (unsigned long long) s.pf_predicted, s.pf_predicted ? 100.0*s.pf_useful/s.pf_predicted : 0.0,
                    s.pf_selected ? 100.0*s.pf_useful/s.pf_selected : 0.0,
                    (unsigned long long) s.pf_issued, (unsigned long long) s.pf_cancelled,
                    (unsigned long long) s.pf_timely, (unsigned long long) s.pf_late,
                    s.pf_late ? s.pf_late_wait_us/s.pf_late : 0.0);
        }
    }
}

bool llama_expert_runtime::empty() const {
    return pimpl->layers.empty();
}

bool llama_expert_runtime::stream_mode() const {
    return pimpl->stream;
}

bool llama_expert_runtime::use_model_tensors(int64_t n_tokens) const {
    // stream mode: T1 does not hold every expert, so the model tensors are not a complete copy to upload from
    return !pimpl->stream && pimpl->offload_min_tokens > 0 && n_tokens >= (int64_t) pimpl->offload_min_tokens;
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

bool llama_expert_runtime::bind(ggml_context * ctx, const ggml_tensor * w, llama_expert_binding & b) {
    auto & p = *pimpl;
    auto it = p.bindings.find(w);
    if (it == p.bindings.end()) {
        return false;
    }
    auto & L  = p.layers[it->second.first];
    auto & pb = L.parts[it->second.second];

    b = {};
    b.experts = pb.experts;
    b.table   = pb.table;
    if (L.remap) {
        b.host_experts = pb.host_experts; // the ids come from remap_ids()
        return true;
    }
    if (!p.stream) {
        return true;
    }

    // stream mode: the CPU branch needs the layer's selection; without it the experts the device does not have could
    // not be computed, so leave this matmul to the model tensor
    if (L.ids_src == nullptr) {
        return false;
    }

    // the experts one layer may select in this graph do not fit in T1 next to the zero-copy set: waves
    {
        const int64_t n_sel = std::min<int64_t>(L.n_expert, L.ids_src->ne[0]*L.ids_src->ne[1]);
        const int32_t cap   = p.wave_cap(L);
        const int64_t n_waves = (n_sel + cap - 1)/cap;
        if (n_waves > 1) {
            b.cpu_experts = pb.cpu_experts;
            b.n_waves     = (int) n_waves;
            return true;
        }
    }

    if (L.fetch == nullptr) {
        // prefill graph: the fetch op may upload busy misses into scratch slots, so it also writes the device tables
        // and the device branch waits for it; decode graphs keep the device branch independent of the CPU
        L.prefill = p.force_prefill != LLAMA_EXPERT_ROUTE_CPU && p.devices[L.dev].n_scratch > 0 &&
            L.ids_src->ne[1] >= (int64_t) p.prefill_min_tokens;
        const int64_t n_cols = (int64_t) L.parts.size()*(L.prefill ? 2 : 1);

        // inputs: ids, the router weights, the lookahead predictions; the layout is part of the userdata
        std::vector<ggml_tensor *> args = { L.ids_src };
        std::string key = std::to_string(L.li);
        if (L.weights_src) {
            args.push_back(L.weights_src);
            key += "w";
        }
        std::vector<int32_t> targets;
        for (const auto & pr : L.preds) {
            if (args.size() + 2 > GGML_MAX_SRC) {
                break;
            }
            args.push_back(pr.top);
            args.push_back(pr.score);
            targets.push_back(pr.target);
            key += "," + std::to_string(pr.target);
        }
        auto & fslot = p.fetch_ctxs[key];
        if (!fslot) {
            fslot = std::make_unique<impl::fetch_ctx>();
            fslot->L       = &L;
            fslot->weights = L.weights_src != nullptr;
            fslot->targets = targets;
        }
        L.fetch = ggml_custom_4d(ctx, GGML_TYPE_I64, L.n_expert, n_cols, 1, 1, args.data(), (int) args.size(),
                impl::fetch_op, 1, fslot.get());
        ggml_format_name(L.fetch, "expert_fetch.%d", L.il);
    }
    b.cpu_experts = pb.cpu_experts;
    b.cpu_table   = ggml_view_1d(ctx, L.fetch, L.n_expert, (size_t) it->second.second*L.fetch->nb[1]);
    if (L.prefill) {
        b.table = ggml_view_1d(ctx, L.fetch, L.n_expert, (size_t) (L.parts.size() + it->second.second)*L.fetch->nb[1]);
    }
    return true;
}

int64_t llama_expert_runtime::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    auto & p = *pimpl;
    auto it = p.bindings.find(w);
    if (it == p.bindings.end()) {
        return 0;
    }
    auto & L  = p.layers[it->second.first];
    auto & pb = L.parts[it->second.second];
    if (e < 0 || e > last || last >= L.n_expert || ggml_backend_get_device(backend) != p.devices[L.dev].dev) {
        return 0;
    }
    const int32_t slot = L.slot_of[e];
    if (slot < 0) {
        return 0;
    }
    if (!L.remap) {
        // pointer-table layer (resident mode, a graph that reads the model tensors): the expert's part sits at
        // slot*slot_bytes + slot_off of the T0 pool; slot_of is only set once its upload has finished
        auto & d = p.devices[L.dev];
        if (pb.nbytes != (size_t) dst->nb[2]) {
            return 0;
        }
        if (!p.ctx_views) {
            p.ctx_views.reset(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        }
        ggml_reset(p.ctx_views.get());
        // a byte copy: the destination is seen through an I8 header so both views have the same layout
        ggml_tensor * dst_bytes = ggml_new_tensor_1d(p.ctx_views.get(), GGML_TYPE_I8, (int64_t) ggml_nbytes(dst));
        dst_bytes->buffer = dst->buffer;
        dst_bytes->data   = dst->data;
        ggml_tensor * src_view = ggml_view_1d(p.ctx_views.get(), d.pool,    (int64_t) pb.nbytes, (size_t) slot*d.slot_bytes + pb.slot_off);
        ggml_tensor * dst_view = ggml_view_1d(p.ctx_views.get(), dst_bytes, (int64_t) pb.nbytes, (size_t) e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
        p.st.bytes_copied_t0 += pb.nbytes;
        return 1;
    }
    // the slots of consecutive experts are not consecutive in memory (a slot holds all parts of an expert), so one at a time;
    // both views get the expert stride of the destination, which the copy requires to be the same layout
    if (!p.ctx_views) {
        p.ctx_views.reset(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    }
    ggml_reset(p.ctx_views.get());
    const ggml_tensor * slots = pb.experts;
    ggml_tensor * src_view = ggml_view_3d(p.ctx_views.get(), pb.experts, slots->ne[0], slots->ne[1], 1, slots->nb[1], dst->nb[2], slot*slots->nb[2]);
    ggml_tensor * dst_view = ggml_view_3d(p.ctx_views.get(), dst, dst->ne[0], dst->ne[1], 1, dst->nb[1], dst->nb[2], e*dst->nb[2]);
    ggml_backend_view_init(src_view);
    ggml_backend_view_init(dst_view);
    ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
    p.st.bytes_copied_t0 += ggml_nbytes(src_view);
    return 1;
}

bool llama_expert_runtime::remap_ids(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor ** ids_dev, ggml_tensor ** ids_host) {
    auto & p = *pimpl;
    if (il < 0 || il >= (int) p.layer_of_il.size() || p.layer_of_il[il] < 0 || ids == nullptr || ids->type != GGML_TYPE_I32) {
        return false;
    }
    auto & L = p.layers[p.layer_of_il[il]];
    if (!L.remap || ids->ne[1] > (int64_t) p.remap_max_tokens) {
        return false;
    }

    ggml_tensor * flat = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids);
    flat = ggml_reshape_1d(ctx, flat, ggml_nelements(ids));

    // router ids -> T0 slot (or -1) for the T0 branch, and router ids -> same id (or -1 if in T0) for the zero-copy branch;
    // for every (slot, token) exactly one branch computes, the other one writes zeros
    auto remap = [&](ggml_tensor * table, const char * name) {
        ggml_tensor * r = ggml_get_rows(ctx, table, flat); // [1, n_ids]
        r = ggml_reshape_2d(ctx, r, ids->ne[0], ids->ne[1]);
        ggml_format_name(r, "%s.%d", name, il);
        return r;
    };
    *ids_dev  = remap(L.remap_dev,  "ffn_moe_ids_t0");
    *ids_host = remap(L.remap_host, "ffn_moe_ids_zc");
    return true;
}

ggml_tensor * llama_expert_runtime::observe_ids(ggml_context * ctx, int il, ggml_tensor * ids,
        ggml_tensor * weights, ggml_tensor * x, int gating_op) {
    auto & p = *pimpl;
    if (il < 0 || il >= (int) p.layer_of_il.size() || p.layer_of_il[il] < 0) {
        return nullptr;
    }
    auto & L = p.layers[p.layer_of_il[il]];

    // a new graph: the CPU branch reads this selection
    L.ids_src = ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1 ? ids : nullptr;
    L.fetch   = nullptr;
    L.last_wave_mm = nullptr;
    L.weights_src  = weights && weights->type == GGML_TYPE_F32 && ggml_nelements(weights) == ggml_nelements(ids) ? weights : nullptr;
    L.preds.clear();

    // router lookahead: the routers of the next layers applied to this layer's FFN input; not during prefill, where a
    // ubatch selects most experts of a layer anyway
    if (p.stream && p.pf.router() && L.ids_src && x && x->type == GGML_TYPE_F32 && ggml_n_dims(x) <= 2 && !p.pf_skip(L, ids)) {
        for (int d = 1; d <= p.pf.depth; ++d) {
            const int il2 = il + d;
            if (il2 >= (int) p.layer_of_il.size() || p.layer_of_il[il2] < 0) {
                continue;
            }
            auto & T = p.layers[p.layer_of_il[il2]];
            if (T.router == nullptr || T.router->ne[0] != x->ne[0] || T.router->ne[1] != T.n_expert) {
                continue; // e.g. a latent MoE whose experts read a projected input
            }
            ggml_tensor * logits = ggml_mul_mat(ctx, const_cast<ggml_tensor *>(T.router), x); // [n_expert, n_tokens]
            ggml_tensor * probs  = nullptr;
            switch (gating_op) {
                case 2: probs = ggml_sigmoid(ctx, logits); break;                          // SIGMOID
                case 4: probs = ggml_sqrt(ctx, ggml_softplus(ctx, logits)); break;         // SQRT_SOFTPLUS
                default: probs = ggml_soft_max(ctx, logits); break;                        // SOFTMAX, SOFTMAX_WEIGHT
            }
            ggml_tensor * sel = T.router_b && T.router_b->ne[0] == T.n_expert ?
                ggml_add(ctx, probs, const_cast<ggml_tensor *>(T.router_b)) : probs;
            const int k = std::min<int>(T.n_expert, (int) std::ceil(p.pf.alpha*ids->ne[0]));
            impl::layer_rt::pred pr;
            pr.top    = ggml_top_k(ctx, sel, k);                                        // I32 [k, n_tokens]
            pr.score  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, T.n_expert, x->ne[1]), pr.top);
            pr.target = T.li;
            ggml_format_name(pr.top, "expert_pred.%d.%d", il, il2);
            L.preds.push_back(pr);
        }
    }

    if (ids->type != GGML_TYPE_I32 || ids->ne[0] > L.ids_buf->ne[0] || ids->ne[1] > L.ids_buf->ne[1] ||
            ids->ne[2] != 1 || ids->ne[3] != 1) {
        L.ids_node = nullptr;
        L.ids_n    = 0;
        return nullptr;
    }
    ggml_tensor * dst = ggml_view_2d(ctx, L.ids_buf, ids->ne[0], ids->ne[1], ids->ne[0]*sizeof(int32_t), 0);
    L.ids_node = ggml_cpy(ctx, ids, dst);
    L.ids_n    = ggml_nelements(ids);

    // the router weights of the selection, same layout (hybrid heat)
    L.w_node = nullptr;
    L.w_n    = 0;
    if (L.weights_src) {
        ggml_tensor * w2 = ggml_is_contiguous(L.weights_src) ? L.weights_src : ggml_cont(ctx, L.weights_src);
        w2 = ggml_reshape_2d(ctx, w2, ids->ne[0], ids->ne[1]);
        ggml_tensor * wdst = ggml_view_2d(ctx, L.w_buf, ids->ne[0], ids->ne[1], ids->ne[0]*sizeof(float), 0);
        L.w_node = ggml_cpy(ctx, w2, wdst);
        L.w_n    = L.ids_n;
    }
    return L.ids_node;
}

ggml_tensor * llama_expert_runtime::cpu_wave_table(ggml_context * ctx, const ggml_tensor * w, int k, ggml_tensor * after) {
    auto & p = *pimpl;
    auto it = p.bindings.find(w);
    GGML_ASSERT(it != p.bindings.end());
    auto & L = p.layers[it->second.first];
    GGML_ASSERT(L.ids_src != nullptr);

    const int64_t key = ((int64_t) it->second.first << 40) | ((int64_t) it->second.second << 20) | k;
    auto & slot = p.wave_ctxs[key];
    if (!slot) {
        slot = std::make_unique<impl::wave_ctx>();
        slot->L   = &L;
        slot->bi  = it->second.second;
        slot->k   = k;
        slot->cap = p.wave_cap(L);
    }
    impl::wave_ctx * wc = slot.get();

    ggml_tensor * dep = after != nullptr ? after : L.last_wave_mm;
    ggml_tensor * args[] = { L.ids_src, dep };
    ggml_tensor * t = ggml_custom_4d(ctx, GGML_TYPE_I64, L.n_expert, 1, 1, 1, args, dep ? 2 : 1,
            impl::wave_fetch_op, 1, wc);
    ggml_format_name(t, "expert_wave.%d.%d.%d", L.il, wc->bi, k);
    return t;
}

ggml_tensor * llama_expert_runtime::weights_node(int il) const {
    const auto & p = *pimpl;
    if (il < 0 || il >= (int) p.layer_of_il.size() || p.layer_of_il[il] < 0) {
        return nullptr;
    }
    return p.layers[p.layer_of_il[il]].w_node;
}

void llama_expert_runtime::cpu_wave_done(const ggml_tensor * w, ggml_tensor * last) {
    auto & p = *pimpl;
    auto it = p.bindings.find(w);
    if (it != p.bindings.end()) {
        p.layers[it->second.first].last_wave_mm = last;
    }
}

void llama_expert_runtime::end_ubatch(ggml_backend_sched_t sched) {
    auto & p = *pimpl;
    if (p.layers.empty()) {
        return;
    }
    p.st.ubatches++;

    for (auto & d : p.devices) {
        bool any = false;
        for (int32_t li : d.layers) {
            any = any || p.layers[li].ids_n > 0;
        }
        if (!any) {
            continue;
        }
        if ((int) d.readbacks.size() >= ID_RING) {
            p.consume_readbacks(d); // more ubatches than ring slots in one batch
        }

        impl::id_readback rb;
        rb.slot = (int32_t) d.readbacks.size();
        for (int32_t li : d.layers) {
            rb.ids_n.push_back(p.layers[li].ids_n);
            rb.w_n.push_back(p.layers[li].w_n);
        }

        ggml_backend_t backend = nullptr;
        if (!d.is_cpu && sched) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_get_device(b) == d.dev) {
                    backend = b;
                    break;
                }
            }
        }
        if (backend) {
            // ordered after the graph on the device's stream: the next ubatch cannot overwrite the ids first
            ggml_backend_tensor_get_async(backend, d.ids_all, d.ring(rb.slot), 0, d.ids_size);
            ggml_backend_tensor_get_async(backend, d.w_all,   d.ring(rb.slot) + d.ids_size, 0, d.w_size);
            d.readback_backend = backend;
        } else {
            // the CPU computes synchronously: the ids are final
            if (sched) {
                ggml_backend_sched_synchronize(sched);
            }
            ggml_backend_tensor_get(d.ids_all, d.ring(rb.slot), 0, d.ids_size);
            ggml_backend_tensor_get(d.w_all,   d.ring(rb.slot) + d.ids_size, 0, d.w_size);
        }
        d.readbacks.push_back(std::move(rb));
        p.st.id_readbacks++;
    }
}

void llama_expert_runtime::begin_batch(uint32_t n_tokens) {
    auto & p = *pimpl;
    if (p.layers.empty()) {
        return;
    }
    p.st.batches++;

    // the previous batch is done: its CPU branch T1 references can go
    p.cpu_held.clear();
    if (p.stream) {
        p.mgr.tick(); // age the T1 eviction scores
    }

    for (auto & L : p.layers) {
        for (auto & h : L.heat) {
            h *= p.heat_decay;
        }
    }
    // the selections of every ubatch of the previous batch
    for (auto & d : p.devices) {
        p.consume_readbacks(d);
    }

    p.finish_uploads();
    for (int32_t di = 0; di < (int32_t) p.devices.size(); ++di) {
        p.plan_promotions(di, n_tokens);
    }
    p.warm_pending = false;
    if (p.stream) {
        p.plan_zero_copy(n_tokens);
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

std::map<ggml_backend_buffer_type_t, size_t> llama_expert_runtime::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        for (const ggml_backend_buffer_t buf : { d.buf.get(), d.pool_buf.get(), d.ids_host.get() }) {
            if (buf != nullptr) {
                res[ggml_backend_buffer_get_type(buf)] += ggml_backend_buffer_get_size(buf);
            }
        }
    }
    return res;
}

llama_expert_runtime_stats llama_expert_runtime::stats() const {
    llama_expert_runtime_stats s = pimpl->st;
    const auto & ps = pimpl->pf_tr.stats();
    s.pf_predicted    = ps.predicted;
    s.pf_useful       = ps.useful;
    s.pf_selected     = ps.selected;
    s.pf_timely       = ps.timely;
    s.pf_late         = ps.late;
    s.pf_late_wait_us = ps.late_wait_us;
    return s;
}

