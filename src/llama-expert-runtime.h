#pragma once

#include "llama-expert-cost.h"
#include "llama-expert-opts.h"
#include "llama-expert-residency.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>

struct llama_model;
struct llama_context;

// Device side of the tiered expert residency [EXPERIMENTAL]
//
// The routed-expert matmuls of a context read their experts through per-expert pointer tables
// (ggml_mul_mat_id_set_expert_table). An entry points either at a slot of the T0 pool on the layer's device or at the
// expert's T1 copy in pinned host memory, which the GPU reads over PCIe (zero-copy). Hot experts are promoted from T1
// into T0 between batches, with uploads that overlap the next batch's compute.
//
// Two modes, picked from the T1 budget:
//   resident - T1 holds every bound expert, pinned for the context's lifetime. Tables always point at valid memory, no
//              host synchronization during compute. Pipeline parallelism stays available.
//   stream   - T1 is smaller than the experts. Each routed matmul of a bound layer is split in two branches that sum:
//                device branch - the experts in T0 or pinned in T1 for this batch (zero-copy), every other entry
//                                points at a zero matrix (or is NULL on the CPU, which skips it)
//                CPU branch    - a fetch op on the CPU backend reads the layer's selected experts, loads the ones the
//                                device branch does not have into T1 (T2/T3 through the I/O engine) and builds a table
//                                of only those; the CPU MUL_MAT_IDs skip every other expert (NULL entries)
//              For every (expert slot, token) exactly one branch is non-zero, so the sum is exact. There is no host
//              callback per layer: the scheduler moves the ids and the activations to the CPU like for any CPU split,
//              and pipeline parallelism stays on. Which T1 experts the device reads zero-copy and which ones stay on
//              the CPU path is decided per batch by the cost model (llama-expert-cost.h).
//
// Stream mode extras (P4):
//   waves         - when the experts one layer may select in a ubatch do not fit in the T1 room left for misses, the
//                   CPU branch of each matmul runs in W waves: wave k loads and computes only the k-th group of the
//                   missing experts, the wave outputs sum (disjoint experts, so the sum is exact). Slow path: each wave
//                   pins whole experts, so with W > 1 an expert is read once per matmul instead of once per ubatch.
//   prefill route - in graphs of at least `prefill_min_tokens` tokens the fetch op may also upload busy missing
//                   experts into scratch slots of the layer's T0 pool and point the device table at them (the device
//                   branch of such a graph reads its table from the fetch op, so it waits for it); the cost model
//                   picks upload or CPU per expert from its token count. Decode graphs keep the sync-free layout.
//   prefetch      - router lookahead (the router of layer il+d applied to layer il's FFN input) plus a temporal
//                   score per layer predicts the experts of the next layers; the fetch op of layer il starts T2/T3
//                   -> T1 loads for them (probation segment of the SLRU, never pinned), cancels queued predictions the
//                   real router did not pick, and keeps precision/recall/timely/late statistics. Off during prefill.
//   eviction      - T0 heat and the T1 eviction score add the router weight to the selection count (recency decayed),
//                   so low-weight one-off selections are evicted first.
//
// Layers on a device without table support (or a GPU that cannot read the T1 arena) are left unbound and use the
// model's expert tensors as before.

// host memory for T1 from one buffer of a pinned host buffer type (e.g. CUDA), sub-allocated; with unified addressing
// the returned addresses are valid table entries on every GPU of that backend (device_accessible)
std::shared_ptr<llama_expert_host_allocator> llama_expert_pinned_allocator(ggml_backend_dev_t dev, ggml_backend_buffer_type_t host_buft, size_t size);

struct llama_expert_runtime_stats {
    uint64_t batches        = 0;
    uint64_t ubatches       = 0;
    uint64_t selections     = 0; // routed expert selections observed (per token and slot), all ubatches
    uint64_t hits_t0        = 0; // of which the expert was in T0
    uint64_t hits_zc        = 0; // of which the device read the expert zero-copy from T1
    uint64_t promotions     = 0;
    uint64_t demotions      = 0;
    uint64_t bytes_uploaded = 0;
    uint64_t bytes_copied_t0 = 0; // graphs that read the model tensors (prompt sizes): expert bytes copied from T0 instead of crossing PCIe
    uint32_t slots_used     = 0;
    uint32_t slots_total    = 0;

    // stream mode
    uint64_t cpu_layers     = 0; // layer computes that ran the CPU miss branch with at least one expert
    uint64_t cpu_experts    = 0; // experts computed by the CPU miss branch
    uint64_t cpu_loads      = 0; // of which the expert was not READY in T1 when fetched (T2/T3 load or join)
    uint64_t zc_pinned      = 0; // experts the device reads zero-copy in the current batch
    uint64_t zc_bytes       = 0;

    // cost model decisions for T1 experts not in T0 (per batch and expert considered)
    uint64_t route_zero_copy = 0;
    uint64_t route_cpu       = 0;
    uint64_t route_upload    = 0;

    uint64_t id_readbacks    = 0; // device -> host copies of the ids (one per device and ubatch)

    // waves (stream mode, T1 too small for the misses of one layer)
    uint64_t wave_layers     = 0; // layer computes whose CPU branch ran in more than one wave
    uint64_t waves           = 0; // waves run (every part)

    // prefill route: busy missing experts uploaded into T0 scratch slots inside a graph
    uint64_t inbatch_uploads      = 0;
    uint64_t inbatch_upload_bytes = 0;

    // misses skipped because their router weight was below LLAMA_EXPERT_SKIP_MISS_WEIGHT (approximation, off by default)
    uint64_t skipped_misses  = 0;

    // prefetch (llama-expert-prefetch.h)
    uint64_t pf_predicted    = 0; // experts predicted for a layer (unique per layer step)
    uint64_t pf_issued       = 0; // of which a T1 load was queued (not in T1 yet)
    uint64_t pf_useful       = 0; // predicted and then selected
    uint64_t pf_selected     = 0; // unique selections of the layers that had a prediction
    uint64_t pf_cancelled    = 0; // queued prefetches dropped because the router did not pick them
    uint64_t pf_timely       = 0; // CPU misses that were predicted and READY when fetched
    uint64_t pf_late         = 0; // CPU misses that were predicted but still loading when fetched
    double   pf_late_wait_us = 0; // total wait for the late ones
};

// the branches of one routed-expert matmul of a bound layer
struct llama_expert_binding {
    ggml_tensor * experts     = nullptr; // device branch: placeholder `as`
    ggml_tensor * table       = nullptr; // device branch: pointer table
    ggml_tensor * cpu_experts = nullptr; // stream mode: CPU miss branch placeholder, nullptr otherwise
    ggml_tensor * cpu_table   = nullptr; // stream mode: CPU miss branch table (output of the layer's fetch op)
    int           n_waves     = 1;       // stream mode: > 1 = build the CPU branch with cpu_wave_table(), cpu_table is nullptr

    // slot-remap flavor (devices that cannot read pointer tables, e.g. Vulkan): `experts` is the T0 slot array of this
    // part and `host_experts` the model's own pinned expert tensor, read by the device over PCIe; the ids of the matmul
    // are remapped per branch with remap_ids() (-1 = this branch does not compute the slot), `table` is nullptr
    ggml_tensor * host_experts = nullptr;
};

class llama_expert_runtime {
public:
    // vram_size: T0 bytes per device, 0 = no T0 (every expert is read from T1)
    // t1_alloc:  the T1 arena; GPU layers are only bound if it is device_accessible() for the layer's device
    // n_threads: CPU threads, for the cost microbenchmark
    // opts:      tuning (llama_context_params::expert_opts, falling back to the LLAMA_EXPERT_* environment)
    llama_expert_runtime(const llama_model & model, llama_expert_residency & mgr, uint64_t vram_size,
            const llama_expert_host_allocator * t1_alloc, uint32_t n_ubatch, int n_threads,
            const llama_expert_opts & opts = {});
    ~llama_expert_runtime();

    bool empty()       const; // no layer is bound
    bool stream_mode() const;

    // resident mode, pointer-table layers: a graph of at least this many tokens reads the model tensors instead (the
    // scheduler offloads the matmul and uploads the experts it uses, T0 experts copied on the device), because the
    // zero-copy reads of the T0 misses from inside the kernels are far slower at prompt sizes
    bool use_model_tensors(int64_t n_tokens) const;

    //
    // graph build
    //

    // the device branch of expert tensor w of a bound layer; false if w is not bound
    bool bind(const ggml_tensor * w, ggml_tensor ** experts, ggml_tensor ** table) const;

    // both branches of expert tensor w for the graph being built; in stream mode the layer's fetch op is created on
    // first use (observe_ids must have run for the layer); false if w is not bound or cannot be computed this way
    bool bind(ggml_context * ctx, const ggml_tensor * w, llama_expert_binding & b);

    // record the expert ids of layer il: returns a node that copies ids [n_used, n_tokens] into the runtime's
    // persistent buffer (add it to the graph), or nullptr if the layer is not bound or the shape does not fit
    //   weights   - the router weights of the selection [1, n_used, n_tokens] (optional): heat, eviction score and the
    //               low-weight miss skip
    //   x         - the FFN input of the layer [n_embd, n_tokens] (optional): router lookahead of the next layers
    //   gating_op - llama_expert_gating_func_type of the model, for the lookahead scores
    ggml_tensor * observe_ids(ggml_context * ctx, int il, ggml_tensor * ids,
            ggml_tensor * weights = nullptr, ggml_tensor * x = nullptr, int gating_op = 0);

    // slot-remap flavor: the ids of layer il's matmuls for the T0 branch and for the host (zero-copy) branch, built from the
    // selected expert ids [n_used, n_tokens]; false if the layer is not bound that way or the graph is too large for it
    // (then use the plain model tensors)
    bool remap_ids(ggml_context * ctx, int il, ggml_tensor * ids, ggml_tensor ** ids_dev, ggml_tensor ** ids_host);

    // large graphs read the model tensors, offloaded by the scheduler one used expert at a time: the experts that sit in T0
    // (slot-remap flavor) are copied from the slot array on the device instead of crossing PCIe again. Copies the run of
    // experts starting at e (up to `last`) and returns its length, 0 if expert e is not in T0
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // the copy node of layer il's router weights made by the last observe_ids (add it to the graph), nullptr if none
    ggml_tensor * weights_node(int il) const;

    // waves (llama_expert_binding::n_waves > 1): the CPU table of wave k of expert tensor w; `after` is the CPU matmul of
    // the previous wave of w (nullptr for wave 0). The fetch of a wave runs after `after`, and after the last wave of the
    // previous expert tensor of the layer (recorded with cpu_wave_done), so the waves never hold more than one group.
    ggml_tensor * cpu_wave_table(ggml_context * ctx, const ggml_tensor * w, int k, ggml_tensor * after);
    void          cpu_wave_done (const ggml_tensor * w, ggml_tensor * last);

    //
    // compute
    //

    // between batches, with every backend idle: account the ids of the previous batch, finish uploads, demote, decide
    // the zero-copy set (cost model), write the tables and start the next promotions
    //   n_tokens - tokens per ubatch of the batch that follows (for the cost model)
    void begin_batch(uint32_t n_tokens);

    // after the graph of a ubatch was submitted: one async device -> host copy of its ids per device, consumed by the
    // next begin_batch (so the heat counts every ubatch)
    void end_ubatch(ggml_backend_sched_t sched);

    llama_expert_runtime_stats stats() const;

    // device and pinned host buffers of the runtime (T0 pools, tables, id rings), for llama_memory_breakdown and --fit
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// the runtime of a context, nullptr if expert residency is off or no layer is bound (tests, diagnostics)
const llama_expert_runtime * llama_get_expert_runtime(const llama_context * ctx);
