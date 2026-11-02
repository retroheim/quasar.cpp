#pragma once

#include "llama-expert-cost.h"
#include "llama-expert-residency.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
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
};

// the branches of one routed-expert matmul of a bound layer
struct llama_expert_binding {
    ggml_tensor * experts     = nullptr; // device branch: placeholder `as`
    ggml_tensor * table       = nullptr; // device branch: pointer table
    ggml_tensor * cpu_experts = nullptr; // stream mode: CPU miss branch placeholder, nullptr otherwise
    ggml_tensor * cpu_table   = nullptr; // stream mode: CPU miss branch table (output of the layer's fetch op)
};

class llama_expert_runtime {
public:
    // vram_size: T0 bytes per device, 0 = no T0 (every expert is read from T1)
    // t1_alloc:  the T1 arena; GPU layers are only bound if it is device_accessible() for the layer's device
    // n_threads: CPU threads, for the cost microbenchmark
    llama_expert_runtime(const llama_model & model, llama_expert_residency & mgr, uint64_t vram_size,
            const llama_expert_host_allocator * t1_alloc, uint32_t n_ubatch, int n_threads);
    ~llama_expert_runtime();

    bool empty()       const; // no layer is bound
    bool stream_mode() const;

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
    ggml_tensor * observe_ids(ggml_context * ctx, int il, ggml_tensor * ids);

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

    const llama_expert_cost_model & cost_model() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// the runtime of a context, nullptr if expert residency is off or no layer is bound (tests, diagnostics)
const llama_expert_runtime * llama_get_expert_runtime(const llama_context * ctx);
