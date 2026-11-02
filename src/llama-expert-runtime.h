#pragma once

#include "llama-expert-residency.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>

struct llama_model;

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
//   sync     - T1 is smaller than the experts. After the router of each layer runs, an eval callback reads the selected
//              experts, loads the missing ones into T1 (T2/T3) and updates that layer's tables before its matmuls.
//
// Layers on a device without table support (or a GPU when T1 is not pinned) are left unbound and use the model's
// expert tensors as before.

// host memory for T1 from one buffer of a pinned host buffer type (e.g. CUDA), sub-allocated; with unified addressing
// the returned addresses are valid table entries on every GPU of that backend
std::shared_ptr<llama_expert_host_allocator> llama_expert_pinned_allocator(ggml_backend_buffer_type_t host_buft, size_t size);

struct llama_expert_runtime_stats {
    uint64_t batches        = 0;
    uint64_t selections     = 0; // routed expert selections observed (per token and slot)
    uint64_t hits_t0        = 0; // of which the expert was in T0
    uint64_t sync_layers    = 0; // layers resolved by the sync-mode callback
    uint64_t sync_loads     = 0; // experts loaded into T1 during compute (sync mode)
    uint64_t promotions     = 0;
    uint64_t demotions      = 0;
    uint64_t bytes_uploaded = 0;
    uint32_t slots_used     = 0;
    uint32_t slots_total    = 0;
};

class llama_expert_runtime {
public:
    // vram_size: T0 bytes per device, 0 = no T0 (every expert is read from T1)
    // t1_device_accessible: the T1 allocator is pinned host memory that GPUs can read; GPU layers are only bound if true
    llama_expert_runtime(const llama_model & model, llama_expert_residency & mgr, uint64_t vram_size,
            bool t1_device_accessible, uint32_t n_ubatch);
    ~llama_expert_runtime();

    bool empty()     const; // no layer is bound
    bool sync_mode() const;

    //
    // graph build
    //

    // the placeholder `as` and the pointer table for the expert tensor w of a bound layer; false if w is not bound
    bool bind(const ggml_tensor * w, ggml_tensor ** experts, ggml_tensor ** table) const;

    // record the expert ids of layer il: returns a node that copies ids [n_used, n_tokens] into the runtime's
    // persistent buffer (add it to the graph), or nullptr if the layer is not bound or the shape does not fit
    ggml_tensor * observe_ids(ggml_context * ctx, int il, ggml_tensor * ids);

    //
    // compute
    //

    // between batches, with every backend idle: account the last ids, finish uploads, demote, write the tables and
    // start the next promotions
    void begin_batch();

    // sync mode eval callback: is t an id node of a bound layer; resolve its selected experts
    bool eval_ask(const ggml_tensor * t) const;
    void eval(const ggml_tensor * t);

    llama_expert_runtime_stats stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
