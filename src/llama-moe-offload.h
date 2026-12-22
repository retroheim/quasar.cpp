#pragma once

#include "ggml-backend.h"

#include <functional>
#include <map>
#include <memory>

class llama_moe_cache;
class llama_expert_runtime;
struct llm_graph_context;

// per-layer state from llama_moe_offload::begin_layer, passed to each mul_mat_id of the layer
struct llama_moe_offload_layer {
    ggml_tensor * slots = nullptr; // MoE cache: slots of the selected experts [n_used, n_tokens]
    ggml_tensor * cpu_ids = nullptr; // MoE cache with a CPU share: misses computed from the host experts, -1 for the others
    bool          cached  = true;  // MoE cache: slots index the cache (false: the CPU part, slots index the host experts)
    int           il      = -1;    // MoE cache: the layer of the lookup
    bool          bound = false;   // expert residency: the layer reads its experts through pointer tables
    ggml_tensor * slots_host = nullptr; // expert residency, slot-remap flavor: ids of the zero-copy branch (slots = T0 branch)
};

// MoE expert offload: how the routed-expert matmuls of host-resident layers find their experts
//
// two implementations share this interface:
//   - llama_moe_cache (upstream, --moe-cache-mib): a device cache of recently used experts addressed by slot maps
//   - llama_expert_runtime (tiered expert residency, --expert-ram-mib): per-expert pointer tables over
//     T0 (VRAM) / T1 (pinned RAM) / T2 (blob dir) / T3 (GGUF), with a CPU branch for the experts no device holds
//
// build_moe_ffn and build_lora_mm_id only talk to this interface, so either implementation (or none) can back a context
class llama_moe_offload {
public:
    virtual ~llama_moe_offload() = default;

    virtual const char * name() const = 0;

    // graph-building helpers handed over by llm_graph_context
    struct build_ctx {
        ggml_context *       ctx;
        ggml_cgraph *        gf;
        ggml_backend_sched_t sched;
        std::function<void(ggml_tensor *, const char *, int)> cb;
        const llm_graph_context * g; // the whole graph context, for the upstream MoE cache graph helpers
    };

    using layer = llama_moe_offload_layer;

    // after routing, before the expert matmuls of layer il; may add nodes to the graph
    //   selected - [n_used, n_tokens] expert ids, weights - [1, n_used, n_tokens] (optional),
    //   x - the FFN input [n_embd, n_tokens] (optional), w_* - the expert tensors of the layer (nullptr if absent)
    //   weight_before_ffn - the router weights scale the expert input
    //   biases - the gate or up projection of the experts has a bias
    virtual layer begin_layer(const build_ctx & b, int il, ggml_tensor * selected, ggml_tensor * weights,
            ggml_tensor * x, int gating_op, bool weight_before_ffn,
            ggml_tensor * w_up, ggml_tensor * w_gate, ggml_tensor * w_down, ggml_tensor * w_gate_up, bool biases) = 0;

    // the routed experts of a layer up to the down projection [n_embd, n_used, n_tokens]: build(l) builds them with the
    // expert matmuls of layer state l; the MoE cache with a CPU share builds them twice (cache and host experts) and adds
    using build_experts_fn = std::function<ggml_tensor *(const layer * l)>;
    virtual ggml_tensor * build_experts(const build_ctx & /*b*/, const layer & l, const build_experts_fn & build) {
        return build(&l);
    }

    // the routed-expert matmul of w for layer state l, nullptr to use the plain ggml_mul_mat_id
    // l is nullptr for expert matmuls outside build_moe_ffn; set_prec applies the precision policy to every matmul node
    virtual ggml_tensor * mul_mat_id(const build_ctx & b, const layer * l, ggml_tensor * w, ggml_tensor * cur,
            ggml_tensor * ids, const std::function<void(ggml_tensor *)> & set_prec) = 0;

    // the tensor a matmul of w reads in place of w (Hadamard graph verification), nullptr if none
    virtual const ggml_tensor * alias(const ggml_tensor * w) const = 0;

    // ggml_backend_sched copy callback hooks
    virtual bool    copy(ggml_backend_t, const ggml_tensor *, ggml_tensor *, ggml_cgraph *) { return false; }
    virtual int64_t copy_experts(ggml_backend_t, const ggml_tensor *, ggml_tensor *, int64_t, int64_t) { return 0; }

    // batch lifecycle (expert residency: promotions, cost model decisions, id readback)
    virtual void begin_batch(uint32_t /*n_tokens*/) {}
    virtual void end_ubatch(ggml_backend_sched_t /*sched*/) {}

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const { return {}; }

    // counters common to both implementations
    struct stats_t {
        uint64_t selections     = 0; // expert selections the offload resolved
        uint64_t device_hits    = 0; // of which a device already held the expert
        uint64_t cpu_experts    = 0; // experts computed by the CPU (expert residency stream mode, MoE cache CPU share)
        uint64_t bytes_uploaded = 0; // host -> device expert bytes
    };
    virtual stats_t stats() const = 0;
};

// one summary line for the context log, the same for both implementations
void llama_moe_offload_log_stats(const llama_moe_offload & off);

std::unique_ptr<llama_moe_offload> llama_moe_offload_from_cache  (llama_moe_cache & cache);
std::unique_ptr<llama_moe_offload> llama_moe_offload_from_runtime(llama_expert_runtime & rt);
