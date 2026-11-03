#pragma once

#include "llama-expert-opts.h"

#include <cstdint>
#include <vector>

// Expert prefetch prediction for the tiered expert residency [EXPERIMENTAL]
//
// Idea from FATE (AGPL-3.0), clean-room implementation from a behavioral spec: no FATE code was used.
//
// Two sources predict the experts a later layer will select, and the stream mode starts T2/T3 -> T1 loads for them
// ahead of the layer (into the probation segment of the RAM tier, never pinned):
//   router   - the router of layer il+d applied to layer il's FFN input (a small matmul in the graph), keeping the
//              top ceil(alpha*k) experts per token whose router probability reaches tau; scores summed over the tokens
//   temporal - an exponential moving average of each layer's past selections (per ubatch), which also predicts the
//              early layers of the next token
// The tracker keeps the bookkeeping: what was predicted per layer, what to cancel once the real selection is known,
// and the precision / recall / timeliness statistics.

enum llama_expert_prefetch_mode {
    LLAMA_EXPERT_PREFETCH_OFF             = 0,
    LLAMA_EXPERT_PREFETCH_TEMPORAL        = 1,
    LLAMA_EXPERT_PREFETCH_ROUTER          = 2,
    LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL = 3,
};

struct llama_expert_prefetch_params {
    int      mode          = LLAMA_EXPERT_PREFETCH_OFF;
    float    alpha         = 1.5f;  // router candidates per token: ceil(alpha * n_expert_used)
    float    tau           = 0.05f; // minimum router probability of a candidate
    int      depth         = 2;     // router lookahead in layers (1..4)
    int      t_depth       = 4;     // temporal lookahead in layers, wraps into the next token's first layers
    float    t_decay       = 0.7f;  // EMA decay per ubatch
    float    t_min         = 0.1f;  // minimum EMA for a temporal candidate
    float    w_router      = 1.0f;
    float    w_temporal    = 0.5f;
    uint32_t max_per_layer = 0;     // experts prefetched per layer step, 0 = 2 * n_expert_used
    float    prefill_theta = 0.5f;  // skip prediction when n_tokens * n_used >= theta * n_expert

    // LLAMA_EXPERT_PREFETCH=off|temporal|router|router+temporal, LLAMA_EXPERT_PREFETCH_{ALPHA,TAU,DEPTH,TEMPORAL_DEPTH,
    // DECAY,MAX}
    static llama_expert_prefetch_params from_env();
    static llama_expert_prefetch_params from_opts(const llama_expert_opts & opts); // opts first, then the environment

    bool router()   const { return mode == LLAMA_EXPERT_PREFETCH_ROUTER   || mode == LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL; }
    bool temporal() const { return mode == LLAMA_EXPERT_PREFETCH_TEMPORAL || mode == LLAMA_EXPERT_PREFETCH_ROUTER_TEMPORAL; }
};

const char * llama_expert_prefetch_mode_name(int mode);
// -1 if the name is unknown
int          llama_expert_prefetch_mode_from_name(const char * name);

struct llama_expert_prefetch_stats {
    uint64_t predicted = 0; // unique experts predicted per layer step
    uint64_t useful    = 0; // of which selected
    uint64_t selected  = 0; // unique selections of the layer steps that had a prediction
    uint64_t timely    = 0; // demanded misses that were predicted and READY
    uint64_t late      = 0; // demanded misses that were predicted and still loading
    double   late_wait_us = 0.0;

    double precision() const { return predicted ? (double) useful / predicted : 0.0; }
    double recall()    const { return selected  ? (double) useful / selected  : 0.0; }
};

// not thread-safe; one per context, used by the fetch ops (which run one at a time on the CPU backend)
class llama_expert_prefetch_tracker {
public:
    // layers are indices 0..n_expert.size()-1 (the bound layers of the runtime), each with its expert count
    void init(const std::vector<int32_t> & n_expert, float t_decay);

    // experts predicted for layer li; merged with earlier predictions for the same layer until it is resolved
    void record(int32_t li, const int32_t * ids, size_t n);

    // the selection of layer li is known (unique experts): updates the statistics, makes predicted() answer for this
    // step and returns the predicted experts that were not selected (to cancel); the pending prediction is cleared
    std::vector<int32_t> resolve(int32_t li, const int32_t * selected, size_t n);

    // was e predicted for layer li in the step resolved last?
    bool predicted(int32_t li, int32_t e) const;

    // a demanded miss of the step: predicted or not, READY or still loading when requested, how long it was waited for
    void demand(bool was_predicted, bool ready, double wait_us);

    // temporal source: fold the selection of layer li into its EMA, and the experts with the highest EMA (>= t_min)
    void                 observe     (int32_t li, const int32_t * selected, size_t n);
    std::vector<int32_t> temporal_top(int32_t li, size_t n_max, float t_min) const;
    float                temporal    (int32_t li, int32_t e) const;

    const llama_expert_prefetch_stats & stats() const { return st_; }

    int32_t n_layers() const { return (int32_t) layers_.size(); }

private:
    struct layer {
        std::vector<uint8_t> pending; // predicted, not resolved yet
        std::vector<uint8_t> last;    // predicted in the step resolved last
        std::vector<float>   ema;
        bool                 any_pending = false;
    };
    std::vector<layer>          layers_;
    float                       decay_ = 0.7f;
    llama_expert_prefetch_stats st_;
};
