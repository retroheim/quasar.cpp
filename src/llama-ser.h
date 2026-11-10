#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// smart expert reduction (ported from ik_llama.cpp PR #239, own implementation)
//
// of the top-k routed experts of a token (sorted by router score), keep slot i if i < min_experts or
// score[i] >= thresh * score[0]; the weight of a dropped slot becomes 0. The id of a dropped slot is:
//   - ids_reuse: the id of slot 0 (an expert already selected), valid for every backend and for the MoE offload
//   - ids_skip:  -1 (MUL_MAT_ID and ADD_ID write zero rows), only if every backend of the schedule honours it
struct llama_ser_result {
    ggml_tensor * weights   = nullptr; // [1, k, n_tokens], masked
    ggml_tensor * ids_reuse = nullptr; // [k, n_tokens] I32
    ggml_tensor * ids_skip  = nullptr; // [k, n_tokens] I32, nullptr if not requested
};

// scores  - [1, k, n_tokens] router scores of the selected experts, non-increasing along k
// weights - [1, k, n_tokens] routing weights of the selected experts (before normalization)
// ids     - [k, n_tokens] selected expert ids
llama_ser_result llama_ser_build(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * weights, ggml_tensor * ids,
        int min_experts, float thresh, bool skip_ids);

// true if every backend that can run MUL_MAT_ID in sched writes zero rows for an id of -1
// (CPU, and GPU backends with the "ggml_backend_mul_mat_id_skip_ids" marker); LLAMA_SER_SKIP_IDS=0|1 overrides
bool llama_ser_sched_skips_ids(ggml_backend_sched_t sched);
