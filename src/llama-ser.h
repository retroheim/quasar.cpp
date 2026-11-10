#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>

// smart expert reduction (ported from ik_llama.cpp PR #239, own implementation)
//
// of the top-k routed experts of a token (sorted by router score), keep slot i if i < min_experts or
// score[i] >= thresh * score[0]; the weight of a dropped slot becomes 0. The id of a dropped slot is:
//   - SKIP: -1 (MUL_MAT_ID and ADD_ID write zero rows), only if every backend of the schedule honours it
//   - DUP:  the id of slot 0, so the token lists that expert twice. CPU and Vulkan take duplicates, CUDA/HIP do not
//           (ggml-cuda/mmid.cu mm_ids_helper keeps one slot per token and expert), so DUP is for those two only
// OFF means SER is not applied to the graph (a warning says why)
enum llama_ser_ids {
    LLAMA_SER_IDS_OFF,
    LLAMA_SER_IDS_SKIP,
    LLAMA_SER_IDS_DUP,
};

struct llama_ser_result {
    ggml_tensor * weights = nullptr; // [1, k, n_tokens], masked
    ggml_tensor * ids     = nullptr; // [k, n_tokens] I32, the ids for the expert matmuls
};

// scores  - [1, k, n_tokens] router scores of the selected experts, non-increasing along k
// weights - [1, k, n_tokens] routing weights of the selected experts (before normalization)
// ids     - [k, n_tokens] selected expert ids
llama_ser_result llama_ser_build(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * weights, ggml_tensor * ids,
        int min_experts, float thresh, llama_ser_ids mode);

// what a backend does with the ids of MUL_MAT_ID
struct llama_ser_caps {
    bool skip_ids; // an id of -1 selects no expert (zero rows)
    bool dup_ids;  // an expert may appear twice in the ids of one token
};

// CPU and ACCEL devices run MUL_MAT_ID in ggml-cpu; a device with the "ggml_backend_mul_mat_id_skip_ids" marker (Vulkan)
// has both; any other backend (CUDA, HIP, MUSA, Metal, SYCL, ...) has neither as far as is known
llama_ser_caps llama_ser_backend_caps(ggml_backend_dev_t dev);

// the mode for a schedule with the given backends; has_offload = MoE cache or expert residency (their slot maps and
// pointer tables need valid ids, so -1 is out). Writes the reason to *why when the result is OFF
llama_ser_ids llama_ser_pick_ids(const std::vector<llama_ser_caps> & caps, bool has_offload, const char ** why = nullptr);

// llama_ser_pick_ids for the backends of sched, with one warning per process when the result is OFF;
// LLAMA_SER_IDS=auto|skip|dup forces a mode (LLAMA_SER_SKIP_IDS=1|0 is the old name of skip|dup)
llama_ser_ids llama_ser_plan(ggml_backend_sched_t sched, bool has_offload);
