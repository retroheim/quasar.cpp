#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>

// smart expert reduction (ported from ik_llama.cpp PR #239, own implementation)
//
// of the top-k routed experts of a token (sorted by router score), keep slot i if i < min_experts or
// score[i] >= thresh * score[0]; the weight of a dropped slot becomes 0. The id of a dropped slot is:
//   - SKIP: -1 (MUL_MAT_ID writes zero rows, ADD_ID leaves the row), only if every backend of the schedule honours it
//           (CPU, Vulkan, and CUDA/HIP/MUSA since 2026-11-21)
//   - DUP:  the id of slot 0, so the token lists that expert twice. CPU, Vulkan and CUDA/HIP/MUSA (since the linear MoE
//           tiles of the MMQ, upstream #31047) take duplicates; preferred over UNIQUE (no extra expert to read)
//   - UNIQUE: the id at rank k+i of the full descending sort of the router scores, an expert that is not selected for
//           the token: no id repeats, any backend takes it, the dropped slot still costs a full expert (no speedup) and
//           the spare expert may not be resident, so it is not used with the MoE cache or expert residency
// OFF means SER is not applied to the graph (a warning says why)
enum llama_ser_ids {
    LLAMA_SER_IDS_OFF,
    LLAMA_SER_IDS_SKIP,
    LLAMA_SER_IDS_DUP,
    LLAMA_SER_IDS_UNIQUE,
};

struct llama_ser_result {
    ggml_tensor * weights = nullptr; // [1, k, n_tokens], masked
    ggml_tensor * ids     = nullptr; // [k, n_tokens] I32, the ids for the expert matmuls
};

// scores  - [1, k, n_tokens] router scores of the selected experts, non-increasing along k
// weights - [1, k, n_tokens] routing weights of the selected experts (before normalization)
// ids     - [k, n_tokens] selected expert ids, the first k rows of sorted
// sorted  - [n_expert, n_tokens] expert ids in descending score order, n_expert >= 2k (UNIQUE only, else may be nullptr)
llama_ser_result llama_ser_build(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * weights, ggml_tensor * ids,
        ggml_tensor * sorted, int min_experts, float thresh, llama_ser_ids mode);

// what a backend does with the ids of MUL_MAT_ID
struct llama_ser_caps {
    bool skip_ids; // an id of -1 selects no expert (zero rows)
    bool dup_ids;  // an expert may appear twice in the ids of one token
};

// CPU and ACCEL devices run MUL_MAT_ID in ggml-cpu; a device with the "ggml_backend_mul_mat_id_skip_ids" marker (Vulkan,
// CUDA/HIP/MUSA) has both, one with only "ggml_backend_mul_mat_id_dup_ids" dup_ids only; any other backend (Metal, SYCL,
// ...) has neither as far as is known
llama_ser_caps llama_ser_backend_caps(ggml_backend_dev_t dev);

// the mode for a schedule with the given backends; has_offload = MoE cache or expert residency (their slot maps and
// pointer tables need valid ids, so -1 is out, and a spare expert would be uploaded); can_unique = the sorted ids are
// available for UNIQUE. Writes the reason to *why when the result is OFF
llama_ser_ids llama_ser_pick_ids(const std::vector<llama_ser_caps> & caps, bool has_offload, bool can_unique, const char ** why = nullptr);

// llama_ser_pick_ids for the backends of sched, with one warning per process when the result is OFF;
// LLAMA_SER_IDS=auto|skip|dup|unique forces a mode (LLAMA_SER_SKIP_IDS=1|0 is the old name of skip|dup)
llama_ser_ids llama_ser_plan(ggml_backend_sched_t sched, bool has_offload, bool can_unique);
