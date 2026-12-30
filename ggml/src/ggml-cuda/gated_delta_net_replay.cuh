#pragma once

#include "common.cuh"
#include "ggml.h"

// GGML_OP_GATED_DELTA_NET_REPLAY (rollback by replay, see ggml_gated_delta_net_replay in ggml.h): re-applies the
// stored update records onto the base state, then runs the scalar-gate recurrence over the batch, writing the
// attention output, the new base state and the new records into dst (or directly into the cache when fused).
struct ggml_cuda_gdn_replay_fused {
    float *         base           = nullptr;
    float *         rec            = nullptr;
    const int64_t * rec_rows       = nullptr;
    int64_t         rec_row_stride = 0;
    int64_t         rec_seq_stride = 0;
};

struct ggml_cuda_gdn_replay_raw_gates {
    const float * g       = nullptr;
    const float * beta    = nullptr;
    const float * dt_bias = nullptr;
    const float * a       = nullptr;
};

void ggml_cuda_gdn_replay_set_raw_gates(
        int device, const ggml_tensor * gdn, const ggml_cuda_gdn_replay_raw_gates & gates);

bool ggml_cuda_gdn_replay_take_raw_gates(
        int device, const ggml_tensor * gdn, ggml_cuda_gdn_replay_raw_gates & gates);

void ggml_cuda_op_gated_delta_net_replay(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gdn_replay_fused * fused = nullptr);

bool ggml_cuda_gated_delta_net_replay_supported(const ggml_tensor * op);
