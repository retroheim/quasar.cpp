#pragma once

#include "common.cuh"
#include "ggml.h"

// GGML_OP_GATED_DELTA_NET_REPLAY (rollback by replay, see ggml_gated_delta_net_replay in ggml.h): re-applies the
// stored update records onto the base state, then runs the scalar-gate recurrence over the batch, writing the
// attention output, the new base state and the new records into dst. Scalar gate only, F32.
void ggml_cuda_op_gated_delta_net_replay(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_gated_delta_net_replay_supported(const ggml_tensor * op);
