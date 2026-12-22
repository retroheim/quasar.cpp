#include "common.cuh"
#include "turbo-innerq.cuh"
#include <cstring>

// Host-side shared state for InnerQ cross-TU communication
TURBO_IQ_API bool  g_innerq_finalized = false;
TURBO_IQ_API float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static bool g_innerq_tensor_needs_update = false;
static ggml_backend_buffer_type_t g_innerq_buft = nullptr;

TURBO_IQ_API const float * turbo_innerq_scale_inv(ggml_backend_buffer_type_t buft) {
    return buft == g_innerq_buft ? g_innerq_scale_inv_host : nullptr;
}

void turbo_innerq_publish(const float * scale_inv, int group_size) {
    for (int i = 0; i < group_size && i < INNERQ_MAX_CHANNELS; i++) {
        g_innerq_scale_inv_host[i] = scale_inv[i];
    }
    for (int i = group_size; i < INNERQ_MAX_CHANNELS; i++) {
        g_innerq_scale_inv_host[i] = 1.0f;
    }
    // SET_ROWS activates the scales on the current device only.
    g_innerq_buft = ggml_backend_cuda_buffer_type(ggml_cuda_get_device());
    g_innerq_finalized = true;
    g_innerq_tensor_needs_update = true;
}

TURBO_IQ_API bool turbo_innerq_needs_tensor_update(void) {
    return g_innerq_tensor_needs_update;
}

TURBO_IQ_API void turbo_innerq_mark_tensor_updated(void) {
    g_innerq_tensor_needs_update = false;
}
