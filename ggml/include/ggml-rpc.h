#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    11
#define RPC_PROTO_MINOR_VERSION    0
// quasar: 1 = upstream 11.0.0 + fork ggml_type ids (TQ3_4S 53, PQ1_0 95, PQ2_0M 96, TURBO2_0 132, ...) and op count 102
// (fork patch history under major 10: 6: ggml_type 53 is TQ3_4S, TURBO2_0 moved to 132; 7: PQ2_0M 159 -> 96, PQ1_0 = 95)
#define RPC_PROTO_PATCH_VERSION    1

#ifdef  __cplusplus
// 102 = upstream 101 + PrismML GATED_DELTA_NET_REPLAY (TheTom TURBO_WHT is expressed with upstream FWHT ops since patch 4)
static_assert(GGML_OP_COUNT == 102, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
