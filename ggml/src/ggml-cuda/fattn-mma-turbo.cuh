// Fused TurboQuant MMA flash-attention DECODE launcher.
//
// Host-side case launcher for the GQA-packed MMA path with turbo KV. It is the f16 MMA case launcher
// (ggml_cuda_flash_attn_ext_mma_f16_case in fattn-mma-f16.cuh) instantiated with the turbo K / V types: the
// kernel reads the turbo cache in place (byte strides, need_f16_K = need_f16_V = false, single-stage loading)
// and the turbo tile loaders dequantize raw blocks straight into the shared K/V tiles, in the same layout the
// F16 loader produces. Q is ALREADY rotated at the graph level (src/llama-graph.cpp) and the FA output is
// inverse-rotated there too, so this path does NO inline FWHT and NO src swap (that would double-rotate Q).

#pragma once

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"

template <int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V>
void ggml_cuda_flash_attn_ext_mma_turbo_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static_assert(ggml_cuda_fattn_mma_kv_turbo(type_K) && ggml_cuda_fattn_mma_kv_turbo(type_V), "turbo K/V types expected");
    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, ncols1, ncols2, type_K, type_V>(ctx, dst);
}


#define DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, ncols1, ncols2, tK, tV)                  \
    template void ggml_cuda_flash_attn_ext_mma_turbo_case                           \
    <DKQ, DV, ncols1, ncols2, tK, tV>(ggml_backend_cuda_context & ctx, ggml_tensor * dst)

// The reachable (ncols1, ncols2) set for Q->ne[1] in {1..4} with turing_mma_available
// is exactly: (1,8),(2,8),(4,8),(2,4),(4,4),(4,2),(8,1). Declare those externs only.
#define DECL_FATTN_MMA_TURBO_ALL(DKQ, DV, tK, tV)        \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 1, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 2, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 8, 1, tK, tV); \

DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO6_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO6_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO5_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO5_0);
// turbo6_0 / turbo5_0 K over a turbo3 V: the 6-or-5-bit K, 3-bit V pairs
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO3_0);
// turbo4 V under a turbo6_0 / turbo5_0 K, and turbo5_0 V under a turbo6_0 K (head dim 256 only)
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO5_0);
