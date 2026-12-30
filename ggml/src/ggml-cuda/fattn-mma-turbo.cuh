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
// Head dim 512 needs GQA > 1, so it has no (8,1): DECL_FATTN_MMA_TURBO_GQA.
#define DECL_FATTN_MMA_TURBO_GQA(DKQ, DV, tK, tV)        \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 1, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 8, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 2, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 4, tK, tV); \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 4, 2, tK, tV); \

#define DECL_FATTN_MMA_TURBO_ALL(DKQ, DV, tK, tV)        \
    DECL_FATTN_MMA_TURBO_GQA(DKQ, DV, tK, tV)            \
    extern DECL_FATTN_MMA_TURBO_CASE(DKQ, DV, 8, 1, tK, tV); \

DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
DECL_FATTN_MMA_TURBO_ALL(128, 128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
DECL_FATTN_MMA_TURBO_ALL(256, 256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);

// Pairs with a turbo5_0 / turbo6_0 side, at head dims 128, 256 and 512 (Gemma 4 global layers): turbo6/turbo5 K
// over a turbo V, and turbo2/3/4 K over a turbo6/turbo5 V. Without GGML_CUDA_FA_ALL_QUANTS only the pairs that
// ggml_cuda_fattn_turbo56_pair_supported (fattn.cu) accepts are compiled; keep in sync with
// ggml_cuda_fattn_mma_turbo56_pair_compiled below and with the fattn-mma-turbo-instance-dkq*-k5/k6/v56 files.
// The head dim 512 instances are CUDA only (HIP never dispatches them).
#define DECL_FATTN_MMA_TURBO_56_BASE(DECL, D) \
    DECL(D, D, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO6_0) \
    DECL(D, D, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO5_0) \
    DECL(D, D, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO4_0) \
    DECL(D, D, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO3_0) \
    DECL(D, D, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO5_0) \
    DECL(D, D, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO4_0) \
    DECL(D, D, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO3_0)

#define DECL_FATTN_MMA_TURBO_56_EXTRA(DECL, D) \
    DECL(D, D, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO2_0) \
    DECL(D, D, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO6_0) \
    DECL(D, D, GGML_TYPE_TURBO5_0, GGML_TYPE_TURBO2_0) \
    DECL(D, D, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO6_0) \
    DECL(D, D, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO5_0) \
    DECL(D, D, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO6_0) \
    DECL(D, D, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO5_0) \
    DECL(D, D, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO6_0) \
    DECL(D, D, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO5_0)

// 5-8 queries of a turbo6 K at head dim 256: one 8x8 tile instead of the f16 conversion of the whole cache
static constexpr bool ggml_cuda_fattn_mma_turbo_8x8_compiled(const int D, const ggml_type k, const ggml_type v) {
    return D == 256 && k == GGML_TYPE_TURBO6_0 &&
        (v == GGML_TYPE_TURBO6_0 || v == GGML_TYPE_TURBO5_0 || v == GGML_TYPE_TURBO4_0 || v == GGML_TYPE_TURBO3_0);
}
extern DECL_FATTN_MMA_TURBO_CASE(256, 256, 8, 8, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO6_0);
extern DECL_FATTN_MMA_TURBO_CASE(256, 256, 8, 8, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO5_0);
extern DECL_FATTN_MMA_TURBO_CASE(256, 256, 8, 8, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO4_0);
extern DECL_FATTN_MMA_TURBO_CASE(256, 256, 8, 8, GGML_TYPE_TURBO6_0, GGML_TYPE_TURBO3_0);

DECL_FATTN_MMA_TURBO_56_BASE(DECL_FATTN_MMA_TURBO_ALL, 128)
DECL_FATTN_MMA_TURBO_56_BASE(DECL_FATTN_MMA_TURBO_ALL, 256)
#if !defined(GGML_USE_HIP)
DECL_FATTN_MMA_TURBO_56_BASE(DECL_FATTN_MMA_TURBO_GQA, 512)
#endif // !defined(GGML_USE_HIP)
#ifdef GGML_CUDA_FA_ALL_QUANTS
DECL_FATTN_MMA_TURBO_56_EXTRA(DECL_FATTN_MMA_TURBO_ALL, 128)
DECL_FATTN_MMA_TURBO_56_EXTRA(DECL_FATTN_MMA_TURBO_ALL, 256)
#if !defined(GGML_USE_HIP)
DECL_FATTN_MMA_TURBO_56_EXTRA(DECL_FATTN_MMA_TURBO_GQA, 512)
#endif // !defined(GGML_USE_HIP)
#endif // GGML_CUDA_FA_ALL_QUANTS

// true if the fused MMA path has instances for this K/V pair with a turbo5_0 / turbo6_0 side (see the lists above)
static constexpr bool ggml_cuda_fattn_mma_turbo56_pair_compiled(const ggml_type k, const ggml_type v) {
    const bool k56 = k == GGML_TYPE_TURBO5_0 || k == GGML_TYPE_TURBO6_0;
#ifdef GGML_CUDA_FA_ALL_QUANTS
    const bool v56 = v == GGML_TYPE_TURBO5_0 || v == GGML_TYPE_TURBO6_0;
    const bool k_turbo = k56 || k == GGML_TYPE_TURBO2_0 || k == GGML_TYPE_TURBO3_0 || k == GGML_TYPE_TURBO4_0;
    const bool v_turbo = v56 || v == GGML_TYPE_TURBO2_0 || v == GGML_TYPE_TURBO3_0 || v == GGML_TYPE_TURBO4_0;
    return (k56 && v_turbo) || (v56 && k_turbo);
#else
    return k56 && (v == k || v == GGML_TYPE_TURBO3_0 || v == GGML_TYPE_TURBO4_0 ||
                   (k == GGML_TYPE_TURBO6_0 && v == GGML_TYPE_TURBO5_0));
#endif // GGML_CUDA_FA_ALL_QUANTS
}
