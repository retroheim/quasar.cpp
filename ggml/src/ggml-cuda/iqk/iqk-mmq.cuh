// MMQ tile loaders for the ik_llama.cpp quant types (Q6_0, IQ2_K..IQ6_K, IQ*_KS, IQ4_KSS, IQ2_KL, IQ1_KT..IQ4_KT).
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
// Ported from ik_llama.cpp ggml/src/ggml-cuda/mmq.cuh and template-instances/mmq-instance-iq{4_kss,2_kl}.cu.
// Adapted to the current MMQ template: loaders take <type, J, fallback>, the MMA row stride comes from the
// config's SRAM layout. As in ik_llama.cpp, x is pre-offset to the first row of the tile, `stride` is the
// row stride in BYTES and kbx0 is the block offset within the row (rows of the row-scaled types carry a
// float/half scale in front of the blocks). See ggml_cuda_mmq_x_in_bytes().

#pragma once

#include "iqk-common.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q6_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q6_0, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kbx  = threadIdx.x / QI6_0;
    const int kqsx = threadIdx.x % QI6_0;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q6_0 * bxi = (const block_q6_0 *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0 + kbx;

        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, kqsx%2) >> 4*(kqsx/2);

        int qs0 = ((ql >> 0) & 0x0F0F0F0F) | ((qh << 4) & 0x30303030);
        int qs1 = ((ql >> 4) & 0x0F0F0F0F) | ((qh << 2) & 0x30303030);
        qs0 = __vsubss4(qs0, 0x20202020); // subtract 32
        qs1 = __vsubss4(qs1, 0x20202020); // subtract 32

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI6_0) + kqsx + 0]     = qs0;
        x_qs[i*sram_stride + kbx*(2*QI6_0) + kqsx + QI6_0] = qs1;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kbx*(2*QI6_0) + kqsx + 0]     = qs0;
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kbx*(2*QI6_0) + kqsx + QI6_0] = qs1;
#endif
    }

    const int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI6_0;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * QI6_0) {
        int i = i0 + threadIdx.y * QI6_0 + threadIdx.x / blocks_per_tile_x_row;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_q6_0 * bxi = (const block_q6_0 *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0 + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride       + kbxd] = bxi->d;
#else
        x_df[i*(MMQ_TILE_NE_K/QI6_0) + i/QI6_0 + kbxd] = bxi->d;
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    #pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq2_k * bxi = (const block_iq2_k *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0;

        const float d = bxi->d;
        uint16_t extra = bxi->extra >> (kqsx/4);

#ifdef __CUDA_ARCH__

        uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };
        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {
            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 2) & 0x44444444);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 0) & 0x44444444);
            int2 v1 = get_int_from_table_8(val1, iq2nl_values);
            int2 v2 = get_int_from_table_8(val2, iq2nl_values);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  0] = v1.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  8] = v2.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 16] = v1.y;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 24] = v2.y;
#endif
        }

#else

        auto all_values = (const int *)iq2k_table;

        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 32*l +  0] = int_from_table_4((ql >> 0) & 0x03030303, all_values + ((extra & 0x01) << 8));
            x_qs[i*sram_stride + kqsx + 32*l +  8] = int_from_table_4((ql >> 2) & 0x03030303, all_values + ((extra & 0x04) << 6));
            x_qs[i*sram_stride + kqsx + 32*l + 16] = int_from_table_4((ql >> 4) & 0x03030303, all_values + ((extra & 0x10) << 4));
            x_qs[i*sram_stride + kqsx + 32*l + 24] = int_from_table_4((ql >> 6) & 0x03030303, all_values + ((extra & 0x40) << 2));
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  0] = int_from_table_4((ql >> 0) & 0x03030303, all_values + ((extra & 0x01) << 8));
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  8] = int_from_table_4((ql >> 2) & 0x03030303, all_values + ((extra & 0x04) << 6));
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 16] = int_from_table_4((ql >> 4) & 0x03030303, all_values + ((extra & 0x10) << 4));
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 24] = int_from_table_4((ql >> 6) & 0x03030303, all_values + ((extra & 0x40) << 2));
#endif

            extra >>= 8;
        }
#endif // __CUDA_ARCH__

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride               + 2*kqsx+0] = d * (((bxi->scales[kqsx] >> 0) & 0xf) - 8);
        x_df[i*sram_stride               + 2*kqsx+1] = d * (((bxi->scales[kqsx] >> 4) & 0xf) - 8);
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d * (((bxi->scales[kqsx] >> 0) & 0xf) - 8);
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d * (((bxi->scales[kqsx] >> 4) & 0xf) - 8);
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq3_k * bxi = (const block_iq3_k *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0;

        const float d = bxi->d;

        uint16_t extra = bxi->extra >> (kqsx/4);
        uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };
        int qh = get_int_b2(bxi->qh, kqsx);

    #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            //extra << 3, extra << 1, extra >> 1, extra >> 3
            const int ql = get_int_b2(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 3) & 0x88888888)
                          | ((qh << 2) & 0x04040404) | ((qh << 4) & 0x40404040);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 1) & 0x88888888)
                          | ((qh << 1) & 0x04040404) | ((qh << 3) & 0x40404040);
            int2 v1 = get_int_from_table_16(val1, iq3nl_values);
            int2 v2 = get_int_from_table_16(val2, iq3nl_values);

            qh >>= 4;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  0] = v1.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  8] = v2.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 16] = v1.y;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 24] = v2.y;
#endif
        }

        uint16_t sh = bxi->scales_h >> 2*kqsx;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride               + 2*kqsx+0] = d * ((2*(bxi->scales_l[kqsx] & 0xf) + 1) * (sh & 1 ? -1 : 1));
        x_df[i*sram_stride               + 2*kqsx+1] = d * ((2*(bxi->scales_l[kqsx] >>  4) + 1) * (sh & 2 ? -1 : 1));
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d * ((2*(bxi->scales_l[kqsx] & 0xf) + 1) * (sh & 1 ? -1 : 1));
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d * ((2*(bxi->scales_l[kqsx] >>  4) + 1) * (sh & 2 ? -1 : 1));
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq4_k * bxi = (const block_iq4_k *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0;
        const uint16_t extra = bxi->extra >> 2*kqsx;

        // iq4k_values high half is the low half + 4, so the half select is a packed byte add.
        const int add_l = 0x04040404 & -( extra       & 1);
        const int add_h = 0x04040404 & -((extra >> 1) & 1);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int q4 = get_int_b4(bxi->qs, (qstep/2)*kqsx + l);

            const int2 v = get_int_from_table_16(q4, iq4k_values);
            const int val0 = v.x + add_l;
            const int val1 = v.y + add_h;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + l + 0] = val0;
            x_qs[i*sram_stride + 8*kqsx + l + 4] = val1;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + l + 0] = val0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + l + 4] = val1;
#endif
        }

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2 = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;

        const float d = bxi->d;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride               + 2*kqsx+0] = d * ls1;
        x_df[i*sram_stride               + 2*kqsx+1] = d * ls2;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d * ls1;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d * ls2;
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq5_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq5nl_values;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq5_k * bxi = (const block_iq5_k *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0;

        int qh = get_int_b4(bxi->qh, kqsx);
        uint16_t extra = bxi->extra >> (kqsx/4);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) * 0x20202020); // this is very slightly faster
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) * 0x08080808); // then the version below
            //aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) ? 0x20202020 : 0);
            //aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) ? 0x20202020 : 0);
            qh    >>= 2;
            extra >>= 4;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 8] = *(const int *)&val1;
#endif
        }

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2 = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;

        const float d = bxi->d;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride               + 2*kqsx+0] = d * ls1;
        x_df[i*sram_stride               + 2*kqsx+1] = d * ls2;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d * ls1;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d * ls2;
#endif
    }
}

// Requant loaders for IQ2_K..IQ5_K (ik_llama.cpp PR 2574), see ggml_cuda_mmq_load_tiles_q3_K_q8.
// For IQ2_K/IQ3_K/IQ5_K a thread writes values of 32-value block m but holds the scales of block kqsx,
// so the scale pair of block m is fetched with a shuffle from lane m of the 8-lane row group.
#ifdef TURING_MMA_AVAILABLE

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_k_q8(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    const int rsel = kqsx < 4 ? 0x1010 : 0x3232;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_k * bxi = (const block_iq2_k *)(x + i*stride) + kbx0;

        // |values| <= 31: the 16-value block with the larger |ls| is exact as +-4*value
        const int ls1  = ((bxi->scales[kqsx] >> 0) & 0xf) - 8;
        const int ls2  = ((bxi->scales[kqsx] >> 4) & 0xf) - 8;
        const int lmax = max(max(abs(ls1), abs(ls2)), 1);
        const float rl = 4.0f/lmax;
        const half2 r12 = __floats2half2_rn(ls1*rl, ls2*rl);

        const float d = bxi->d;
        x_df[i*sram_stride + kqsx] = 0.25f * d * lmax;

        const uint16_t extra = bxi->extra >> (kqsx/4);
        const uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };

#pragma unroll
        for (int l = 0; l < qstep/4; ++l) {
            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            const uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 2) & 0x44444444);
            const uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 0) & 0x44444444);
            const int2 v1 = get_int_from_table_8(val1, iq2nl_values);
            const int2 v2 = get_int_from_table_8(val2, iq2nl_values);

            half2 r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t rj = __shfl_sync(0xffffffff, *(const uint32_t *) &r12, 4*l + j, qstep);
                *(uint32_t *) &r[j] = __byte_perm(rj, rj, rsel);
            }

            x_qs[i*sram_stride + kqsx + 32*l +  0] = ggml_cuda_mmq_requant_int8(v1.x, r[0]);
            x_qs[i*sram_stride + kqsx + 32*l +  8] = ggml_cuda_mmq_requant_int8(v2.x, r[1]);
            x_qs[i*sram_stride + kqsx + 32*l + 16] = ggml_cuda_mmq_requant_int8(v1.y, r[2]);
            x_qs[i*sram_stride + kqsx + 32*l + 24] = ggml_cuda_mmq_requant_int8(v2.y, r[3]);
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_k_q8(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    const int rsel = kqsx < 4 ? 0x1010 : 0x3232;
    const uint32_t bias = 0xe480e480; // -1152

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_k * bxi = (const block_iq3_k *)(x + i*stride) + kbx0;

        // |values| <= 63: the 16-value block with the larger |ls| is exact as +-2*value
        const uint16_t sh = bxi->scales_h >> 2*kqsx;
        const int ls1  = (2*(bxi->scales_l[kqsx] & 0xf) + 1) * (sh & 1 ? -1 : 1);
        const int ls2  = (2*(bxi->scales_l[kqsx] >>  4) + 1) * (sh & 2 ? -1 : 1);
        const int lmax = max(abs(ls1), abs(ls2));
        const float rl = 2.0f/lmax;
        const half2 r12 = __floats2half2_rn(ls1*rl, ls2*rl);

        const float d = bxi->d;
        x_df[i*sram_stride + kqsx] = 0.5f * d * lmax;

        const uint16_t extra = bxi->extra >> (kqsx/4);
        const uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };
        int qh = get_int_b2(bxi->qh, kqsx);

#pragma unroll
        for (int l = 0; l < qstep/4; ++l) {
            const int ql = get_int_b2(bxi->qs, kqsx + qstep*l);
            const uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 3) & 0x88888888)
                                | ((qh << 2) & 0x04040404) | ((qh << 4) & 0x40404040);
            const uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 1) & 0x88888888)
                                | ((qh << 1) & 0x04040404) | ((qh << 3) & 0x40404040);

            half2 r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t rj = __shfl_sync(0xffffffff, *(const uint32_t *) &r12, 4*l + j, qstep);
                *(uint32_t *) &r[j] = __byte_perm(rj, rj, rsel);
            }

            const int2 v1 = ggml_cuda_mmq_get_int_from_table_16_q8(val1, iq3nl_values, bias, r[0], bias, r[2]);
            const int2 v2 = ggml_cuda_mmq_get_int_from_table_16_q8(val2, iq3nl_values, bias, r[1], bias, r[3]);

            qh >>= 4;

            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_k_q8(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_k * bxi = (const block_iq4_k *)(x + i*stride) + kbx0;
        const uint16_t extra = bxi->extra >> 2*kqsx;

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1  = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2  = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;
        const int lmax = max(max(abs(ls1), abs(ls2)), 1);
        const float rl = 1.0f/lmax;
        const half2 r1 = __float2half2_rn(ls1*rl);
        const half2 r2 = __float2half2_rn(ls2*rl);

        // -(1152 - 4*extra) as half: the high half of iq4k_values is the low half + 4
        const uint32_t m1 = (0xe480u - 4*( extra       & 1)) * 0x10001u;
        const uint32_t m2 = (0xe480u - 4*((extra >> 1) & 1)) * 0x10001u;

#pragma unroll
        for (int l = 0; l < qstep/2; ++l) {
            const int q4 = get_int_b4(bxi->qs, (qstep/2)*kqsx + l);

            const int2 v = ggml_cuda_mmq_get_int_from_table_16_q8(q4, iq4k_values, m1, r1, m2, r2);

            x_qs[i*sram_stride + 8*kqsx + l + 0] = v.x;
            x_qs[i*sram_stride + 8*kqsx + l + 4] = v.y;
        }

        const float d = bxi->d;
        x_df[i*sram_stride + kqsx] = d * lmax;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq5_k_q8(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    const int8_t * values = iq5nl_values;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *) aux32;

    const int rsel = kqsx < 4 ? 0x1010 : 0x3232;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq5_k * bxi = (const block_iq5_k *)(x + i*stride) + kbx0;

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1  = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2  = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;
        const int lmax = max(max(abs(ls1), abs(ls2)), 1);
        const float rl = 1.0f/lmax;
        const half2 r12 = __floats2half2_rn(ls1*rl, ls2*rl);

        const float d = bxi->d;
        x_df[i*sram_stride + kqsx] = d * lmax;

        int qh = get_int_b4(bxi->qh, kqsx);
        uint16_t extra = bxi->extra >> (kqsx/4);

#pragma unroll
        for (int l = 0; l < qstep/2; ++l) {
            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) * 0x20202020);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) * 0x08080808);
            qh    >>= 2;
            extra >>= 4;

            const char4 val0 = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1 = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

            half2 r[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t rj = __shfl_sync(0xffffffff, *(const uint32_t *) &r12, 2*l + j, qstep);
                *(uint32_t *) &r[j] = __byte_perm(rj, rj, rsel);
            }

            x_qs[i*sram_stride + kqsx + 16*l + 0] = ggml_cuda_mmq_requant_int8(*(const int *) &val0, r[0]);
            x_qs[i*sram_stride + kqsx + 16*l + 8] = ggml_cuda_mmq_requant_int8(*(const int *) &val1, r[1]);
        }
    }
}

#endif // TURING_MMA_AVAILABLE

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq6_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq6nl_values;
    int qh[2];

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq6_k * bxi = (const block_iq6_k *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride)) + kbx0;

        const float d = bxi->d;
        uint16_t extra = bxi->extra >> (kqsx/4);

        qh[0] = get_int_b4(bxi->qh, kqsx+0);
        qh[1] = get_int_b4(bxi->qh, kqsx+8);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh[l/2] & 0x03030303) << 4) | ((extra & 1) * 0x40404040);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh[l/2] & 0x0c0c0c0c) << 2) | ((extra & 4) * 0x10101010);
            qh[l/2] >>= 4;
            extra   >>= 4;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 8] = *(const int *)&val1;
#endif
        }


#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        // quasar: IQ6_K uses the Q3_K (q8_0_16) MMA layout here instead of ik's Q6_K layout
        x_df[i*sram_stride                             + 2*kqsx+0] = d * bxi->scales[2*kqsx+0];
        x_df[i*sram_stride                             + 2*kqsx+1] = d * bxi->scales[2*kqsx+1];
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d * bxi->scales[2*kqsx+0];
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d * bxi->scales[2*kqsx+1];
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kqsx = threadIdx.x / 4;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 4*nwarps) {
        int i = i0 + 4*threadIdx.y + threadIdx.x%4;

        if (need_check) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const block_iq4_ks * bxi = (const block_iq4_ks *)(dptr + 1) + kbx0;
        const int ls = (bxi->scales[kqsx] & 254) - 127;

        auto values = iq4k_values + ((bxi->scales[kqsx] & 1) << 4);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q4 = get_int_b4(bxi->qs, 4*kqsx+j);
            const int2 v = get_int_from_table_16(q4, values);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + j + 0] = v.x;
            x_qs[i*sram_stride + 8*kqsx + j + 4] = v.y;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + j + 0] = v.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + j + 4] = v.y;
#endif
        }
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + kqsx] = dptr[0] * ls;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = dptr[0] * ls;
#endif
    }

}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kqsx = threadIdx.x%16;

#ifdef __CUDA_ARCH__
    #pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 2*nwarps) {
        int i = i0 + 2*threadIdx.y + threadIdx.x/16;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq2_ks * bxi = (const block_iq2_ks *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride) + sizeof(half)) + kbx0;

        uint16_t extra = bxi->extra >> 4*(kqsx/8);
        int q2 = get_int_b2(bxi->qs, kqsx);

        uint32_t extra32 = uint32_t(extra & 0xf) * 0x01010101;
        uint32_t val1 = ((q2 >> 0) & 0x33333333) | ((extra32 << 2) & 0x04040404) | ((extra32 << 4) & 0x40404040);
        uint32_t val2 = ((q2 >> 2) & 0x33333333) | ((extra32 << 1) & 0x04040404) | ((extra32 << 3) & 0x40404040);
        int2 v1 = get_int_from_table_8(val1, iq2nl_values);
        int2 v2 = get_int_from_table_8(val2, iq2nl_values);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  0] = v1.x;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  8] = v2.x;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 16] = v1.y;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 24] = v2.y;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) +  0] = v1.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) +  8] = v2.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) + 16] = v1.y;
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) + 24] = v2.y;
#endif
    }

#else // __CUDA_ARCH__

    const int * all_values = (const int *)iq2k_table;
    #pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 2*nwarps) {
        int i = i0 + 2*threadIdx.y + threadIdx.x/16;

        if (need_check) {
            i = min(i, i_max);
        }

        const block_iq2_ks * bxi = (const block_iq2_ks *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride) + sizeof(half)) + kbx0;

        uint16_t extra = bxi->extra >> 4*(kqsx/8);
        int q2 = get_int_b2(bxi->qs, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  0] = int_from_table_4((q2 >> 0) & 0x03030303, all_values + ((extra & 1) << 8));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  8] = int_from_table_4((q2 >> 2) & 0x03030303, all_values + ((extra & 2) << 7));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 16] = int_from_table_4((q2 >> 4) & 0x03030303, all_values + ((extra & 4) << 6));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 24] = int_from_table_4((q2 >> 6) & 0x03030303, all_values + ((extra & 8) << 5));
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) +  0] = int_from_table_4((q2 >> 0) & 0x03030303, all_values + ((extra & 1) << 8));
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) +  8] = int_from_table_4((q2 >> 2) & 0x03030303, all_values + ((extra & 2) << 7));
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) + 16] = int_from_table_4((q2 >> 4) & 0x03030303, all_values + ((extra & 4) << 6));
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx%8 + 32*(kqsx/8) + 24] = int_from_table_4((q2 >> 6) & 0x03030303, all_values + ((extra & 8) << 5));
#endif
    }
#endif // __CUDA_ARCH__

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 8) {
        int i = i0 + threadIdx.y * 8 + threadIdx.x / 4;

        if (need_check) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const float d = dptr[0];
        const block_iq2_ks * bxi = (const block_iq2_ks *)(dptr + 1) + kbx0;
        const int ls1 = ((bxi->scales[threadIdx.x % 4] >> 0) & 0xf) | ((bxi->extra >> (4 + 2*(threadIdx.x % 4))) & 0x10);
        const int ls2 = ((bxi->scales[threadIdx.x % 4] >> 4) & 0xf) | ((bxi->extra >> (5 + 2*(threadIdx.x % 4))) & 0x10);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + 2*(threadIdx.x % 4) + 0] = d * (ls1 - 16);
        x_df[i*sram_stride + 2*(threadIdx.x % 4) + 1] = d * (ls2 - 16);
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + 2*(threadIdx.x % 4) + 0] = d * (ls1 - 16);
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + 2*(threadIdx.x % 4) + 1] = d * (ls2 - 16);
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq5_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ5_KS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq5nl_values;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const float d = dptr[0];
        const block_iq5_ks * bxi = (const block_iq5_ks *)(dptr + 1) + kbx0;

        int qh = get_int_b4(bxi->qh, kqsx);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((bxi->scales[2*l+0] & 1) * 0x20202020);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((bxi->scales[2*l+1] & 1) * 0x20202020);
            qh    >>= 2;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 16*l + 8] = *(const int *)&val1;
#endif
        }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride               + kqsx] = d * ((bxi->scales[kqsx] & 254) - 127);
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = d * ((bxi->scales[kqsx] & 254) - 127);
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = MMQ_DP4A_TXS_Q8_0_16;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * MMQ_TILE_NE_K/qstep) {
        int i = i0 + threadIdx.y*(MMQ_TILE_NE_K/qstep) + threadIdx.x/qstep;

        if (need_check) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const float d = __half2float(dptr[0]);
        const block_iq3_ks * bxi = (const block_iq3_ks *)(dptr + 1) + kbx0;

        //uint16_t extra = bxi->extra >> 8;
        int qh = get_int_b2(bxi->qh, kqsx);

        uint32_t extra32 = uint32_t(bxi->extra >> 8) * 0x01010101;

        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            const int ql = get_int_b2(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((qh << 2) & 0x04040404) | ((extra32 << 3) & 0x08080808)
                                                     | ((qh << 4) & 0x40404040) | ((extra32 << 5) & 0x80808080);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((qh << 1) & 0x04040404) | ((extra32 << 2) & 0x08080808)
                                                     | ((qh << 3) & 0x40404040) | ((extra32 << 4) & 0x80808080);
            int2 v1 = get_int_from_table_16(val1, iq3nl_values);
            int2 v2 = get_int_from_table_16(val2, iq3nl_values);

            extra32 >>= 4;
            qh      >>= 4;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  0] = v1.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l +  8] = v2.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 16] = v1.y;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + kqsx + 32*l + 24] = v2.y;
#endif
        }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + kqsx] = d * (int(((bxi->scales[kqsx%4] >> 4*(kqsx/4)) & 0xf) | (((bxi->extra >> kqsx) & 1) << 4)) - 16);
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = d * (int(((bxi->scales[kqsx%4] >> 4*(kqsx/4)) & 0xf) | (((bxi->extra >> kqsx) & 1) << 4)) - 16);
#endif
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_kss(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kqsx = threadIdx.x / 4;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 4*nwarps) {
        int i = i0 + 4*threadIdx.y + threadIdx.x%4;

        if (need_check) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const block_iq4_kss * bxi = (const block_iq4_kss *)(dptr + 1) + kbx0;
        const uint32_t * q4 = bxi->qs + 4*kqsx;
        uint32_t s32 = (q4[0] & 0x00010001) | ((q4[1] & 0x00010001) << 2) | ((q4[2] & 0x00010001) << 4) | ((q4[3] & 0x00010001) << 6);
        uint8_t ls = (s32 | (s32 >> 15)) & 0xff;

        auto values = iq4k_values + ((ls & 1) << 4);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t val = q4[j] & 0xfffefffe;
            val = val ^ (val >> 1);
            auto v = get_int_from_table_16(val, values);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + j + 0] = v.x;
            x_qs[i*sram_stride + 8*kqsx + j + 4] = v.y;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + j + 0] = v.x;
            x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 8*kqsx + j + 4] = v.y;
#endif
        }
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + kqsx] = dptr[0] * ((ls & 254) - 127);
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = dptr[0] * ((ls & 254) - 127);
#endif
    }

}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_kl(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kqsx = threadIdx.x/4;

    uint32_t aux32[2];
    const uint8_t * a8 = (const uint8_t *)aux32;

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += 4*nwarps) {
        int i = i0 + 4*threadIdx.y + threadIdx.x%4;

        if (need_check) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(ggml_cuda_mmq_x_row_bytes<has_fusion>(x, x_gate, i, stride));
        const float d = *dptr;
        const block_iq2_kl * bxi = (const block_iq2_kl *)(dptr + 1) + kbx0;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto ql = get_int_b2(bxi->qs, 4*(kqsx/2) + 2*(kqsx%2) + j);
            auto qh = get_int_b2(bxi->qh, 2*(kqsx%2) + j) >> 2*(kqsx/2);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh << 4) & 0x10101010);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh << 3) & 0x10101010);
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                int val1 = iq2kl_values[a8[2*l+0]] | (iq2kl_values[a8[2*l+1]] << 16);
                int val2 = iq2kl_values[a8[2*l+4]] | (iq2kl_values[a8[2*l+5]] << 16);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
                x_qs[i*sram_stride + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 0] = val1;
                x_qs[i*sram_stride + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 8] = val2;
#else
                x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 0] = val1;
                x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 8] = val2;
#endif
            }
        }

        int ls = int(((bxi->scales_l[kqsx%4] >> 4*(kqsx/4)) & 0xf) | (((bxi->scales_h >> 2*kqsx) & 3) << 4)) - 32;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + kqsx] = d * ls;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + kqsx] = d * ls;
#endif
    }

}

// ---- trellis types IQ1_KT..IQ4_KT (ik_llama.cpp mmq.cuh load_tiles_iq{2,3,4}_kt, mmq-instance-iq1_kt.cu)
// Each thread decodes one group of 8 values (32 groups per super-block) into two ints of the Q8_0 tile; the
// scale of each 32-block is the f32 row scale times the block scale.

struct ggml_cuda_mmq_kt_iq1 {
    using block = block_iq1_kt;
    static __device__ __forceinline__ int2 group(const block * b, const int g) {
        uint32_t val = b->ql[g] + ((b->qh[g%16] << (8 - 4*(g/16))) & 0xf00) + ((b->sh[g/4] << (8 - (g%4))) & 0x1000) + 4096;
        int2 v;
        v.x = kt_values4(val);
        v.y = kt_values4(val);
        return v;
    }
    static __device__ __forceinline__ float scale(const float d, const block * b, const int ib32) {
        return d * iq4k_values[b->sh[ib32] & 0xf];
    }
};

struct ggml_cuda_mmq_kt_iq2 {
    using block = block_iq2_kt;
    static __device__ __forceinline__ int2 group(const block * b, const int g) {
        uint32_t val = ((const uint16_t *) b->ql)[g] + 4096;
        int2 v;
        v.x = kt_values4(val);
        v.y = kt_values4(val);
        return v;
    }
    static __device__ __forceinline__ float scale(const float d, const block * b, const int ib32) {
        return d * 1.05f * iq4k_values[(b->scales[ib32%4] >> 4*(ib32/4)) & 0xf];
    }
};

struct ggml_cuda_mmq_kt_iq3 {
    using block = block_iq3_kt;
    static __device__ __forceinline__ int2 group(const block * b, const int g) {
        const int ib32 = g/4;
        const int j    = g%4;
        const uint32_t * qh = (const uint32_t *) b->qh;
        const uint32_t mask = 0x01010101 << ib32;
        uint32_t val = ((const uint16_t *) b->ql)[g] + 4096;
        int2 v;
        v.x = kt_values4_signed(val, __vcmpne4(qh[2*j+0] & mask, 0));
        v.y = kt_values4_signed(val, __vcmpne4(qh[2*j+1] & mask, 0));
        return v;
    }
    static __device__ __forceinline__ float scale(const float d, const block * b, const int ib32) {
        return d * 1.01f * ((b->scales[ib32%4] >> 4*(ib32/4)) & 0xf);
    }
};

struct ggml_cuda_mmq_kt_iq4 {
    using block = block_iq4_kt;
    static __device__ __forceinline__ int2 group(const block * b, const int g) {
        const int ib32 = g/4;
        const int j    = g%4;
        const uint32_t * shb = b->qs;
        const uint8_t  * ql  = (const uint8_t *)(shb + 8);
        const uint8_t  * qh  = ql + 64;
        const uint32_t sh = shb[ib32] >> (8 + 6*j);
        const uint32_t offset = 4096 + ((shb[ib32] & 1) << 15);
        uint32_t val1 = offset + ql[8*ib32+2*j+0] + ((qh[8*(ib32%4)+2*j+0] << (8 - 4*(ib32/4))) & 0xf00) + ((sh &  7) << 12);
        uint32_t val2 = offset + ql[8*ib32+2*j+1] + ((qh[8*(ib32%4)+2*j+1] << (8 - 4*(ib32/4))) & 0xf00) + ((sh & 56) <<  9);
        int2 v;
        v.x = kt_values4(val1);
        v.y = kt_values4(val2);
        return v;
    }
    static __device__ __forceinline__ float scale(const float d, const block * b, const int ib32) {
        return d * (int((b->qs[ib32] & 0xff) >> 1) - 64);
    }
};

template <ggml_type type, int J, bool fallback, typename K> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_kt(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int  nwarps     = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / ggml_cuda_get_physical_warp_size();
    constexpr int  I          = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int  mmq_y      = I;
    constexpr bool need_check = fallback;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int  sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
#endif

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, mmq_y);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    const int kqsx = threadIdx.x; // group of 8 values: 32-block kqsx/4, group kqsx%4 in it

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (need_check) {
            i = min(i, i_max);
        }

        const typename K::block * bxi = (const typename K::block *)(x + i*stride + sizeof(float)) + kbx0;
        const int2 v = K::group(bxi, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride               + 2*kqsx + 0] = v.x;
        x_qs[i*sram_stride               + 2*kqsx + 1] = v.y;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 2*kqsx + 0] = v.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1)     + 2*kqsx + 1] = v.y;
#endif
    }

#pragma unroll
    for (int i0 = 0; i0 < mmq_y; i0 += nwarps * 4) {
        int i = i0 + threadIdx.y * 4 + threadIdx.x / (MMQ_TILE_NE_K/4);

        if (need_check) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const typename K::block * bxi = (const typename K::block *)(dptr + 1) + kbx0;
        const int ib32 = threadIdx.x % 8;
        const float dl = K::scale(dptr[0], bxi, ib32);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride + ib32] = dl;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4   + ib32] = dl;
#endif
    }
}

#define GGML_CUDA_MMQ_KT_LOADER(name, K) \
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_##name( \
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) { \
    ggml_cuda_mmq_load_tiles_kt<type, J, fallback, K>(x, x_gate, x_tile, kbx0, i_max, stride); \
}

GGML_CUDA_MMQ_KT_LOADER(iq1_kt, ggml_cuda_mmq_kt_iq1)
GGML_CUDA_MMQ_KT_LOADER(iq2_kt, ggml_cuda_mmq_kt_iq2)
GGML_CUDA_MMQ_KT_LOADER(iq3_kt, ggml_cuda_mmq_kt_iq3)
GGML_CUDA_MMQ_KT_LOADER(iq4_kt, ggml_cuda_mmq_kt_iq4)

#undef GGML_CUDA_MMQ_KT_LOADER

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
