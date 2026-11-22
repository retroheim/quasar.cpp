// Mat-vec (MUL_MAT / MUL_MAT_ID with up to 8 columns) for the ik_llama.cpp quant types against q8_1 activations
//
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//
// Ported from ik_llama.cpp ggml/src/ggml-cuda/iqk_mmvq_templates.cuh and template-instances/mmvq-instance-iq*.cu.
// The per-type vec_dot functions are taken verbatim; they read row-scaled types' scale from the row start, so
// the kernel hands them a pointer to the start of the row and the block index within it.

#include "iqk.cuh"
#include "iqk-common.cuh"
#include "../quantize.cuh"
#include "../mmvq.cuh"
#include "../unary.cuh"

typedef void (*iqk_vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float *);

// ---- iq2_k
__device__ __forceinline__ void vec_dot_iq2_k_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    // iqs is 0, 4, 8, 12, 16, 20, 24, 28
    // we have 16 packed quants (when cast to int)

    int i4 = iqs/4;  // 0...7. We will process q8 blocks 4*(i4/4), 4*(i4/4)+1, 4*(i4/4)+2, 4*(i4/4)+3
    const int32_t  * q8_1 = (const int *)bq8_1[4*(i4/4)+0].qs + 2*(i4%4);
    const int32_t  * q8_2 = (const int *)bq8_1[4*(i4/4)+1].qs + 2*(i4%4);
    const int32_t  * q8_3 = (const int *)bq8_1[4*(i4/4)+2].qs + 2*(i4%4);
    const int32_t  * q8_4 = (const int *)bq8_1[4*(i4/4)+3].qs + 2*(i4%4);

    const block_iq2_k * bq2 = (const block_iq2_k *) vbq + kbx;
    const uint32_t * q2 = (const uint32_t *)bq2->qs + 8*(i4/4) + 2*(i4%4);
    const uint16_t extra = bq2->extra >> (8*(i4/4) + (i4%4)/2);

    const uint32_t * scales = (const uint32_t *)bq2->scales;
    uint32_t s32 = __vsub4((scales[i4/4] >> 4*(((i4%4)/2)%2)) & 0x0f0f0f0f, 0x08080808);
    const int8_t * s8 = (const int8_t *)&s32;

    // Block of 16: (32*(4*(i4/4)+k)+8*(i4%4))/16 = 8*(i4/4) + 2*k + (i4%4)/2
    // -> scales_l[4*(i4/4) + k] >> 4*(((i4%4)/2)%2)

#ifdef __CUDA_ARCH__
    uint32_t extra32 = uint32_t(extra & 0xff) * 0x01010101;
    uint32_t extra32_1 = (extra32 << 2) & 0x44444444;
    uint32_t extra32_2 = (extra32 << 0) & 0x44444444;

    uint32_t val1, val2;

    val1 = ((q2[0] >> 0) & 0x33333333) | extra32_1; val2 = ((q2[1] >> 0) & 0x33333333) | extra32_1;
    int2 v1 = get_int_from_table_8(val1, iq2nl_values);
    int2 v2 = get_int_from_table_8(val2, iq2nl_values);
    int sumi1 = ggml_cuda_dp4a(v2.x, q8_1[1], ggml_cuda_dp4a(v1.x, q8_1[0], 0)) * s8[0];
    int sumi3 = ggml_cuda_dp4a(v2.y, q8_3[1], ggml_cuda_dp4a(v1.y, q8_3[0], 0)) * s8[2];

    val1 = ((q2[0] >> 2) & 0x33333333) | extra32_2; val2 = ((q2[1] >> 2) & 0x33333333) | extra32_2;
    v1 = get_int_from_table_8(val1, iq2nl_values);
    v2 = get_int_from_table_8(val2, iq2nl_values);
    int sumi2 = ggml_cuda_dp4a(v2.x, q8_2[1], ggml_cuda_dp4a(v1.x, q8_2[0], 0)) * s8[1];
    int sumi4 = ggml_cuda_dp4a(v2.y, q8_4[1], ggml_cuda_dp4a(v1.y, q8_4[0], 0)) * s8[3];

#else

    const int * all_values = (const int *)iq2k_table;
    const int * values;

    uint32_t val1 = q2[0], val2 = q2[1];

    uint32_t aux32[2];
    int v1, v2;

    aux32[0] = ((val1 >> 0) & 0x03030303); aux32[1] = ((val2 >> 0) & 0x03030303); values = all_values + ((extra & 0x01) << 8);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi1 = ggml_cuda_dp4a(v2, q8_1[1], ggml_cuda_dp4a(v1, q8_1[0], 0)) * s8[0];

    aux32[0] = ((val1 >> 2) & 0x03030303); aux32[1] = ((val2 >> 2) & 0x03030303); values = all_values + ((extra & 0x04) << 6);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi2 = ggml_cuda_dp4a(v2, q8_2[1], ggml_cuda_dp4a(v1, q8_2[0], 0)) * s8[1];

    aux32[0] = ((val1 >> 4) & 0x03030303); aux32[1] = ((val2 >> 4) & 0x03030303); values = all_values + ((extra & 0x10) << 4);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi3 = ggml_cuda_dp4a(v2, q8_3[1], ggml_cuda_dp4a(v1, q8_3[0], 0)) * s8[2];

    aux32[0] = ((val1 >> 6) & 0x03030303); aux32[1] = ((val2 >> 6) & 0x03030303); values = all_values + ((extra & 0x40) << 2);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi4 = ggml_cuda_dp4a(v2, q8_4[1], ggml_cuda_dp4a(v1, q8_4[0], 0)) * s8[3];
#endif

    *result += __half2float(bq2->d) * (__low2float(bq8_1[4*(i4/4)+0].ds) * sumi1
                                    +  __low2float(bq8_1[4*(i4/4)+1].ds) * sumi2
                                    +  __low2float(bq8_1[4*(i4/4)+2].ds) * sumi3
                                    +  __low2float(bq8_1[4*(i4/4)+3].ds) * sumi4);
}

// ---- iq3_k
__device__ __forceinline__ void vec_dot_iq3_k_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iiqs, float * result) {
    const block_iq3_k * bq3 = (const block_iq3_k *) vbq + kbx;

    int iqs = iiqs/4;
    const int ib128 = iqs/4;  // 0 or 1. 0 works on quants 0...127, 1 on quants 128...255
                              // Each thread processes 8 quants in each of the 4 32-blocks
    const int il8   = iqs%4;  // 0...3. 0 works on quants 0...7, 1 on quants 8...15, 2 on 16...23, 3 on 24...31
    const int shift = 4*(il8/2);

    const uint16_t * ql = (const uint16_t *)bq3->qs + 16*ib128 + 4*il8;
    const uint16_t * qh = (const uint16_t *)bq3->qh + 4*il8;

    uint32_t aux32;
    const uint8_t * aux8 = (const uint8_t *)&aux32;

    const int hshift = 4*(1-ib128);
    const uint16_t sh = bq3->scales_h >> (8*ib128 + il8/2);

    const uint8_t extra = bq3->extra >> (8*ib128 + il8/2);
    uint32_t extra32 = uint32_t(extra) * 0x01010101;
    uint32_t extra32_1 = (extra32 << 3) & 0x88888888;
    uint32_t extra32_2 = (extra32 << 1) & 0x88888888;

    const int * q8;
    int sumi[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2; ++i) {
        uint32_t vl = ql[2*i+0] | (ql[2*i+1] << 16);
        uint32_t vh = ((qh[2*i+0] | (qh[2*i+1] << 16)) << hshift);

        uint32_t val1 = ((vl >> 0) & 0x33333333) | extra32_1 | ((vh >> 2) & 0x04040404) | ((vh >> 0) & 0x40404040);
        uint32_t val2 = ((vl >> 2) & 0x33333333) | extra32_2 | ((vh >> 3) & 0x04040404) | ((vh >> 1) & 0x40404040);
        int2 v1 = get_int_from_table_16(val1, iq3nl_values);
        int2 v2 = get_int_from_table_16(val2, iq3nl_values);

        q8 = (const int *)bq8_1[4*ib128+0].qs + 2*il8;
        sumi[0] = ggml_cuda_dp4a(v1.x, q8[i], sumi[0]);

        q8 += sizeof(block_q8_1)/4;
        sumi[1] = ggml_cuda_dp4a(v2.x, q8[i], sumi[1]);

        q8 += sizeof(block_q8_1)/4;
        sumi[2] = ggml_cuda_dp4a(v1.y, q8[i], sumi[2]);

        q8 += sizeof(block_q8_1)/4;
        sumi[3] = ggml_cuda_dp4a(v2.y, q8[i], sumi[3]);
    }
    const float d = __half2float(bq3->d);
    const uint16_t * sl16 = (const uint16_t *)bq3->scales_l + 2*ib128;
    aux32 = ((((sl16[0] | (sl16[1] << 16)) >> shift) & 0x0f0f0f0f) << 1) | 0x01010101;
    *result += d * (__low2float(bq8_1[4*ib128+0].ds) * aux8[0] * (sh & 0x01 ? -1 : 1) * sumi[0] +
                    __low2float(bq8_1[4*ib128+1].ds) * aux8[1] * (sh & 0x04 ? -1 : 1) * sumi[1] +
                    __low2float(bq8_1[4*ib128+2].ds) * aux8[2] * (sh & 0x10 ? -1 : 1) * sumi[2] +
                    __low2float(bq8_1[4*ib128+3].ds) * aux8[3] * (sh & 0x40 ? -1 : 1) * sumi[3]);

}

// ---- iq4_k
__device__ __forceinline__ void vec_dot_iq4_k_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq4_k * bq4 = (const block_iq4_k *) vbq + kbx;

    // iqs is 0...28
    const int ib32 = iqs/4;
    // Why iqs/4 ?
    const int32_t  * q8 = (const int *)bq8_1[ib32].qs;
    const uint16_t * q4 = (const uint16_t *)bq4->qs + 8*ib32;
    const uint16_t extra = bq4->extra >> 2*ib32;
    // iq4k_values high half is the low half + 4, and no entry reaches 0xFC, so the half select is a packed byte add.
    const int add1 = 0x04040404 & -( extra       & 1);
    const int add2 = 0x04040404 & -((extra >> 1) & 1);
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 4; ++j) {
        const int aux32 = q4[2*j+0] | (q4[2*j+1] << 16);
        const int2 v = get_int_from_table_16(aux32, kvalues_iq4nl);
        sumi1 = ggml_cuda_dp4a(v.x + add1, q8[j+0], sumi1);
        sumi2 = ggml_cuda_dp4a(v.y + add2, q8[j+4], sumi2);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1[ib32].ds);
    const uint8_t sh = bq4->scales_h[ib32/2] >> 4*(ib32%2);
    const int ls1 = ((bq4->scales_l[ib32] & 0xf) | ((sh << 4) & 0x30)) - 32;
    const int ls2 = ((bq4->scales_l[ib32] >>  4) | ((sh << 2) & 0x30)) - 32;
    *result += d * (sumi1 * ls1 + sumi2 * ls2);
}

// ---- iq5_k
__device__ __forceinline__ void vec_dot_iq5_k_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq5_k * bq5 = (const block_iq5_k *) vbq + kbx;
    const uint8_t * all_values = (const uint8_t *)iq5nl_values;

    int i4 = iqs/4;  // 0...7.  Blocks of 16 index is 4*(i4/2) + (i4%2) + (0 and 2)

    const int32_t  * q8_1 = (const int *)bq8_1[2*(i4/2)+0].qs + 4*(i4%2);
    const int32_t  * q8_2 = (const int *)bq8_1[2*(i4/2)+1].qs + 4*(i4%2);
    const uint32_t * q4 = (const uint32_t *)bq5->qs + 8*(i4/2) + 4*(i4%2);
    const uint32_t * qh = (const uint32_t *)bq5->qh + 4*(i4%2);
    const uint16_t extra = bq5->extra >> (4*(i4/2) + (i4%2));
    const uint8_t * values1 = all_values + 32*(extra & 1);
    const uint8_t * values2 = all_values +  8*(extra & 4);
    uint32_t aux32[2];
    const uint8_t * a8 = (const uint8_t *)aux32;
    int v1, v2;
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t h = qh[j] >> 2*(i4/2);
        aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x10101010);
        aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 3) & 0x10101010);
        v1 = int_from_table(a8+0, values1);
        v2 = int_from_table(a8+4, values2);
        sumi1 = ggml_cuda_dp4a(v1, q8_1[j], sumi1);
        sumi2 = ggml_cuda_dp4a(v2, q8_2[j], sumi2);
    }
    const float d5 = __half2float(bq5->d);
    const uint8_t sh = bq5->scales_h[i4/2] >> 2*(i4%2);
    const int ls1 = (((bq5->scales_l[2*(i4/2)+0] >> 4*(i4%2)) & 0xf) | ((sh << 4) & 0x30)) - 32;
    const int ls2 = (((bq5->scales_l[2*(i4/2)+1] >> 4*(i4%2)) & 0xf) | ((sh << 0) & 0x30)) - 32;
    *result += d5 * (__low2float(bq8_1[2*(i4/2)+0].ds) * sumi1 * ls1 + __low2float(bq8_1[2*(i4/2)+1].ds) * sumi2 * ls2);
}

// ---- iq6_k
__device__ __forceinline__ void vec_dot_iq6_k_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_iq6_k * bq6 = (const block_iq6_k *) vbq + kbx;
    const uint8_t * all_values = (const uint8_t *)iq6nl_values;

    int i4 = iqs/4;  // 0...7.  Blocks of 16 index is 4*(i4/2) + (i4%2) + (0 and 2)
                     //         Blocks of 32 index is 2*(i4/2) + 0 or 1

    const int32_t  * q8_1 = (const int *)bq8_1[2*(i4/2)+0].qs + 4*(i4%2);
    const int32_t  * q8_2 = (const int *)bq8_1[2*(i4/2)+1].qs + 4*(i4%2);
    const uint32_t * q4 = (const uint32_t *)bq6->qs + 8*(i4/2) + 4*(i4%2);
    const uint32_t * qh = (const uint32_t *)bq6->qh + 8*(i4/4) + 4*(i4%2);
    const uint16_t extra = bq6->extra >> (4*(i4/2) + (i4%2));
    const uint8_t * values1 = all_values + 64*(extra & 1);
    const uint8_t * values2 = all_values + 16*(extra & 4);
    uint32_t aux32[2];
    const uint8_t * a8 = (const uint8_t *)aux32;
    int v1, v2;
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t h = qh[j] >> 4*((i4/2)%2);
        aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x30303030);
        aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 2) & 0x30303030);
        v1 = int_from_table(a8+0, values1);
        v2 = int_from_table(a8+4, values2);
        sumi1 = ggml_cuda_dp4a(v1, q8_1[j], sumi1);
        sumi2 = ggml_cuda_dp4a(v2, q8_2[j], sumi2);
    }
    const float d6 = __half2float(bq6->d);
    *result += d6 * (__low2float(bq8_1[2*(i4/2)+0].ds) * sumi1 * bq6->scales[4*(i4/2)+(i4%2)] + __low2float(bq8_1[2*(i4/2)+1].ds) * sumi2 * bq6->scales[4*(i4/2)+(i4%2)+2]);
}

// ---- iq4_ks
__device__ __forceinline__ void vec_dot_iq4_ks_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    float scale = *(const float *)vbq;
    const block_iq4_ks * bq4 = (const block_iq4_ks *)((const char *)vbq + sizeof(float)) + kbx;

    // iqs is 0...28
    const int ib32 = iqs/4; // Why iqs/4 ?
    const int32_t  * q8 = (const int *)bq8_1[ib32].qs;
    const uint32_t * q4 = (const uint32_t *)bq4->qs + 4*ib32;
    const float dl = scale * ((bq4->scales[ib32] & 254) - 127);
    auto values = iq4k_values + ((bq4->scales[ib32] & 1) << 4);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        auto v = get_int_from_table_16(q4[j], values);
        sumi = ggml_cuda_dp4a(v.x, q8[j+0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[j+4], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// ---- iq2_ks
__device__ __forceinline__ void vec_dot_iq2_ks_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    float scale = *(const half *)vbq;
    const block_iq2_ks * bq2 = (const block_iq2_ks *)((const char *)vbq + sizeof(half)) + kbx;

    int i4 = iqs/4;  // 0...7. We will process q8 blocks 4*(i4/4), 4*(i4/4)+1, 4*(i4/4)+2, 4*(i4/4)+3
    const int32_t  * q8_1 = (const int *)bq8_1[4*(i4/4)+0].qs + 2*(i4%4);
    const int32_t  * q8_2 = (const int *)bq8_1[4*(i4/4)+1].qs + 2*(i4%4);
    const int32_t  * q8_3 = (const int *)bq8_1[4*(i4/4)+2].qs + 2*(i4%4);
    const int32_t  * q8_4 = (const int *)bq8_1[4*(i4/4)+3].qs + 2*(i4%4);

    const uint16_t * q2 = (const uint16_t *)bq2->qs + 16*(i4/4) + 4*(i4%4);
    const uint16_t extra = bq2->extra >> 4*(i4/4);

    uint32_t val1 = q2[0] | (q2[1] << 16), val2 = q2[2] | (q2[3] << 16);

    int32_t scales32;
    const uint16_t * scales16 = (const uint16_t *)bq2->scales;
    scales32 = __vsub4((scales16[i4/4] | (scales16[i4/4] << 12)) & 0x0f0f0f0f, 0x10101010);
    int8_t * s8 = (int8_t *)&scales32;
    s8[0] += ((extra >> 4) & 0x10);
    s8[1] += ((extra >> 6) & 0x10);
    s8[2] += ((extra >> 5) & 0x10);
    s8[3] += ((extra >> 7) & 0x10);

#ifdef __CUDA_ARCH__

    uint32_t extra32 = uint32_t(extra & 0xf) * 0x01010101;

    uint32_t this_extra = ((extra32 << 2) & 0x04040404) | ((extra32 << 4) & 0x40404040);
    uint32_t idx1 = ((val1 >> 0) & 0x33333333) | this_extra;
    uint32_t idx2 = ((val2 >> 0) & 0x33333333) | this_extra;
    int2 v1 = get_int_from_table_8(idx1, iq2nl_values);
    int2 v2 = get_int_from_table_8(idx2, iq2nl_values);

    int sumi1 = ggml_cuda_dp4a(v2.x, q8_1[1], ggml_cuda_dp4a(v1.x, q8_1[0], 0)) * s8[0];
    int sumi3 = ggml_cuda_dp4a(v2.y, q8_3[1], ggml_cuda_dp4a(v1.y, q8_3[0], 0)) * s8[1];

    this_extra = ((extra32 << 1) & 0x04040404) | ((extra32 << 3) & 0x40404040);
    idx1 = ((val1 >> 2) & 0x33333333) | this_extra;
    idx2 = ((val2 >> 2) & 0x33333333) | this_extra;
    v1 = get_int_from_table_8(idx1, iq2nl_values);
    v2 = get_int_from_table_8(idx2, iq2nl_values);

    int sumi2 = ggml_cuda_dp4a(v2.x, q8_2[1], ggml_cuda_dp4a(v1.x, q8_2[0], 0)) * s8[2];
    int sumi4 = ggml_cuda_dp4a(v2.y, q8_4[1], ggml_cuda_dp4a(v1.y, q8_4[0], 0)) * s8[3];

#else
    uint32_t aux32[2];
    int v1, v2;
    const int * all_values = (const int *)iq2k_table;
    const int * values;

    aux32[0] = ((val1 >> 0) & 0x03030303); aux32[1] = ((val2 >> 0) & 0x03030303); values = all_values + ((extra & 0x01) << 8);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi1 = ggml_cuda_dp4a(v2, q8_1[1], ggml_cuda_dp4a(v1, q8_1[0], 0)) * s8[0];

    aux32[0] = ((val1 >> 2) & 0x03030303); aux32[1] = ((val2 >> 2) & 0x03030303); values = all_values + ((extra & 0x02) << 7);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi2 = ggml_cuda_dp4a(v2, q8_2[1], ggml_cuda_dp4a(v1, q8_2[0], 0)) * s8[2];

    aux32[0] = ((val1 >> 4) & 0x03030303); aux32[1] = ((val2 >> 4) & 0x03030303); values = all_values + ((extra & 0x04) << 6);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi3 = ggml_cuda_dp4a(v2, q8_3[1], ggml_cuda_dp4a(v1, q8_3[0], 0)) * s8[1];

    aux32[0] = ((val1 >> 6) & 0x03030303); aux32[1] = ((val2 >> 6) & 0x03030303); values = all_values + ((extra & 0x08) << 5);
    v1 = int_from_table_4(aux32[0], values);
    v2 = int_from_table_4(aux32[1], values);
    int sumi4 = ggml_cuda_dp4a(v2, q8_4[1], ggml_cuda_dp4a(v1, q8_4[0], 0)) * s8[3];
#endif

    *result += scale * (__low2float(bq8_1[4*(i4/4)+0].ds) * sumi1
                     +  __low2float(bq8_1[4*(i4/4)+1].ds) * sumi2
                     +  __low2float(bq8_1[4*(i4/4)+2].ds) * sumi3
                     +  __low2float(bq8_1[4*(i4/4)+3].ds) * sumi4);
}

// ---- iq4_kss
__device__ __forceinline__ void vec_dot_iq4_kss_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    float scale = *(const float *)vbq;
    const block_iq4_kss * bq4 = (const block_iq4_kss *)((const char *)vbq + sizeof(float)) + kbx;

    // iqs is 0...28
    const int ib32 = iqs/4; // Why iqs/4 ?
    const int32_t  * q8 = (const int *)bq8_1[ib32].qs;
    const uint32_t * q4 = (const uint32_t *)bq4->qs + 4*ib32;
    uint32_t s32 = (q4[0] & 0x00010001) | ((q4[1] & 0x00010001) << 2) | ((q4[2] & 0x00010001) << 4) | ((q4[3] & 0x00010001) << 6);
    uint8_t ls = (s32 | (s32 >> 15)) & 0xff;
    const float dl = scale * ((ls & 254) - 127);
    auto values = iq4k_values + ((ls & 1) << 4);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t aux32 = q4[j] & 0xfffefffe;
        aux32 ^= (aux32 >> 1);
        auto v = get_int_from_table_16(aux32, values);
        sumi = ggml_cuda_dp4a(v.x, q8[j+0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[j+4], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// ---- iq5_ks
__device__ __forceinline__ void vec_dot_iq5_ks_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    float scale = *(const float *)vbq;
    const block_iq5_ks * bq5 = (const block_iq5_ks *)((const char *)vbq + sizeof(float)) + kbx;
    const uint8_t * all_values = (const uint8_t *)iq5nl_values;

    int i4 = iqs/4;  // 0...7.  Blocks of 16 index is 4*(i4/2) + (i4%2) + (0 and 2)

    const int32_t  * q8_1 = (const int *)bq8_1[2*(i4/2)+0].qs + 4*(i4%2);
    const int32_t  * q8_2 = (const int *)bq8_1[2*(i4/2)+1].qs + 4*(i4%2);
    const uint32_t * q4 = (const uint32_t *)bq5->qs + 8*(i4/2) + 4*(i4%2);
    const uint32_t * qh = (const uint32_t *)bq5->qh + 4*(i4%2);
    const uint8_t * values1 = all_values + ((bq5->scales[2*(i4/2)+0] & 1) << 5);
    const uint8_t * values2 = all_values + ((bq5->scales[2*(i4/2)+1] & 1) << 5);
    uint32_t aux32[2];
    const uint8_t * a8 = (const uint8_t *)aux32;
    int v1, v2;
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 4; ++j) {
        uint32_t h = qh[j] >> 2*(i4/2);
        aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x10101010);
        aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 3) & 0x10101010);
        v1 = int_from_table(a8+0, values1);
        v2 = int_from_table(a8+4, values2);
        sumi1 = ggml_cuda_dp4a(v1, q8_1[j], sumi1);
        sumi2 = ggml_cuda_dp4a(v2, q8_2[j], sumi2);
    }
    const int ls1 = (bq5->scales[2*(i4/2)+0] & 254) - 127;
    const int ls2 = (bq5->scales[2*(i4/2)+1] & 254) - 127;
    *result += scale * (__low2float(bq8_1[2*(i4/2)+0].ds) * sumi1 * ls1 + __low2float(bq8_1[2*(i4/2)+1].ds) * sumi2 * ls2);
}

// ---- iq3_ks
__device__ __forceinline__ void vec_dot_iq3_ks_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iiqs, float * result) {

    float d = __half2float(*(const half *)vbq);
    const block_iq3_ks * bq3 = (const block_iq3_ks *)((const char *)vbq + sizeof(half)) + kbx;

    int iqs = iiqs/4;
    const int ib128 = iqs/4;  // 0 or 1. 0 works on quants 0...127, 1 on quants 128...255
                              // Each thread processes 8 quants in each of the 4 32-blocks
    const int il8   = iqs%4;  // 0...3. 0 works on quants 0...7, 1 on quants 8...15, 2 on 16...23, 3 on 24...31

    const uint16_t * ql = (const uint16_t *)bq3->qs + 16*ib128 + 4*il8;
    const uint16_t * qh = (const uint16_t *)bq3->qh + 4*il8;

    uint16_t extra = bq3->extra >> 4*ib128;
    uint32_t extra_v = uint32_t(extra >> 8) * 0x01010101;

    uint32_t extra32_1 = ((extra_v << 3) & 0x08080808) | ((extra_v << 5) & 0x80808080);
    uint32_t extra32_2 = ((extra_v << 2) & 0x08080808) | ((extra_v << 4) & 0x80808080);

    const int * q8;
    int sumi[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2; ++i) {
        uint32_t vl = ql[2*i+0] | (ql[2*i+1] << 16);
        uint32_t vh = ((qh[2*i+0] | (qh[2*i+1] << 16)) >> 4*ib128);

        uint32_t val1 = ((vl >> 0) & 0x33333333) | extra32_1 | ((vh << 2) & 0x04040404) | ((vh << 4) & 0x40404040);
        uint32_t val2 = ((vl >> 2) & 0x33333333) | extra32_2 | ((vh << 1) & 0x04040404) | ((vh << 3) & 0x40404040);
        int2 v1 = get_int_from_table_16(val1, iq3nl_values);
        int2 v2 = get_int_from_table_16(val2, iq3nl_values);

        q8 = (const int *)bq8_1[4*ib128+0].qs + 2*il8;
        sumi[0] = ggml_cuda_dp4a(v1.x, q8[i], sumi[0]);

        q8 += sizeof(block_q8_1)/4;
        sumi[1] = ggml_cuda_dp4a(v2.x, q8[i], sumi[1]);

        q8 += sizeof(block_q8_1)/4;
        sumi[2] = ggml_cuda_dp4a(v1.y, q8[i], sumi[2]);

        q8 += sizeof(block_q8_1)/4;
        sumi[3] = ggml_cuda_dp4a(v2.y, q8[i], sumi[3]);
    }
    const uint16_t * sl16 = (const uint16_t *)bq3->scales;
    int32_t aux32 = __vsub4(((sl16[0] | (sl16[1] << 16)) >> 4*ib128) & 0x0f0f0f0f, 0x10101010);
    const int8_t * a8 = (const int8_t *)&aux32;
    *result += d * (__low2float(bq8_1[4*ib128+0].ds) * (a8[0] + ((extra << 4) & 0x10)) * sumi[0] +
                    __low2float(bq8_1[4*ib128+1].ds) * (a8[1] + ((extra << 3) & 0x10)) * sumi[1] +
                    __low2float(bq8_1[4*ib128+2].ds) * (a8[2] + ((extra << 2) & 0x10)) * sumi[2] +
                    __low2float(bq8_1[4*ib128+3].ds) * (a8[3] + ((extra << 1) & 0x10)) * sumi[3]);

}

// ---- iq2_kl
__device__ __forceinline__ void vec_dot_iq2_kl_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iiqs, float * result) {

    float d = __half2float(*(const half *)vbq);
    const block_iq2_kl * bq2 = (const block_iq2_kl *)((const char *)vbq + sizeof(half)) + kbx;

    int iqs = iiqs/4;
    const int ib64 = iqs/2;  // 0...3. 0 works on quants 0...63, 1 on quants 64...127, etc.
                             // Each thread processes 16 quants in each of the 2 32-blocks
    const int il16 = iqs%2;  // 0...3. 0 works on quants 0...7, 1 on quants 8...15, 2 on 16...23, 3 on 24...31

    const uint16_t * ql = (const uint16_t *)bq2->qs + 8*ib64 + 4*il16;
    const uint16_t * qh = (const uint16_t *)bq2->qh + 4*il16;

    int32_t aux32;
    const uint8_t * aux8 = (const uint8_t *)&aux32;

    const int * q8l = (const int *)bq8_1[2*ib64+0].qs + 4*il16;
    const int * q8h = (const int *)bq8_1[2*ib64+1].qs + 4*il16;

    int sumi1 = 0, sumi2 = 0;
    int v1, v2;
    for (int i = 0; i < 2; ++i) {
        uint32_t vl =  ql[2*i+0] | (ql[2*i+1] << 16);
        uint32_t vh = (qh[2*i+0] | (qh[2*i+1] << 16)) >> 2*ib64;

        aux32 = (vl & 0x0f0f0f0f) | ((vh << 4) & 0x10101010);
        v1 = iq2kl_values[aux8[0]] | (iq2kl_values[aux8[1]] << 16);
        v2 = iq2kl_values[aux8[2]] | (iq2kl_values[aux8[3]] << 16);
        sumi1 = ggml_cuda_dp4a(v1, q8l[2*i+0], ggml_cuda_dp4a(v2, q8l[2*i+1], sumi1));

        aux32 = ((vl >> 4) & 0x0f0f0f0f) | ((vh << 3) & 0x10101010);
        v1 = iq2kl_values[aux8[0]] | (iq2kl_values[aux8[1]] << 16);
        v2 = iq2kl_values[aux8[2]] | (iq2kl_values[aux8[3]] << 16);
        sumi2 = ggml_cuda_dp4a(v1, q8h[2*i+0], ggml_cuda_dp4a(v2, q8h[2*i+1], sumi2));
    }

    auto sh = bq2->scales_h >> 4*ib64;
    int ls1 = int(((bq2->scales_l[(2*ib64+0)%4] >> 4*(ib64/2)) & 0xf) | ((sh << 4) & 0x30)) - 32;
    int ls2 = int(((bq2->scales_l[(2*ib64+1)%4] >> 4*(ib64/2)) & 0xf) | ((sh << 2) & 0x30)) - 32;

    *result += d * (__low2float(bq8_1[2*ib64+0].ds) * ls1 * sumi1 + __low2float(bq8_1[2*ib64+1].ds) * ls2 * sumi2);

}

// ---- trellis types IQ1_KT..IQ4_KT (ik_llama.cpp template-instances/mmvq-instance-iq*_kt.cu); iqs/4 is the 32-block

__device__ __forceinline__ void vec_dot_iq1_kt_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const float scale = *(const float *)vbq;
    const block_iq1_kt * bq1 = (const block_iq1_kt *)((const char *)vbq + sizeof(float)) + kbx;
    const uint8_t * sh = bq1->sh;
    const uint8_t * ql = bq1->ql;
    const uint8_t * qh = bq1->qh;

    const int ib32 = iqs/4;
    const int32_t * q8 = (const int *)bq8_1[ib32].qs;
    const float dl = scale * iq4k_values[sh[ib32] & 0xf];
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t val = ql[4*ib32+j] + 4096 + ((qh[4*(ib32%4)+j] << (8 - 4*(ib32/4))) & 0xf00) + ((sh[ib32] << (8 - j)) & 0x1000);
        sumi = ggml_cuda_dp4a(kt_values4(val), q8[2*j+0], sumi);
        sumi = ggml_cuda_dp4a(kt_values4(val), q8[2*j+1], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

__device__ __forceinline__ void vec_dot_iq2_kt_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const float scale = *(const float *)vbq;
    const block_iq2_kt * bq2 = (const block_iq2_kt *)((const char *)vbq + sizeof(float)) + kbx;

    const int ib32 = iqs/4;
    const int32_t * q8 = (const int *)bq8_1[ib32].qs;
    const int ls = iq4k_values[(bq2->scales[ib32%4] >> 4*(ib32/4)) & 0xf];
    const float dl = scale * ls * 1.05f;
    const uint16_t * ql = (const uint16_t *)bq2->ql;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t val = ql[4*ib32+j] + 4096;
        sumi = ggml_cuda_dp4a(kt_values4(val), q8[2*j+0], sumi);
        sumi = ggml_cuda_dp4a(kt_values4(val), q8[2*j+1], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

__device__ __forceinline__ void vec_dot_iq3_kt_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const float scale = *(const float *)vbq;
    const block_iq3_kt * bq3 = (const block_iq3_kt *)((const char *)vbq + sizeof(float)) + kbx;

    const int ib32 = iqs/4;
    const int32_t * q8 = (const int *)bq8_1[ib32].qs;
    const int ls = (bq3->scales[ib32%4] >> 4*(ib32/4)) & 0xf;
    const float dl = scale * ls * 1.01f;
    const uint16_t * ql = (const uint16_t *)bq3->ql;
    const uint32_t * qh = (const uint32_t *)bq3->qh;
    const uint32_t mask = 0x01010101 << ib32;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t val = ql[4*ib32+j] + 4096;
        sumi = ggml_cuda_dp4a(kt_values4_signed(val, __vcmpne4(qh[2*j+0] & mask, 0)), q8[2*j+0], sumi);
        sumi = ggml_cuda_dp4a(kt_values4_signed(val, __vcmpne4(qh[2*j+1] & mask, 0)), q8[2*j+1], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

__device__ __forceinline__ void vec_dot_iq4_kt_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const float scale = *(const float *)vbq;
    const block_iq4_kt * bq4 = (const block_iq4_kt *)((const char *)vbq + sizeof(float)) + kbx;

    const int ib32 = iqs/4;
    const int32_t * q8 = (const int *)bq8_1[ib32].qs;
    const uint32_t shb = bq4->qs[ib32];
    const float dl = scale * (int((shb & 0xff) >> 1) - 64);
    const uint32_t idx0 = ((shb & 1) << 15) + 4096;
    const uint8_t * ql = (const uint8_t *)(bq4->qs + 8) + 8*ib32;
    const uint8_t * qh = (const uint8_t *)(bq4->qs + 8) + 64 + 8*(ib32%4);
    const int shift1 = 8 - 4*(ib32/4);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t val = ql[j] + ((qh[j] << shift1) & 0xf00) + (((shb >> (8 + 3*j)) & 7) << 12) + idx0;
        sumi = ggml_cuda_dp4a(kt_values4(val), q8[j], sumi);
    }
    *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// Q6_0 uses the standard vec_dot form
static __device__ __forceinline__ void vec_dot_q6_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs, float * result) {

    const block_q6_0 * bq6_0 = (const block_q6_0 *) vbq + kbx;

    int vl[VDR_Q6_0_Q8_1_MMVQ];
    int vh[VDR_Q6_0_Q8_1_MMVQ];
    int u[2*VDR_Q6_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q6_0_Q8_1_MMVQ; ++i) {
        vl[i]    = get_int_b2(bq6_0->qs, iqs + i);
        vh[i]    = get_int_b2(bq6_0->qh,       i) >> 4*(iqs/2);
        u[2*i+0] = get_int_b4(bq8_1->qs, iqs + i);
        u[2*i+1] = get_int_b4(bq8_1->qs, iqs + i + QI6_0);
    }

    *result += vec_dot_q6_0_q8_1_impl<VDR_Q6_0_Q8_1_MMVQ>(vl, vh, u, bq6_0->d, bq8_1->ds);
}

// one CUDA block computes rows_per_cuda_block rows of dst for ncols_y columns of y
// fused: vx is the up weight and vx_gate the gate weight (same layout); dst = glu(gate·y, up·y), as in ik_llama.cpp's
// fused up/gate mat-vec (ggml_cuda_op_fused_mul_mat_vec_q_id)
template <ggml_type type, int vdr, iqk_vec_dot_q_cuda_t vec_dot_q_cuda, int ncols_y, bool fused>
static __device__ __forceinline__ void iqk_mul_mat_vec_q_kernel(
    const void * __restrict__ vx, const void * __restrict__ vx_gate, const void * __restrict__ vy, float * __restrict__ dst,
    const int ncols_x, const int nrows_y, const int nrows_dst, const int64_t row_size,
    const ggml_glu_op glu_op, const float glu_limit) {

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;

    constexpr int nwarps              = ncols_y <= 4 ? 4 : 2;
    constexpr int rows_per_cuda_block = ncols_y == 1 ? 1 : 2;
    constexpr int nmats               = fused ? 2 : 1; // up, gate

    const     int tid  = WARP_SIZE*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    const     int blocks_per_col_y = nrows_y / QK8_1;
    constexpr int blocks_per_iter  = vdr * nwarps*WARP_SIZE / qi;

    // partial sum for each thread
    float tmp[nmats][ncols_y][rows_per_cuda_block] = {{{0.0f}}};

    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                vec_dot_q_cuda((const void *)((const char *)vx + (row0 + i)*row_size),
                        &y[j*blocks_per_col_y + kby], kbx, kqs, &tmp[0][j][i]);
                if constexpr (fused) {
                    vec_dot_q_cuda((const void *)((const char *)vx_gate + (row0 + i)*row_size),
                            &y[j*blocks_per_col_y + kby], kbx, kqs, &tmp[nmats - 1][j][i]);
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][nmats][ncols_y][rows_per_cuda_block][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int m = 0; m < nmats; ++m) {
#pragma unroll
            for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][m][j][i][threadIdx.x] = tmp[m][j][i];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_y; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int m = 0; m < nmats; ++m) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[m][j][i] += tmp_shared[l][m][j][i][threadIdx.x];
                }
                tmp[m][j][i] = warp_reduce_sum(tmp[m][j][i]);
            }
        }

        if (threadIdx.x < rows_per_cuda_block && row0 + (int) threadIdx.x < nrows_dst) {
            float result = tmp[0][j][threadIdx.x];
            if constexpr (fused) {
                result = ggml_cuda_op_glu_single(glu_op, tmp[nmats - 1][j][threadIdx.x], result, glu_limit);
            } else {
                GGML_UNUSED_VARS(glu_op, glu_limit);
            }
            dst[j*nrows_dst + row0 + threadIdx.x] = result;
        }
    }
}

// MUL_MAT: blockIdx.y = channel (src1 dim 2); src0 is broadcast over channel_ratio channels
template <ggml_type type, int vdr, iqk_vec_dot_q_cuda_t vec_dot_q_cuda, int ncols_y, bool fused>
__launch_bounds__((ncols_y <= 4 ? 4 : 2)*WARP_SIZE, 1)
static __global__ void iqk_mul_mat_vec_q(
    const char * __restrict__ vx, const char * __restrict__ vx_gate, const char * __restrict__ vy, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nrows_y, const int nrows_dst, const int64_t row_size,
    const int64_t nb02, const int channel_ratio, const int64_t y_channel_bytes, const int64_t dst_channel_stride,
    const ggml_glu_op glu_op, const float glu_limit) {
    const int ch = blockIdx.y;
    GGML_UNUSED(nrows_x);
    const int64_t x_offset = (ch/channel_ratio)*nb02;
    iqk_mul_mat_vec_q_kernel<type, vdr, vec_dot_q_cuda, ncols_y, fused>(
        vx + x_offset, fused ? vx_gate + x_offset : nullptr, vy + ch*y_channel_bytes, dst + ch*dst_channel_stride,
        ncols_x, nrows_y, nrows_dst, row_size, glu_op, glu_limit);
}

// MUL_MAT_ID, one token per column: blockIdx.y = token*n_ids + slot
template <ggml_type type, int vdr, iqk_vec_dot_q_cuda_t vec_dot_q_cuda, bool fused>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void iqk_mul_mat_vec_q_id(
    const char * __restrict__ vx, const char * __restrict__ vx_gate, const char * __restrict__ vy, float * __restrict__ dst,
    const int32_t * __restrict__ ids, const int64_t * __restrict__ expert_table, const int64_t * __restrict__ gate_table,
    const int ncols_x, const int nrows_y, const int nrows_dst, const int64_t row_size,
    const int64_t nb02, const int n_ids, const int64_t ids_stride, const int ne11,
    const int64_t y_row_bytes, const int64_t dst_s1, const int64_t dst_s2,
    const ggml_glu_op glu_op, const float glu_limit) {
    const int k = blockIdx.y % n_ids;
    const int t = blockIdx.y / n_ids;
    const int i02 = ids[k + t*ids_stride];
    if (i02 < 0) {
        // no expert (as on the CPU): its rows are zero; one row per block (ncols_y == 1)
        if (threadIdx.x == 0 && threadIdx.y == 0 && (int) blockIdx.x < nrows_dst) {
            dst[k*dst_s1 + t*dst_s2 + blockIdx.x] = 0.0f;
        }
        return;
    }
    // per-expert pointer table: expert i02 lives at table[i02] (VRAM slot or mapped host memory); NULL = computed
    // elsewhere, its dst rows stay zero (the caller clears dst)
    const char * x = expert_table ? (const char *) expert_table[i02] : vx + i02*nb02;
    if (x == nullptr) {
        return;
    }
    const char * x_gate = nullptr;
    if constexpr (fused) {
        x_gate = gate_table ? (const char *) gate_table[i02] : vx_gate + i02*nb02;
        if (x_gate == nullptr) {
            return;
        }
    } else {
        GGML_UNUSED_VARS(vx_gate, gate_table);
    }
    iqk_mul_mat_vec_q_kernel<type, vdr, vec_dot_q_cuda, 1, fused>(
        x, x_gate, vy + ((k % ne11) + t*ne11)*y_row_bytes, dst + k*dst_s1 + t*dst_s2,
        ncols_x, nrows_y, nrows_dst, row_size, glu_op, glu_limit);
}

template <ggml_type type, int vdr, iqk_vec_dot_q_cuda_t vec_dot_q_cuda, bool fused>
static void iqk_mul_mat_vec_q_cuda_impl(const ggml_cuda_iqk_mmvq_args & a, cudaStream_t stream) {
    const int64_t row_size = ggml_row_size(type, a.ncols_x);

    if (a.ids) {
        const dim3 block_nums(a.nrows_x, a.n_ids*a.n_tokens, 1);
        const dim3 block_dims(WARP_SIZE, 4, 1);
        iqk_mul_mat_vec_q_id<type, vdr, vec_dot_q_cuda, fused><<<block_nums, block_dims, 0, stream>>>(
            (const char *) a.vx, (const char *) a.vx_gate, (const char *) a.vy, a.dst, a.ids, a.expert_table, a.gate_table,
            a.ncols_x, a.nrows_y, a.nrows_dst, row_size,
            a.nb02, a.n_ids, a.ids_stride, a.ne11, a.y_row_bytes, a.dst_s1, a.dst_s2, a.glu_op, a.glu_limit);
        return;
    }

    const int nwarps              = a.ncols_y <= 4 ? 4 : 2;
    const int rows_per_cuda_block = a.ncols_y == 1 ? 1 : 2;
    const dim3 block_nums((a.nrows_x + rows_per_cuda_block - 1)/rows_per_cuda_block, a.n_channels, 1);
    const dim3 block_dims(WARP_SIZE, nwarps, 1);

#define IQK_MMVQ_CASE(N) \
        case N: iqk_mul_mat_vec_q<type, vdr, vec_dot_q_cuda, N, fused><<<block_nums, block_dims, 0, stream>>>( \
                    (const char *) a.vx, (const char *) a.vx_gate, (const char *) a.vy, a.dst, a.ncols_x, a.nrows_x, a.nrows_y, \
                    a.nrows_dst, row_size, a.nb02, a.channel_ratio, a.y_channel_bytes, a.dst_channel_stride, \
                    a.glu_op, a.glu_limit); break;
    switch (a.ncols_y) {
        IQK_MMVQ_CASE(1)
        IQK_MMVQ_CASE(2)
        IQK_MMVQ_CASE(3)
        IQK_MMVQ_CASE(4)
        IQK_MMVQ_CASE(5)
        IQK_MMVQ_CASE(6)
        IQK_MMVQ_CASE(7)
        IQK_MMVQ_CASE(8)
        default: GGML_ABORT("%s: unsupported ncols_y %d", __func__, a.ncols_y);
    }
#undef IQK_MMVQ_CASE
}

template <ggml_type type, int vdr, iqk_vec_dot_q_cuda_t vec_dot_q_cuda>
static void iqk_mul_mat_vec_q_cuda(const ggml_cuda_iqk_mmvq_args & a, cudaStream_t stream) {
    if (a.vx_gate) {
        iqk_mul_mat_vec_q_cuda_impl<type, vdr, vec_dot_q_cuda, true>(a, stream);
    } else {
        iqk_mul_mat_vec_q_cuda_impl<type, vdr, vec_dot_q_cuda, false>(a, stream);
    }
}

void ggml_cuda_iqk_mul_mat_vec_q_type(ggml_type type, const ggml_cuda_iqk_mmvq_args & args, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q6_0:    iqk_mul_mat_vec_q_cuda<GGML_TYPE_Q6_0,    VDR_Q6_0_Q8_1_MMVQ, vec_dot_q6_0_q8_1>(args, stream); break;
        case GGML_TYPE_IQ2_K:  iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_K,  VDR_IQ2_K_Q8_1_MMVQ, vec_dot_iq2_k_q8_1>(args, stream); break;
        case GGML_TYPE_IQ3_K:  iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ3_K,  VDR_IQ3_K_Q8_1_MMVQ, vec_dot_iq3_k_q8_1>(args, stream); break;
        case GGML_TYPE_IQ4_K:  iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ4_K,  VDR_IQ4_K_Q8_1_MMVQ, vec_dot_iq4_k_q8_1>(args, stream); break;
        case GGML_TYPE_IQ5_K:  iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ5_K,  VDR_IQ5_K_Q8_1_MMVQ, vec_dot_iq5_k_q8_1>(args, stream); break;
        case GGML_TYPE_IQ6_K:  iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ6_K,  VDR_IQ6_K_Q8_1_MMVQ, vec_dot_iq6_k_q8_1>(args, stream); break;
        case GGML_TYPE_IQ4_KS: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ4_KS, VDR_IQ4_KS_Q8_1_MMVQ, vec_dot_iq4_ks_q8_1>(args, stream); break;
        case GGML_TYPE_IQ2_KS: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_KS, VDR_IQ2_KS_Q8_1_MMVQ, vec_dot_iq2_ks_q8_1>(args, stream); break;
        case GGML_TYPE_IQ4_KSS: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ4_KSS, VDR_IQ4_KSS_Q8_1_MMVQ, vec_dot_iq4_kss_q8_1>(args, stream); break;
        case GGML_TYPE_IQ5_KS: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ5_KS, VDR_IQ5_K_Q8_1_MMVQ, vec_dot_iq5_ks_q8_1>(args, stream); break;
        case GGML_TYPE_IQ3_KS: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ3_KS, VDR_IQ3_K_Q8_1_MMVQ, vec_dot_iq3_ks_q8_1>(args, stream); break;
        case GGML_TYPE_IQ2_KL: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_KL, VDR_IQ3_K_Q8_1_MMVQ, vec_dot_iq2_kl_q8_1>(args, stream); break;
        case GGML_TYPE_IQ1_KT: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ1_KT, VDR_IQ4_KS_Q8_1_MMVQ, vec_dot_iq1_kt_q8_1>(args, stream); break;
        case GGML_TYPE_IQ2_KT: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ2_KT, VDR_IQ4_KS_Q8_1_MMVQ, vec_dot_iq2_kt_q8_1>(args, stream); break;
        case GGML_TYPE_IQ3_KT: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ3_KT, VDR_IQ4_KS_Q8_1_MMVQ, vec_dot_iq3_kt_q8_1>(args, stream); break;
        case GGML_TYPE_IQ4_KT: iqk_mul_mat_vec_q_cuda<GGML_TYPE_IQ4_KT, VDR_IQ4_KS_Q8_1_MMVQ, vec_dot_iq4_kt_q8_1>(args, stream); break;
        default: GGML_ABORT("%s: unsupported type %s", __func__, ggml_type_name(type));
    }
}

void ggml_cuda_iqk_mul_mat_vec_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                 const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(ggml_cuda_is_iqk_type(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));
    GGML_ASSERT(nb01 == ggml_row_size(src0->type, ne00)); // rows back to back (the kernel uses the row size)
    GGML_ASSERT(!ids || ids->type == GGML_TYPE_I32);

    cudaStream_t stream = ctx.stream();

    // src1 -> plain block_q8_1, each row padded to MATRIX_ROW_PADDING
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t y_row_bytes = ne10_padded/QK8_1*sizeof(block_q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12*ne11*y_row_bytes);
    quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1.get(), GGML_CUDA_Q8_1_AOS, ne10,
                           nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float),
                           ne10_padded, ne11, ne12, ne13, stream);

    ggml_cuda_iqk_mmvq_args a = {};
    a.ncols_x = (int) ne00;
    a.nrows_x = (int) ne01;
    a.nrows_y = (int) ne10_padded;
    a.nb02    = nb02;

    // fused gate/up/GLU: src0 is the up weight, dst the GLU output (same shape as the up projection)
    if (fusion) {
        const ggml_tensor * gate = fusion->gate;
        GGML_ASSERT(gate && gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale && !fusion->shared_up);
        GGML_ASSERT((fusion->x_table != nullptr) == (fusion->gate_table != nullptr));
        a.vx_gate   = gate->data;
        a.glu_op    = fusion->glu_op;
        a.glu_limit = fusion->glu_limit;
    }

    if (ids) {
        // dst [ne0, n_ids, n_tokens], src1 [ne10, ne11 (1 or n_ids), n_tokens]
        GGML_ASSERT(ne13 == 1 && ne3 == 1);
        GGML_ASSERT(ids->nb[0] == sizeof(int32_t));
        a.vx          = src0->data;
        a.vy          = src1_q8_1.get();
        a.dst         = (float *) dst->data;
        a.ids         = (const int32_t *) ids->data;
        // a fused call receives the GLU output as dst, so the tables come in the fusion args
        if (const ggml_tensor * expert_table = fusion ? fusion->x_table : ggml_mul_mat_id_get_expert_table(dst)) {
            GGML_ASSERT(expert_table->type == GGML_TYPE_I64 && ggml_nelements(expert_table) == ne02);
            a.expert_table = (const int64_t *) expert_table->data;
            if (fusion) {
                a.gate_table = (const int64_t *) fusion->gate_table->data;
            }
            // skipped (negative id / NULL entry) rows must read as zero
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        }
        a.nrows_dst   = (int) ne0;
        a.n_ids       = (int) ids->ne[0];
        a.n_tokens    = (int) ids->ne[1];
        a.ids_stride  = ids->nb[1]/sizeof(int32_t);
        a.ne11        = (int) ne11;
        a.y_row_bytes = y_row_bytes;
        a.dst_s1      = nb1/sizeof(float);
        a.dst_s2      = nb2/sizeof(float);
        ggml_cuda_iqk_mul_mat_vec_q_type(src0->type, a, stream);
        return;
    }

    GGML_ASSERT(ne11 <= MMVQ_MAX_BATCH_SIZE);
    GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);
    a.ncols_y            = (int) ne11;
    a.nrows_dst          = (int) (nb1/sizeof(float));
    a.n_channels         = (int) ne12;
    a.channel_ratio      = (int) (ne12/ne02);
    a.y_channel_bytes    = ne11*y_row_bytes;
    a.dst_channel_stride = nb2/sizeof(float);
    const void * vx_gate = a.vx_gate;
    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        a.vx  = (const char *) src0->data + (i13/(ne13/ne03))*nb03;
        if (vx_gate) {
            a.vx_gate = (const char *) vx_gate + (i13/(ne13/ne03))*nb03;
        }
        a.vy  = src1_q8_1.get() + i13*ne12*ne11*y_row_bytes;
        a.dst = (float *) ((char *) dst->data + i13*nb3);
        ggml_cuda_iqk_mul_mat_vec_q_type(src0->type, a, stream);
    }
}
