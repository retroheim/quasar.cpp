#include "common.h"
#include "dequantize.h"
#include "turbo.h"

// TurboQuant (TheTom/llama-cpp-turboquant) standalone Metal kernels:
// turbo4 bulk dequant, TURBO_WHT op, TQ activation pre-rotation, ConvRot.

// ===== TurboQuant4 bulk dequant to fp16 (for prefill FA) =====
// Dequants turbo4 blocks → half buffer. Dispatch before f16 FA during prefill.
// Each thread processes one 128-element block.
kernel void kernel_turbo4_dequant_f16(
        device const block_turbo4_0 * src [[buffer(0)]],
        device       half           * dst [[buffer(1)]],
        constant     uint           & n_blocks [[buffer(2)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint tiitg [[thread_index_in_threadgroup]],
        uint ntg   [[threads_per_threadgroup]]) {
    const uint blk_idx = tgpig * ntg + tiitg;
    if (blk_idx >= n_blocks) return;

    device const block_turbo4_0 & blk = src[blk_idx];
    device half * out = dst + blk_idx * QK_TURBO4;
    const half norm_h = blk.norm;

    // 4-bit nibble unpack → centroid → scale by norm → write fp16
    for (int j = 0; j < QK_TURBO4; j += 2) {
        const uint8_t qb = blk.qs[j / 2];
        out[j    ] = turbo_centroids_4bit_h[(qb     ) & 0xF] * norm_h;
        out[j + 1] = turbo_centroids_4bit_h[(qb >> 4) & 0xF] * norm_h;
    }
}

// ===== TurboQuant Walsh-Hadamard Transform kernel =====
// O(d log d) rotation for 128-element groups. Replaces dense 128x128 matmul.
// Each thread processes one 128-element group using half4 vectorized butterfly.
// Uses the same WHT signs already defined (turbo_wht_signs1/2, turbo_wht_signs1_h4/2_h4).

kernel void kernel_turbo_wht(
        constant ggml_metal_kargs_turbo_wht & args,
        device const float * src [[buffer(1)]],
        device       float * dst [[buffer(2)]],
        uint tgpig [[threadgroup_position_in_grid]],
        uint tiitg [[thread_index_in_threadgroup]],
        uint ntg   [[threads_per_threadgroup]]) {
    // Each thread handles one 128-element group
    const int64_t group_idx = tgpig * ntg + tiitg;
    const int64_t n_groups = args.n_elements / 128;
    if (group_idx >= n_groups) return;

    const device float * in = src + group_idx * 128;
    device float * out = dst + group_idx * 128;

    // Load into half4 vectors for fast butterfly
    half4 v[32];
    const bool is_inverse = (args.direction == 1);

    // Apply first signs (s1 for fwd, s2 for inv)
    for (int i = 0; i < 32; i++) {
        float4 f = float4(in[i*4], in[i*4+1], in[i*4+2], in[i*4+3]);
        half4 s = is_inverse ? turbo_wht_signs2_h4[i] : turbo_wht_signs1_h4[i];
        v[i] = half4(f) * s;
    }

    // WHT butterfly (7 stages, vectorized half4)
    // h=1: within each half4
    for (int i = 0; i < 32; i++) {
        half4 a = v[i];
        v[i] = half4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
    }
    // h=2: within each half4
    for (int i = 0; i < 32; i++) {
        half4 a = v[i];
        v[i] = half4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    }
    // h=4..64: between half4 vectors
    for (int h = 4; h < 128; h *= 2) {
        int vec_stride = h / 4;
        for (int i = 0; i < 32; i++) {
            int group_pos = i % (2 * vec_stride);
            if (group_pos < vec_stride) {
                int partner = i + vec_stride;
                half4 a = v[i], b = v[partner];
                v[i]       = a + b;
                v[partner] = a - b;
            }
        }
    }

    // Apply second signs + normalize, write output as fp32
    const half4 inv_sqrt = half4(0.08838834764831845h);
    for (int i = 0; i < 32; i++) {
        half4 s = is_inverse ? turbo_wht_signs1_h4[i] : turbo_wht_signs2_h4[i];
        float4 f = float4(v[i] * inv_sqrt * s);
        out[i*4]   = f.x;
        out[i*4+1] = f.y;
        out[i*4+2] = f.z;
        out[i*4+3] = f.w;
    }
}

// Shared pre-rotation kernels (used by both TQ3 and TQ4 for mul_mm path)
kernel void kernel_tq3_rotate_act(
        device float * x [[buffer(0)]],
        constant int64_t & n [[buffer(1)]],
        uint tpig [[thread_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int64_t base = ((int64_t)tpig / 32) * 32;
    if (base >= n) return;

    float val = x[base + tiisg] * tq3_signs[tiisg];
    for (ushort step = 1; step < 32; step <<= 1) {
        float other = simd_shuffle_xor(val, step);
        val = (tiisg & step) ? (other - val) : (other + val);
    }
    x[base + tiisg] = val * tq3_inv_sqrt32;
}

kernel void kernel_tq3_unrotate_act(
        device float * x [[buffer(0)]],
        constant int64_t & n [[buffer(1)]],
        uint tpig [[thread_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const int64_t base = ((int64_t)tpig / 32) * 32;
    if (base >= n) return;

    float val = x[base + tiisg];
    for (ushort step = 1; step < 32; step <<= 1) {
        float other = simd_shuffle_xor(val, step);
        val = (tiisg & step) ? (other - val) : (other + val);
    }
    x[base + tiisg] = val * tq3_inv_sqrt32 * tq3_signs[tiisg];
}

constant float convrot_h4[4][4] = {
    { 1.0f,  1.0f,  1.0f, -1.0f},
    { 1.0f,  1.0f, -1.0f,  1.0f},
    { 1.0f, -1.0f,  1.0f,  1.0f},
    {-1.0f,  1.0f,  1.0f,  1.0f},
};

kernel void kernel_convrot(
        device const float * src [[buffer(0)]],
        device       float * dst [[buffer(1)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float buf[2][QK8_CR];

    for (ushort i = tid; i < QK8_CR; i += 64) {
        buf[0][i] = src[group * QK8_CR + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort rd = 0;
    ushort wr = 1;
    for (ushort len = 4, shift = 0; len <= QK8_CR; len *= 4, shift += 2) {
        const ushort quarter = len / 4;
        for (ushort i = tid; i < QK8_CR; i += 64) {
            const ushort base = i & ~(len - 1);
            const ushort row = (i >> shift) & 3;
            const ushort col = i & (quarter - 1);

            float sum = 0.0f;
            for (ushort j = 0; j < 4; ++j) {
                sum += convrot_h4[row][j] * buf[rd][base + j * quarter + col];
            }
            buf[wr][i] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ushort tmp = rd;
        rd = wr;
        wr = tmp;
    }

    for (ushort i = tid; i < QK8_CR; i += 64) {
        dst[group * QK8_CR + i] = buf[rd][i] * (1.0f / 16.0f);
    }
}
