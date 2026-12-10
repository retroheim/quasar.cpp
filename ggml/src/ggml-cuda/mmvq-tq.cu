/*
 * Fused mul_mat for TQ4_1S / TQ3_1S weight types.
 *
 * ne[1]≤8: dp4a multi-token kernel (weight reuse across tokens)
 * ne[1]>8: runtime TQ4_1S→q8_0 scratch + cuBLAS tensor core GEMM
 */

#include "mmvq-tq.cuh"
#include "mmvq.cuh"
#include "turbo-quant.cuh"
#include "convert.cuh"
#include "mmq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_USE_WMMA
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#include <mma.h>
using namespace nvcuda;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
#endif

#define MMVQ_TQ_NWARPS 4
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// ============================================================================
// Pre-rotate activation to q8_1 format (for TQ4_1S dp4a path)
// ============================================================================

static __global__ void tq_prerotate_q8_1(
        const float * __restrict__ src,
        block_q8_1  * __restrict__ dst,
        const int n_elements) {

    const int block_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int offset = block_idx * 32 + lane;
    if (offset >= n_elements) return;

    float val = src[offset];
    val *= TQ_WEIGHT_SIGNS[lane];

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = __shfl_xor_sync(0xffffffff, val, h);
        val = (lane & h) ? (o - val) : (val + o);
    }
    val *= 0.17677669529663688f;

    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));

    float sum = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);

    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? 127.0f / amax : 0.0f;

    dst[block_idx].qs[lane] = (int8_t)roundf(val * id);
    if (lane == 0) {
        dst[block_idx].ds = make_half2(__float2half(d), __float2half(sum));
    }
}

// ============================================================================
// TQ4_1S: dp4a path with fixed int8 centroid LUT + q8_1 activation
// ============================================================================

// Fixed int8 centroid table: centroid_i8[i] = round(TQ4_CENTROIDS_WEIGHT[i] * 127 / 2.733)
// Rescale factor to recover float centroids: 2.733 / 127
static constexpr float TQ4_CENTROID_I8_RESCALE = 2.733f / 127.0f;
// TQ3_1S: kvalues_tq3[i] = round(TQ3_CENTROIDS[i] * 127 / 1.996684), so the rescale is 1.996684 / 127.
static constexpr float TQ3_CENTROID_I8_RESCALE = 1.996684f / 127.0f;

// TQ decode path: int8 dp4a on NVIDIA, CDNA, RDNA2 and RDNA3.0, scalar float elsewhere.
// TQ3_1S takes dp4a on HIP only. GGML_TQ_DP4A=1/0 forces either path.
static bool tq_use_dp4a(int cc, ggml_type type) {
    if (type != GGML_TYPE_TQ4_1S && type != GGML_TYPE_TQ3_1S && type != GGML_TYPE_TQ3_4S) {
        return false;
    }
#ifndef GGML_USE_HIP
    if (type == GGML_TYPE_TQ3_1S || type == GGML_TYPE_TQ3_4S) {
        return false;
    }
#endif
    static const int force = getenv("GGML_TQ_DP4A") ? atoi(getenv("GGML_TQ_DP4A")) : -1;
    if (force == 1) {
        return true;
    }
    if (force == 0) {
        return false;
    }
    return !GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_CDNA(cc) ||
           GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_0(cc);
}

// Register-based centroid lookup: maps 4 qs bytes (1 uint32) to 2 packed 4× centroid_i8 for dp4a.
// Processes a full uint32 at once, sharing nibble extraction across both byte pairs.
__device__ __forceinline__ void tq4_cents8_reg(uint32_t four_bytes, int &c0, int &c1) {
    // 4 qs bytes -> 8 nibble indices -> 8 int8 centroids, in natural element order
    // (element 2k = low nibble of byte k, element 2k+1 = high nibble of byte k).
    //
    // This uses the hardware byte-permute (v_perm_b32) through get_int_from_table_16, the same
    // path IQ4_NL/MXFP4 use on ROCm. NOTE: do NOT express this with HIP's __byte_perm() wrapper
    // -- with a runtime selector its generic fallback lowers through a dynamically indexed byte
    // union that PromoteAlloca turns into a 32KB LDS staging area plus ds_read_u8 chains, which
    // caps occupancy and costs ~3x. __builtin_amdgcn_perm maps 1:1 to the instruction.
    //
    // The previous shift-based fallback avoided that bug but cost ~100 ALU ops per call (~400
    // per 32-weight block), which made the TQ decode kernels ALU-bound rather than
    // bandwidth-bound on CDNA.
    const int2 v = get_int_from_table_16((int) four_bytes, kvalues_tq4);

    // v.x = centroids for even elements (0,2,4,6), v.y = odd elements (1,3,5,7).
    // Interleave back to natural order: c0 = [e0,e1,e2,e3], c1 = [e4,e5,e6,e7].
#if defined(GGML_USE_HIP)
    c0 = (int) __builtin_amdgcn_perm(v.y, v.x, 0x05010400);
    c1 = (int) __builtin_amdgcn_perm(v.y, v.x, 0x07030602);
#else
    // nvcc / MUSA: prmt selector nibbles pick bytes 0-3 from the first operand and 4-7 from
    // the second. Same byte order as the HIP form above.
    c0 = __byte_perm(v.x, v.y, 0x5140);
    c1 = __byte_perm(v.x, v.y, 0x7362);
#endif
}

// TQ3_1S: expand 8 packed 3-bit indices (low 24 bits of g24) into two int8x4 words for dp4a.
// The 8-entry int8 centroid table fits exactly in the byte-permute 8-byte source window
// ({HI,LO} = entries 4..7, 0..3), so each group of four lookups is a single permute once the
// 3-bit fields have been spread into selector positions. Values match kvalues_tq3; recover the
// scale with TQ3_CENTROID_I8_RESCALE.
static __device__ __forceinline__ void tq3_cents8_reg(uint32_t g24, int &c0, int &c1) {
    // LO = { -127, -82, -47, -16 }, HI = { 15, 46, 81, 127 } as packed int8 bytes.
    constexpr uint32_t LO = 0xF0D1AE81u;
    constexpr uint32_t HI = 0x7F512E0Fu;
#if defined(GGML_USE_HIP)
    // v_perm_b32 takes one selector BYTE per output byte, so a 3-bit index goes in at 8-bit
    // spacing. Same {HI,LO} window as tq4_cents8_reg above: 0..3 index LO, 4..7 index HI.
    const uint32_t s0 = ( (g24        & 7u)      ) | (((g24 >>  3) & 7u) <<  8)
                      | (((g24 >>  6) & 7u) << 16) | (((g24 >>  9) & 7u) << 24);
    const uint32_t s1 = (((g24 >> 12) & 7u)      ) | (((g24 >> 15) & 7u) <<  8)
                      | (((g24 >> 18) & 7u) << 16) | (((g24 >> 21) & 7u) << 24);
    c0 = __builtin_amdgcn_perm(HI, LO, s0);
    c1 = __builtin_amdgcn_perm(HI, LO, s1);
#else
    // prmt takes one selector nibble per output byte, and __byte_perm takes bytes 0-3 from its
    // first operand, so the same {HI,LO} window is (LO, HI) here.
    const uint32_t s0 = ( (g24        & 7u)      ) | (((g24 >>  3) & 7u) <<  4)
                      | (((g24 >>  6) & 7u) <<  8) | (((g24 >>  9) & 7u) << 12);
    const uint32_t s1 = (((g24 >> 12) & 7u)      ) | (((g24 >> 15) & 7u) <<  4)
                      | (((g24 >> 18) & 7u) <<  8) | (((g24 >> 21) & 7u) << 12);
    c0 = __byte_perm(LO, HI, s0);
    c1 = __byte_perm(LO, HI, s1);
#endif
}

// Unpack the four 3-byte index groups of a TQ3_1S block from its 12 qs bytes, read as three
// aligned words (qs starts at offset 4 in the 16-byte block). Group g covers elements 8g..8g+7.
static __device__ __forceinline__ void tq3_groups(const uint8_t * __restrict__ qs,
                                                  uint32_t &g0, uint32_t &g1, uint32_t &g2, uint32_t &g3) {
    const uint32_t * w = (const uint32_t *) qs;
    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
    g0 =  w0        & 0x00FFFFFFu;
    g1 = (w0 >> 24) | ((w1 & 0x0000FFFFu) << 8);
    g2 = (w1 >> 16) | ((w2 & 0x000000FFu) << 16);
    g3 =  w2 >> 8;
}

// TQ3_1S and TQ3_4S share the 3-bit index packing of a 32-value block and differ only in where
// its two half-block scales live: in the block itself, or as 6-bit multiples in the header of
// the 128-value super-block holding it. These give a row's length in bytes and, for block ib of
// a row, its index bytes and scales, so a kernel written for one serves both.
template <ggml_type T>
static __device__ __forceinline__ int64_t tq3_row_bytes(const int blocks_per_row) {
    static_assert(T == GGML_TYPE_TQ3_1S || T == GGML_TYPE_TQ3_4S, "TQ3 types only");
    return T == GGML_TYPE_TQ3_1S ? (int64_t) blocks_per_row * (int64_t) sizeof(block_tq3_1s)
                                 : (int64_t) (blocks_per_row / 4) * (int64_t) sizeof(block_tq3_4s);
}

template <ggml_type T>
static __device__ __forceinline__ const uint8_t * tq3_block_at(const char * __restrict__ x_row, const int ib,
                                                              float & d0, float & d1) {
    if constexpr (T == GGML_TYPE_TQ3_1S) {
        const block_tq3_1s * blk = (const block_tq3_1s *) x_row + ib;
        d0 = __half2float(blk->d0);
        d1 = __half2float(blk->d1);
        return blk->qs;
    } else {
        const block_tq3_4s * sb = (const block_tq3_4s *) x_row + (ib >> 2);
        const float2 d = tq3_4s_sub_scales(sb, ib & 3);
        d0 = d.x;
        d1 = d.y;
        return sb->qs + 12*(ib & 3);
    }
}

// ============================================================================
// Pre-rotate activation to float (for TQ3_1S scalar path)
// ============================================================================

// NOTE: dst is float, not half. The rotated activation for a given input
// element is REUSED against every one of the (up to 1024+) output rows in
// mul_mat_tq3_1s_multi/mul_mat_tq4_1s_scalar_multi below, so a per-element
// fp16 rounding error here is not independent per-row noise that averages
// out — it's a fixed bias replayed into every row's dot product. For real
// (non-uniform, elementwise-scaled) model activations — e.g. DeepSeek-V4's
// attn_norm output, which is RMSNorm * a learned per-channel weight with
// large dynamic range — this compounded into ~2% per-layer error at
// blk.0.attn_q_a (verified via eval-callback node diffing against the CPU
// reference: qr-0 sum -0.771243 true weights) but was invisible on
// synthetic/uniform test-backend-ops data, and accumulated across 61 layers
// into token-soup garbage output. Keeping the rotated activation in float
// (the WHT butterfly itself was always computed in float registers; only
// the final store truncated to half) removes this without touching the
// weight-side quantization or the WHT math itself.
static __global__ void tq_prerotate_activation(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        const int n_elements) {

    const int block_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int offset = block_idx * 32 + lane;
    if (offset >= n_elements) return;

    float val = src[offset];
    val *= TQ_WEIGHT_SIGNS[lane];

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = __shfl_xor_sync(0xffffffff, val, h);
        val = (lane & h) ? (o - val) : (val + o);
    }
    val *= 0.17677669529663688f;
    dst[offset] = val;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ float tq3_cent_reg(uint32_t idx) {
    switch (idx & 7u) {
        case 0: return -1.996684f;
        case 1: return -1.291398f;
        case 2: return -0.740341f;
        case 3: return -0.247508f;
        case 4: return  0.230106f;
        case 5: return  0.725222f;
        case 6: return  1.277503f;
        case 7: return  1.988943f;
        default: return 0.0f;
    }
}
#endif

static __device__ __forceinline__ uint32_t tq3_extract_index_fast(const uint8_t * __restrict__ qs, int lane) {
    const int group = lane >> 3;
    const int shift = (lane & 7) * 3;
    const uint8_t * qp = qs + group * 3;
    const uint32_t packed = (uint32_t)qp[0] | ((uint32_t)qp[1] << 8) | ((uint32_t)qp[2] << 16);
    return (packed >> shift) & 7u;
}

// ============================================================================
// Multi-token TQ4_1S dp4a kernel (ncols_dst ≤ 8)
// Weight data loaded once per block, reused across all ncols_dst tokens.
// ============================================================================

template <int ncols_dst>
static __global__ void mul_mat_tq4_1s_dp4a_multi(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,
        float            * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

    const int row = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ4_1S;
    const block_tq4_1s * x_row = ((const block_tq4_1s *) vx) + (int64_t)row * blocks_per_row;

    float sumf[ncols_dst] = {};

    for (int ib = lane; ib < blocks_per_row; ib += WARP_SIZE) {
        const block_tq4_1s * blk = &x_row[ib];
        const float fd0 = __half2float(blk->d0);
        const float fd1 = __half2float(blk->d1);

        // Load weight once, reuse across all tokens
        const uint32_t * qs32 = (const uint32_t *)(blk->qs);
        const uint32_t w0 = qs32[0], w1 = qs32[1], w2 = qs32[2], w3 = qs32[3];

        int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
        tq4_cents8_reg(w0, c0_0, c1_0);
        tq4_cents8_reg(w1, c0_1, c1_1);
        tq4_cents8_reg(w2, c0_2, c1_2);
        tq4_cents8_reg(w3, c0_3, c1_3);

        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const block_q8_1 * a_blk = &vy_q8[j * stride_col_y + ib];
            const float d_act = __half2float((__half)a_blk->ds.x);
            const int * a_qs = (const int *)(a_blk->qs);

            const int s0 = ggml_cuda_dp4a(c0_0, a_qs[0], ggml_cuda_dp4a(c1_0, a_qs[1],
                           ggml_cuda_dp4a(c0_1, a_qs[2], ggml_cuda_dp4a(c1_1, a_qs[3], 0))));
            const int s1 = ggml_cuda_dp4a(c0_2, a_qs[4], ggml_cuda_dp4a(c1_2, a_qs[5],
                           ggml_cuda_dp4a(c0_3, a_qs[6], ggml_cuda_dp4a(c1_3, a_qs[7], 0))));

            sumf[j] += d_act * (fd0 * (float)s0 + fd1 * (float)s1);
        }
    }

    // Apply centroid int8→float rescale + warp reduction
    #pragma unroll
    for (int j = 0; j < ncols_dst; j++)
        sumf[j] *= TQ4_CENTROID_I8_RESCALE;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            sumf[j] += __shfl_xor_sync(0xffffffff, sumf[j], offset);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            dst[j * stride_col_dst + row] = sumf[j];
    }
}

// Multi-token TQ3_1S dp4a kernel (ncols_dst <= 8): the TQ4_1S kernel above with the 3-bit
// unpack. The four 8-element index groups of a block expand through tq3_cents8_reg.
template <int ncols_dst, ggml_type T = GGML_TYPE_TQ3_1S>   // T: TQ3_1S or TQ3_4S, see tq3_block_at
static __global__ void mul_mat_tq3_1s_dp4a_multi(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,
        float            * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

    const int row = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ3_0;
    const char * x_row = (const char *) vx + (int64_t) row * tq3_row_bytes<T>(blocks_per_row);

    float sumf[ncols_dst] = {};

    for (int ib = lane; ib < blocks_per_row; ib += WARP_SIZE) {
        float fd0, fd1;
        const uint8_t * qs = tq3_block_at<T>(x_row, ib, fd0, fd1);

        // Load weight once, reuse across all tokens. 3-bit indices pack 8-per-3-bytes,
        // so the block's 12 qs bytes give four 8-element groups.
        uint32_t g0, g1, g2, g3;
        tq3_groups(qs, g0, g1, g2, g3);

        int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
        tq3_cents8_reg(g0, c0_0, c1_0);
        tq3_cents8_reg(g1, c0_1, c1_1);
        tq3_cents8_reg(g2, c0_2, c1_2);
        tq3_cents8_reg(g3, c0_3, c1_3);

        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const block_q8_1 * a_blk = &vy_q8[j * stride_col_y + ib];
            const float d_act = __half2float((__half)a_blk->ds.x);
            const int * a_qs = (const int *)(a_blk->qs);

            const int s0 = ggml_cuda_dp4a(c0_0, a_qs[0], ggml_cuda_dp4a(c1_0, a_qs[1],
                           ggml_cuda_dp4a(c0_1, a_qs[2], ggml_cuda_dp4a(c1_1, a_qs[3], 0))));
            const int s1 = ggml_cuda_dp4a(c0_2, a_qs[4], ggml_cuda_dp4a(c1_2, a_qs[5],
                           ggml_cuda_dp4a(c0_3, a_qs[6], ggml_cuda_dp4a(c1_3, a_qs[7], 0))));

            sumf[j] += d_act * (fd0 * (float)s0 + fd1 * (float)s1);
        }
    }

    // Apply centroid int8 -> float rescale + warp reduction
    #pragma unroll
    for (int j = 0; j < ncols_dst; j++)
        sumf[j] *= TQ3_CENTROID_I8_RESCALE;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            sumf[j] += __shfl_xor_sync(0xffffffff, sumf[j], offset);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            dst[j * stride_col_dst + row] = sumf[j];
    }
}

// Multi-row TQ3_1S dp4a kernel: each warp owns nrows_per_warp rows and reads each activation
// block once for all of them, instead of once per row.
template <int ncols_dst, int nrows_per_warp, ggml_type T = GGML_TYPE_TQ3_1S>   // T: see tq3_block_at
static __global__ void mul_mat_tq3_1s_dp4a_multirow(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,
        float            * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

    const int row0 = (blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y) * nrows_per_warp;
    if (row0 >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ3_0;
    const char * x_base = (const char *) vx;
    const int64_t row_bytes = tq3_row_bytes<T>(blocks_per_row);

    float sumf[nrows_per_warp][ncols_dst] = {};

    for (int ib = lane; ib < blocks_per_row; ib += WARP_SIZE) {
        // Activation blocks: read once per ib, reused across every row this warp owns.
        int   a_qs[ncols_dst][8];
        float d_act[ncols_dst];
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const block_q8_1 * a_blk = &vy_q8[j * stride_col_y + ib];
            d_act[j] = __half2float((__half)a_blk->ds.x);
            const int * p = (const int *)(a_blk->qs);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                a_qs[j][t] = p[t];
            }
        }

        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            const int row = row0 + r;
            if (nrows_per_warp > 1 && row >= nrows_x) {
                break;
            }

            float fd0, fd1;
            const uint8_t * qs = tq3_block_at<T>(x_base + (int64_t) row * row_bytes, ib, fd0, fd1);

            uint32_t g0, g1, g2, g3;
            tq3_groups(qs, g0, g1, g2, g3);

            int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
            tq3_cents8_reg(g0, c0_0, c1_0);
            tq3_cents8_reg(g1, c0_1, c1_1);
            tq3_cents8_reg(g2, c0_2, c1_2);
            tq3_cents8_reg(g3, c0_3, c1_3);

            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                const int s0 = ggml_cuda_dp4a(c0_0, a_qs[j][0], ggml_cuda_dp4a(c1_0, a_qs[j][1],
                               ggml_cuda_dp4a(c0_1, a_qs[j][2], ggml_cuda_dp4a(c1_1, a_qs[j][3], 0))));
                const int s1 = ggml_cuda_dp4a(c0_2, a_qs[j][4], ggml_cuda_dp4a(c1_2, a_qs[j][5],
                               ggml_cuda_dp4a(c0_3, a_qs[j][6], ggml_cuda_dp4a(c1_3, a_qs[j][7], 0))));

                sumf[r][j] += d_act[j] * (fd0 * (float) s0 + fd1 * (float) s1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < nrows_per_warp; r++) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            sumf[r][j] *= TQ3_CENTROID_I8_RESCALE;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                sumf[r][j] += __shfl_xor_sync(0xffffffff, sumf[r][j], offset);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            const int row = row0 + r;
            if (nrows_per_warp > 1 && row >= nrows_x) {
                break;
            }
            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                dst[j * stride_col_dst + row] = sumf[r][j];
            }
        }
    }
}

// Multi-row TQ4_1S dp4a kernel, as mul_mat_tq3_1s_dp4a_multirow.
template <int ncols_dst, int nrows_per_warp>
static __global__ void mul_mat_tq4_1s_dp4a_multirow(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,
        float            * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

    const int row0 = (blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y) * nrows_per_warp;
    if (row0 >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ4_1S;
    const block_tq4_1s * x_base = (const block_tq4_1s *) vx;

    float sumf[nrows_per_warp][ncols_dst] = {};

    for (int ib = lane; ib < blocks_per_row; ib += WARP_SIZE) {
        // Activation blocks: read once per ib, reused across every row this warp owns.
        int   a_qs[ncols_dst][8];
        float d_act[ncols_dst];
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const block_q8_1 * a_blk = &vy_q8[j * stride_col_y + ib];
            d_act[j] = __half2float((__half)a_blk->ds.x);
            const int * p = (const int *)(a_blk->qs);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                a_qs[j][t] = p[t];
            }
        }

        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            const int row = row0 + r;
            if (nrows_per_warp > 1 && row >= nrows_x) {
                break;
            }

            const block_tq4_1s * blk = x_base + (int64_t) row * blocks_per_row + ib;
            const float fd0 = __half2float(blk->d0);
            const float fd1 = __half2float(blk->d1);

            const uint32_t * qs32 = (const uint32_t *)(blk->qs);
            const uint32_t w0 = qs32[0], w1 = qs32[1], w2 = qs32[2], w3 = qs32[3];

            int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
            tq4_cents8_reg(w0, c0_0, c1_0);
            tq4_cents8_reg(w1, c0_1, c1_1);
            tq4_cents8_reg(w2, c0_2, c1_2);
            tq4_cents8_reg(w3, c0_3, c1_3);

            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                const int s0 = ggml_cuda_dp4a(c0_0, a_qs[j][0], ggml_cuda_dp4a(c1_0, a_qs[j][1],
                               ggml_cuda_dp4a(c0_1, a_qs[j][2], ggml_cuda_dp4a(c1_1, a_qs[j][3], 0))));
                const int s1 = ggml_cuda_dp4a(c0_2, a_qs[j][4], ggml_cuda_dp4a(c1_2, a_qs[j][5],
                               ggml_cuda_dp4a(c0_3, a_qs[j][6], ggml_cuda_dp4a(c1_3, a_qs[j][7], 0))));

                sumf[r][j] += d_act[j] * (fd0 * (float) s0 + fd1 * (float) s1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < nrows_per_warp; r++) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            sumf[r][j] *= TQ4_CENTROID_I8_RESCALE;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                sumf[r][j] += __shfl_xor_sync(0xffffffff, sumf[r][j], offset);
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < nrows_per_warp; r++) {
            const int row = row0 + r;
            if (nrows_per_warp > 1 && row >= nrows_x) {
                break;
            }
            #pragma unroll
            for (int j = 0; j < ncols_dst; j++) {
                dst[j * stride_col_dst + row] = sumf[r][j];
            }
        }
    }
}

// ============================================================================
// Multi-token TQ3_1S scalar kernel (ncols_dst ≤ 8)
// ============================================================================

template <int ncols_dst, ggml_type T = GGML_TYPE_TQ3_1S>   // T: TQ3_1S or TQ3_4S, see tq3_block_at
static __global__ void mul_mat_tq3_1s_multi(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    __shared__ float s_lut[8];
    if (threadIdx.y == 0 && threadIdx.x < 8) {
        s_lut[threadIdx.x] = TQ3_CENTROIDS_WEIGHT[threadIdx.x];
    }
    __syncthreads();
#endif

    const int row  = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ3_0;
    const char * x_row = (const char *) vx + (int64_t) row * tq3_row_bytes<T>(blocks_per_row);

    float sumf[ncols_dst] = {};

    for (int ib = 0; ib < blocks_per_row; ib++) {
        float d0, d1;
        const uint8_t * qs = tq3_block_at<T>(x_row, ib, d0, d1);
        const float d = (lane < 16) ? d0 : d1;
        const uint32_t idx = tq3_extract_index_fast(qs, lane);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const float w = tq3_cent_reg(idx) * d;
#else
        const float w = s_lut[idx] * d;
#endif

        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const float act = vy_rot[j * stride_col_y + ib * QK_TQ3_0 + lane];
            sumf[j] = __fmaf_rn(act, w, sumf[j]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            sumf[j] += __shfl_xor_sync(0xffffffff, sumf[j], offset);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            dst[j * stride_col_dst + row] = sumf[j];
    }
}

// ============================================================================
// TQ4_1S scalar/float kernel (AMD fallback — no dp4a)
// Same pattern as TQ3_1S: pre-rotated float activations, scalar centroid lookup.
// On RDNA4, sudot4 throughput differs from NVIDIA dp4a — this path is faster.
// ============================================================================

template <int ncols_dst>
static __global__ void mul_mat_tq4_1s_scalar_multi(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int stride_col_y,
        const int stride_col_dst) {

    __shared__ float s_lut[16];
    if (threadIdx.y == 0 && threadIdx.x < 16) {
        s_lut[threadIdx.x] = TQ4_CENTROIDS_WEIGHT[threadIdx.x];
    }
    __syncthreads();

    const int row  = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ4_1S;
    const block_tq4_1s * x_row = ((const block_tq4_1s *) vx) + (int64_t)row * blocks_per_row;

    float sumf[ncols_dst] = {};

    for (int ib = 0; ib < blocks_per_row; ib++) {
        const float d = (lane < 16) ? __half2float(x_row[ib].d0) : __half2float(x_row[ib].d1);
        const uint8_t idx = (x_row[ib].qs[lane / 2] >> ((lane & 1) * 4)) & 0xF;
        const float w = s_lut[idx] * d;

        #pragma unroll
        for (int j = 0; j < ncols_dst; j++) {
            const float act = vy_rot[j * stride_col_y + ib * QK_TQ4_1S + lane];
            sumf[j] += act * w;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            sumf[j] += __shfl_xor_sync(0xffffffff, sumf[j], offset);
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < ncols_dst; j++)
            dst[j * stride_col_dst + row] = sumf[j];
    }
}

// ============================================================================
// Dispatch: ne[1]=1 (decode), ne[1]≤8 (multi-token dp4a / scalar)
// ne[1]>8 handled by ggml_cuda_mul_mat_tq4_1s_cublas (runtime dequant + cuBLAS)
// dp4a or scalar per tq_use_dp4a
// ============================================================================

template <int ncols_dst, int nrows_per_warp>
static void launch_tq4_1s_multirow_impl(
        const void * src0_d, const block_q8_1 * q8_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const int rows_per_block = MMVQ_TQ_NWARPS * nrows_per_warp;
    const dim3 grid((nrows_x + rows_per_block - 1) / rows_per_block);
    mul_mat_tq4_1s_dp4a_multirow<ncols_dst, nrows_per_warp><<<grid, block, 0, stream>>>(
        src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

template <int ncols_dst>
static void launch_tq4_1s_multi(
        const void * src0_d, const block_q8_1 * q8_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    // Two rows per warp from 3 columns, as for TQ3_1S. HIP only until it is measured on NVIDIA.
#if defined(GGML_USE_HIP)
    if constexpr (ncols_dst >= 3) {
        launch_tq4_1s_multirow_impl<ncols_dst, 2>(
            src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream);
        return;
    }
#endif
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const dim3 grid((nrows_x + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    mul_mat_tq4_1s_dp4a_multi<ncols_dst><<<grid, block, 0, stream>>>(
        src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

template <int ncols_dst>
static void launch_tq4_1s_scalar_multi(
        const void * src0_d, const float * act_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const dim3 grid((nrows_x + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    mul_mat_tq4_1s_scalar_multi<ncols_dst><<<grid, block, 0, stream>>>(
        src0_d, act_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

template <int ncols_dst, ggml_type T = GGML_TYPE_TQ3_1S>
static void launch_tq3_1s_multi(
        const void * src0_d, const float * act_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const dim3 grid((nrows_x + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    mul_mat_tq3_1s_multi<ncols_dst, T><<<grid, block, 0, stream>>>(
        src0_d, act_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

template <int ncols_dst, int nrows_per_warp, ggml_type T>
static void launch_tq3_1s_dp4a_multirow_impl(
        const void * src0_d, const block_q8_1 * q8_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const int rows_per_block = MMVQ_TQ_NWARPS * nrows_per_warp;
    const dim3 grid((nrows_x + rows_per_block - 1) / rows_per_block);
    mul_mat_tq3_1s_dp4a_multirow<ncols_dst, nrows_per_warp, T><<<grid, block, 0, stream>>>(
        src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

template <int ncols_dst, ggml_type T = GGML_TYPE_TQ3_1S>
static void launch_tq3_1s_dp4a_multi(
        const void * src0_d, const block_q8_1 * q8_buf,
        float * dst_d, int ncols_x, int nrows_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    // Two rows per warp pay from 3 columns up (measured on CDNA, RDNA2 and RDNA3).
    if constexpr (ncols_dst >= 3) {
        launch_tq3_1s_dp4a_multirow_impl<ncols_dst, 2, T>(
            src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream);
        return;
    }
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const dim3 grid((nrows_x + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    mul_mat_tq3_1s_dp4a_multi<ncols_dst, T><<<grid, block, 0, stream>>>(
        src0_d, q8_buf, dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst);
}

#if defined(GGML_CUDA_USE_WMMA)
// ============================================================================
// Multi-token TQ4_1S / TQ3_1S WMMA Tensor Core kernels (ncols_dst > 8, prompt processing)
// WMMA needs sm_70+; older arches get NO_DEVICE_CODE stubs
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA

static __device__ __forceinline__ float tq4_cent_float(uint32_t idx) {
    switch (idx & 0xFu) {
        case 0:  return -2.732590f;
        case 1:  return -2.069017f;
        case 2:  return -1.618046f;
        case 3:  return -1.256231f;
        case 4:  return -0.942340f;
        case 5:  return -0.656759f;
        case 6:  return -0.388048f;
        case 7:  return -0.128395f;
        case 8:  return  0.128395f;
        case 9:  return  0.388048f;
        case 10: return  0.656759f;
        case 11: return  0.942340f;
        case 12: return  1.256231f;
        case 13: return  1.618046f;
        case 14: return  2.069017f;
        case 15: return  2.732590f;
        default: return  0.0f;
    }
}

template <int NWARPS>
static __global__ void mul_mat_tq4_1s_wmma_kernel(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int ncols_dst,
        const int stride_col_y,
        const int stride_col_dst) {

    const int warp_id = threadIdx.x / 32;
    const int lane    = threadIdx.x % 32;

    const int warp_id_in_grid_m = blockIdx.y * NWARPS + warp_id;
    const int warp_id_in_grid_n = blockIdx.x;

    const int m_base = warp_id_in_grid_m * WMMA_M;
    const int n_base = warp_id_in_grid_n * WMMA_N;

    if (m_base >= nrows_x || n_base >= ncols_dst) return;

    __shared__ half sh_a[NWARPS][WMMA_M][WMMA_K + 1];
    __shared__ half sh_b[NWARPS][WMMA_K][WMMA_N + 1];

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c;

    wmma::fill_fragment(frag_c, 0.0f);

    const int blocks_per_row = ncols_x / QK_TQ4_1S;

    for (int k_outer = 0; k_outer < ncols_x; k_outer += WMMA_K) {
        const int elem_idx = lane * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int flat = elem_idx + e;
            const int r_local = flat / WMMA_K;
            const int k_local = flat % WMMA_K;
            const int r_global = m_base + r_local;
            const int k_global = k_outer + k_local;

            if (r_global < nrows_x && k_global < ncols_x) {
                const int ib = k_global / QK_TQ4_1S;
                const int lane_in_blk = k_global % QK_TQ4_1S;
                const block_tq4_1s * blk = ((const block_tq4_1s *)vx) + (int64_t)r_global * blocks_per_row + ib;

                const float d = (lane_in_blk < 16) ? __half2float(blk->d0) : __half2float(blk->d1);
                const uint8_t idx = (blk->qs[lane_in_blk / 2] >> ((lane_in_blk & 1) * 4)) & 0xFu;
                sh_a[warp_id][r_local][k_local] = __float2half(tq4_cent_float(idx) * d);
            } else {
                sh_a[warp_id][r_local][k_local] = __float2half(0.0f);
            }
        }

        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int flat = elem_idx + e;
            const int k_local = flat / WMMA_N;
            const int n_local = flat % WMMA_N;
            const int k_global = k_outer + k_local;
            const int n_global = n_base + n_local;

            if (n_global < ncols_dst && k_global < ncols_x) {
                const float act = vy_rot[n_global * stride_col_y + k_global];
                sh_b[warp_id][k_local][n_local] = __float2half(act);
            } else {
                sh_b[warp_id][k_local][n_local] = __float2half(0.0f);
            }
        }

        __syncwarp();

        wmma::load_matrix_sync(frag_a, &sh_a[warp_id][0][0], WMMA_K + 1);
        wmma::load_matrix_sync(frag_b, &sh_b[warp_id][0][0], WMMA_N + 1);

        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
    }

    __shared__ float sh_dst[NWARPS][WMMA_M][WMMA_N + 1];
    wmma::store_matrix_sync(&sh_dst[warp_id][0][0], frag_c, WMMA_N + 1, wmma::mem_row_major);
    __syncwarp();

    #pragma unroll
    for (int e = 0; e < 8; e++) {
        const int flat = lane * 8 + e;
        const int r_local = flat / WMMA_N;
        const int n_local = flat % WMMA_N;
        const int r_global = m_base + r_local;
        const int n_global = n_base + n_local;

        if (r_global < nrows_x && n_global < ncols_dst) {
            dst[n_global * stride_col_dst + r_global] = sh_dst[warp_id][r_local][n_local];
        }
    }
}

template <int NWARPS>
static __global__ void mul_mat_tq3_1s_wmma_kernel(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int ncols_dst,
        const int stride_col_y,
        const int stride_col_dst) {

    const int warp_id = threadIdx.x / 32;
    const int lane    = threadIdx.x % 32;

    const int warp_id_in_grid_m = blockIdx.y * NWARPS + warp_id;
    const int warp_id_in_grid_n = blockIdx.x;

    const int m_base = warp_id_in_grid_m * WMMA_M;
    const int n_base = warp_id_in_grid_n * WMMA_N;

    if (m_base >= nrows_x || n_base >= ncols_dst) return;

    __shared__ half sh_a[NWARPS][WMMA_M][WMMA_K + 1];
    __shared__ half sh_b[NWARPS][WMMA_K][WMMA_N + 1];

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> frag_b;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c;

    wmma::fill_fragment(frag_c, 0.0f);

    const int blocks_per_row = ncols_x / QK_TQ3_0;

    for (int k_outer = 0; k_outer < ncols_x; k_outer += WMMA_K) {
        const int elem_idx = lane * 8;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int flat = elem_idx + e;
            const int r_local = flat / WMMA_K;
            const int k_local = flat % WMMA_K;
            const int r_global = m_base + r_local;
            const int k_global = k_outer + k_local;

            if (r_global < nrows_x && k_global < ncols_x) {
                const int ib = k_global / QK_TQ3_0;
                const int lane_in_blk = k_global % QK_TQ3_0;
                const block_tq3_1s * blk = ((const block_tq3_1s *)vx) + (int64_t)r_global * blocks_per_row + ib;

                const float d = (lane_in_blk < 16) ? __half2float(blk->d0) : __half2float(blk->d1);
                const uint32_t idx = tq3_extract_index_fast(blk->qs, lane_in_blk);
                sh_a[warp_id][r_local][k_local] = __float2half(tq3_cent_reg(idx) * d);
            } else {
                sh_a[warp_id][r_local][k_local] = __float2half(0.0f);
            }
        }

        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int flat = elem_idx + e;
            const int k_local = flat / WMMA_N;
            const int n_local = flat % WMMA_N;
            const int k_global = k_outer + k_local;
            const int n_global = n_base + n_local;

            if (n_global < ncols_dst && k_global < ncols_x) {
                const float act = vy_rot[n_global * stride_col_y + k_global];
                sh_b[warp_id][k_local][n_local] = __float2half(act);
            } else {
                sh_b[warp_id][k_local][n_local] = __float2half(0.0f);
            }
        }

        __syncwarp();

        wmma::load_matrix_sync(frag_a, &sh_a[warp_id][0][0], WMMA_K + 1);
        wmma::load_matrix_sync(frag_b, &sh_b[warp_id][0][0], WMMA_N + 1);

        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
    }

    __shared__ float sh_dst[NWARPS][WMMA_M][WMMA_N + 1];
    wmma::store_matrix_sync(&sh_dst[warp_id][0][0], frag_c, WMMA_N + 1, wmma::mem_row_major);
    __syncwarp();

    #pragma unroll
    for (int e = 0; e < 8; e++) {
        const int flat = lane * 8 + e;
        const int r_local = flat / WMMA_N;
        const int n_local = flat % WMMA_N;
        const int r_global = m_base + r_local;
        const int n_global = n_base + n_local;

        if (r_global < nrows_x && n_global < ncols_dst) {
            dst[n_global * stride_col_dst + r_global] = sh_dst[warp_id][r_local][n_local];
        }
    }
}

#else // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA

template <int NWARPS>
static __global__ void mul_mat_tq4_1s_wmma_kernel(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int ncols_dst,
        const int stride_col_y,
        const int stride_col_dst) {
    GGML_UNUSED_VARS(vx, vy_rot, dst, ncols_x, nrows_x, ncols_dst, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
}

template <int NWARPS>
static __global__ void mul_mat_tq3_1s_wmma_kernel(
        const void  * __restrict__ vx,
        const float * __restrict__ vy_rot,
        float       * __restrict__ dst,
        const int ncols_x,
        const int nrows_x,
        const int ncols_dst,
        const int stride_col_y,
        const int stride_col_dst) {
    GGML_UNUSED_VARS(vx, vy_rot, dst, ncols_x, nrows_x, ncols_dst, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
}

#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA

static void launch_tq4_1s_wmma(
        const void * src0_d, const float * act_buf,
        float * dst_d, int ncols_x, int nrows_x, int ncols_dst,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {

    constexpr int NWARPS = 4;
    const dim3 block(NWARPS * 32, 1);
    const dim3 grid((ncols_dst + WMMA_N - 1) / WMMA_N, (nrows_x + (WMMA_M * NWARPS) - 1) / (WMMA_M * NWARPS));

    mul_mat_tq4_1s_wmma_kernel<NWARPS><<<grid, block, 0, stream>>>(
        src0_d, act_buf, dst_d, ncols_x, nrows_x, ncols_dst, stride_col_y, stride_col_dst);
}

static void launch_tq3_1s_wmma(
        const void * src0_d, const float * act_buf,
        float * dst_d, int ncols_x, int nrows_x, int ncols_dst,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {

    constexpr int NWARPS = 4;
    const dim3 block(NWARPS * 32, 1);
    const dim3 grid((ncols_dst + WMMA_N - 1) / WMMA_N, (nrows_x + (WMMA_M * NWARPS) - 1) / (WMMA_M * NWARPS));

    mul_mat_tq3_1s_wmma_kernel<NWARPS><<<grid, block, 0, stream>>>(
        src0_d, act_buf, dst_d, ncols_x, nrows_x, ncols_dst, stride_col_y, stride_col_dst);
}
#endif // defined(GGML_CUDA_USE_WMMA)

// ============================================================================
// MoE (MUL_MAT_ID) matvec: capture-safe device-side expert routing.
//
// Replaces the generic ggml_cuda_mul_mat_id host-sync fallback for TQ weights at
// small batch. That fallback copies `ids` to the host, sorts tokens per expert on
// the CPU, copies back, and launches a data-dependent per-expert cuBLAS loop — two
// cudaStreamSynchronize per layer, and illegal to record into a CUDA graph.
//
// Here each block instead reads ids[sample*ids_stride + expert_slot] ON-DEVICE to
// select its expert's weight channel (mirrors the stock mmvq id path), so the launch
// is a fixed grid with no host round-trip: fully graph-capturable, and cheaper.
//   grid.x = row blocks (output neurons)   grid.y = expert slot (ne1 = n_expert_used)
//   grid.z = token/sample (ne2)            one dot product per (row, expert_slot, sample)
// ============================================================================

// USE_TABLE: read expert e from table[e] (a node pointer table, see ggml_mul_mat_id_set_expert_table)
// instead of vx + e*nb_expert, so an expert can live in a VRAM slot or in mapped host memory.
template <bool USE_TABLE, ggml_type T = GGML_TYPE_TQ3_1S>   // T: TQ3_1S or TQ3_4S, see tq3_block_at
static __global__ void mul_mat_tq3_1s_moe(
        const void    * __restrict__ vx,       // all experts, base pointer
        const float   * __restrict__ vy_rot,   // pre-rotated activations
        float         * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int     ncols_x,
        const int     nrows_x,
        const int64_t nb_expert,               // byte stride between experts in vx
        const int     ids_stride,              // element stride between samples in ids
        const int     nchannels_y,             // ne11
        const int64_t stride_channel_y,        // float elements to next y-channel in vy_rot
        const int64_t stride_sample_y,         // float elements to next sample in vy_rot
        const int64_t stride_channel_dst,      // elements to next expert slot in dst
        const int64_t stride_sample_dst) {     // elements to next sample in dst

    const int row = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    __shared__ float s_lut[8];
    if (threadIdx.y == 0 && threadIdx.x < 8) {
        s_lut[threadIdx.x] = TQ3_CENTROIDS_WEIGHT[threadIdx.x];
    }
    __syncthreads();
#endif

    const int expert_slot = blockIdx.y;
    const int sample      = blockIdx.z;
    const int expert      = ids[sample * ids_stride + expert_slot];
    const int channel_y   = expert_slot % nchannels_y;
    if (expert < 0) {
        // negative id: no expert (as on the CPU), its row is zero
        if (threadIdx.x == 0) {
            dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ3_0;
    const char * x_row =
        (USE_TABLE ? (const char *) ((const void * const *) vx)[expert]
                   : (const char *) vx + (int64_t) expert * nb_expert)
        + (int64_t) row * tq3_row_bytes<T>(blocks_per_row);
    const float * act = vy_rot + sample * stride_sample_y + (int64_t) channel_y * stride_channel_y;

    float sumf = 0.0f;
    for (int ib = 0; ib < blocks_per_row; ib++) {
        float d0, d1;
        const uint8_t * qs = tq3_block_at<T>(x_row, ib, d0, d1);
        const float d = (lane < 16) ? d0 : d1;
        const uint32_t idx = tq3_extract_index_fast(qs, lane);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const float w = tq3_cent_reg(idx) * d;
#else
        const float w = s_lut[idx] * d;
#endif
        sumf = __fmaf_rn(act[ib * QK_TQ3_0 + lane], w, sumf);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(0xffffffff, sumf, offset);
    }

    if (lane == 0) {
        dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = sumf;
    }
}

template <bool USE_TABLE>
static __global__ void mul_mat_tq4_1s_scalar_moe(
        const void    * __restrict__ vx,
        const float   * __restrict__ vy_rot,
        float         * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int     ncols_x,
        const int     nrows_x,
        const int64_t nb_expert,
        const int     ids_stride,
        const int     nchannels_y,
        const int64_t stride_channel_y,
        const int64_t stride_sample_y,
        const int64_t stride_channel_dst,
        const int64_t stride_sample_dst) {

    __shared__ float s_lut[16];
    if (threadIdx.y == 0 && threadIdx.x < 16) {
        s_lut[threadIdx.x] = TQ4_CENTROIDS_WEIGHT[threadIdx.x];
    }
    __syncthreads();

    const int row = blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y;
    if (row >= nrows_x) return;

    const int expert_slot = blockIdx.y;
    const int sample      = blockIdx.z;
    const int expert      = ids[sample * ids_stride + expert_slot];
    const int channel_y   = expert_slot % nchannels_y;
    if (expert < 0) {
        // negative id: no expert (as on the CPU), its row is zero
        if (threadIdx.x == 0) {
            dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int lane = threadIdx.x;
    const int blocks_per_row = ncols_x / QK_TQ4_1S;
    const block_tq4_1s * x_row =
        (const block_tq4_1s *) (USE_TABLE ? (const char *) ((const void * const *) vx)[expert]
                             : (const char *) vx + (int64_t) expert * nb_expert)
        + (int64_t) row * blocks_per_row;
    const float * act = vy_rot + sample * stride_sample_y + (int64_t) channel_y * stride_channel_y;

    float sumf = 0.0f;
    for (int ib = 0; ib < blocks_per_row; ib++) {
        const float d = (lane < 16) ? __half2float(x_row[ib].d0) : __half2float(x_row[ib].d1);
        const uint8_t idx = (x_row[ib].qs[lane / 2] >> ((lane & 1) * 4)) & 0xF;
        const float w = s_lut[idx] * d;
        sumf += act[ib * QK_TQ4_1S + lane] * w;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(0xffffffff, sumf, offset);
    }

    if (lane == 0) {
        dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = sumf;
    }
}

// NVIDIA TQ4_1S dp4a MoE variant: same device-side ids routing as the scalar kernels above, but
// the int8 dp4a inner loop of mul_mat_tq4_1s_dp4a_multi (warp-strided over blocks, q8_1 activations,
// packed-centroid LUT). One dot product per (row, expert_slot, sample) output element.
template <int LPR, bool USE_TABLE>   // LPR: lanes cooperating on one output row (must divide WARP_SIZE)
static __global__ void mul_mat_tq4_1s_dp4a_moe(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,      // pre-rotated activations (q8_1)
        float            * __restrict__ dst,
        const int32_t    * __restrict__ ids,
        const int     ncols_x,
        const int     nrows_x,
        const int64_t nb_expert,
        const int     ids_stride,
        const int     nchannels_y,
        const int64_t stride_channel_y,             // q8_1 blocks to next y-channel
        const int64_t stride_sample_y,              // q8_1 blocks to next sample
        const int64_t stride_channel_dst,
        const int64_t stride_sample_dst) {

    // One row per LPR lanes: each lane covers blocks_per_row/LPR blocks and the cross-lane
    // reduction is log2(LPR) rounds instead of 5. With LPR == WARP_SIZE this is the classic
    // one-row-per-warp mapping.
    constexpr int rows_per_warp = WARP_SIZE / LPR;

    const int lane_in_row = threadIdx.x % LPR;
    const int row_in_warp = threadIdx.x / LPR;

    const int row = (blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y) * rows_per_warp + row_in_warp;
    if (row >= nrows_x) return;

    const int expert_slot = blockIdx.y;
    const int sample      = blockIdx.z;
    const int expert      = ids[sample * ids_stride + expert_slot];
    const int channel_y   = expert_slot % nchannels_y;
    if (expert < 0) {
        // negative id: no expert (as on the CPU), its row is zero
        if (threadIdx.x == 0) {
            dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int lane = lane_in_row;
    const int blocks_per_row = ncols_x / QK_TQ4_1S;
    const block_tq4_1s * x_row =
        (const block_tq4_1s *) (USE_TABLE ? (const char *) ((const void * const *) vx)[expert]
                             : (const char *) vx + (int64_t) expert * nb_expert)
        + (int64_t) row * blocks_per_row;
    const block_q8_1 * a_base = vy_q8 + sample * stride_sample_y + (int64_t) channel_y * stride_channel_y;

    float sumf = 0.0f;
    for (int ib = lane; ib < blocks_per_row; ib += LPR) {
        const block_tq4_1s * blk = &x_row[ib];
        const float fd0 = __half2float(blk->d0);
        const float fd1 = __half2float(blk->d1);

        const uint32_t * qs32 = (const uint32_t *)(blk->qs);
        const uint32_t w0 = qs32[0], w1 = qs32[1], w2 = qs32[2], w3 = qs32[3];

        int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
        tq4_cents8_reg(w0, c0_0, c1_0);
        tq4_cents8_reg(w1, c0_1, c1_1);
        tq4_cents8_reg(w2, c0_2, c1_2);
        tq4_cents8_reg(w3, c0_3, c1_3);

        const block_q8_1 * a_blk = &a_base[ib];
        const float d_act = __half2float((__half)a_blk->ds.x);
        const int * a_qs = (const int *)(a_blk->qs);

        const int s0 = ggml_cuda_dp4a(c0_0, a_qs[0], ggml_cuda_dp4a(c1_0, a_qs[1],
                       ggml_cuda_dp4a(c0_1, a_qs[2], ggml_cuda_dp4a(c1_1, a_qs[3], 0))));
        const int s1 = ggml_cuda_dp4a(c0_2, a_qs[4], ggml_cuda_dp4a(c1_2, a_qs[5],
                       ggml_cuda_dp4a(c0_3, a_qs[6], ggml_cuda_dp4a(c1_3, a_qs[7], 0))));

        sumf += d_act * (fd0 * (float)s0 + fd1 * (float)s1);
    }

    sumf *= TQ4_CENTROID_I8_RESCALE;
    #pragma unroll
    for (int offset = LPR / 2; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(0xffffffff, sumf, offset, LPR);
    }

    if (lane == 0) {
        dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = sumf;
    }
}

// TQ3_1S dp4a MoE variant: mul_mat_tq4_1s_dp4a_moe with the 3-bit unpack of
// mul_mat_tq3_1s_dp4a_multi. T: TQ3_1S or TQ3_4S, see tq3_block_at.
template <int LPR, bool USE_TABLE, ggml_type T = GGML_TYPE_TQ3_1S>   // LPR: lanes cooperating on one output row (must divide WARP_SIZE)
static __global__ void mul_mat_tq3_1s_dp4a_moe(
        const void       * __restrict__ vx,
        const block_q8_1 * __restrict__ vy_q8,      // pre-rotated activations (q8_1)
        float            * __restrict__ dst,
        const int32_t    * __restrict__ ids,
        const int     ncols_x,
        const int     nrows_x,
        const int64_t nb_expert,
        const int     ids_stride,
        const int     nchannels_y,
        const int64_t stride_channel_y,             // q8_1 blocks to next y-channel
        const int64_t stride_sample_y,              // q8_1 blocks to next sample
        const int64_t stride_channel_dst,
        const int64_t stride_sample_dst) {

    // One row per LPR lanes: each lane covers blocks_per_row/LPR blocks and the cross-lane
    // reduction is log2(LPR) rounds instead of 5. With LPR == WARP_SIZE this is the classic
    // one-row-per-warp mapping.
    constexpr int rows_per_warp = WARP_SIZE / LPR;

    const int lane_in_row = threadIdx.x % LPR;
    const int row_in_warp = threadIdx.x / LPR;

    const int row = (blockIdx.x * MMVQ_TQ_NWARPS + threadIdx.y) * rows_per_warp + row_in_warp;
    if (row >= nrows_x) return;

    const int expert_slot = blockIdx.y;
    const int sample      = blockIdx.z;
    const int expert      = ids[sample * ids_stride + expert_slot];
    const int channel_y   = expert_slot % nchannels_y;

    const int lane = lane_in_row;
    const int blocks_per_row = ncols_x / QK_TQ3_0;
    const char * x_row =
        (USE_TABLE ? (const char *) ((const void * const *) vx)[expert]
                   : (const char *) vx + (int64_t) expert * nb_expert)
        + (int64_t) row * tq3_row_bytes<T>(blocks_per_row);
    const block_q8_1 * a_base = vy_q8 + sample * stride_sample_y + (int64_t) channel_y * stride_channel_y;

    float sumf = 0.0f;
    for (int ib = lane; ib < blocks_per_row; ib += LPR) {
        float fd0, fd1;
        const uint8_t * qs = tq3_block_at<T>(x_row, ib, fd0, fd1);

        uint32_t g0, g1, g2, g3;
        tq3_groups(qs, g0, g1, g2, g3);

        int c0_0, c1_0, c0_1, c1_1, c0_2, c1_2, c0_3, c1_3;
        tq3_cents8_reg(g0, c0_0, c1_0);
        tq3_cents8_reg(g1, c0_1, c1_1);
        tq3_cents8_reg(g2, c0_2, c1_2);
        tq3_cents8_reg(g3, c0_3, c1_3);

        const block_q8_1 * a_blk = &a_base[ib];
        const float d_act = __half2float((__half)a_blk->ds.x);
        const int * a_qs = (const int *)(a_blk->qs);

        const int s0 = ggml_cuda_dp4a(c0_0, a_qs[0], ggml_cuda_dp4a(c1_0, a_qs[1],
                       ggml_cuda_dp4a(c0_1, a_qs[2], ggml_cuda_dp4a(c1_1, a_qs[3], 0))));
        const int s1 = ggml_cuda_dp4a(c0_2, a_qs[4], ggml_cuda_dp4a(c1_2, a_qs[5],
                       ggml_cuda_dp4a(c0_3, a_qs[6], ggml_cuda_dp4a(c1_3, a_qs[7], 0))));

        sumf += d_act * (fd0 * (float)s0 + fd1 * (float)s1);
    }

    sumf *= TQ3_CENTROID_I8_RESCALE;
    #pragma unroll
    for (int offset = LPR / 2; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(0xffffffff, sumf, offset, LPR);
    }

    if (lane == 0) {
        dst[sample * stride_sample_dst + (int64_t) expert_slot * stride_channel_dst + row] = sumf;
    }
}

// Shared activation pre-rotation (forward block WHT -> q8_1). The MoE gate and up projections
// consume the same normed activation, so without caching the rotation ran once per projection.
// Keyed by tensor identity, data pointer, size and graph-eval epoch; main stream only (a sibling
// stream could otherwise consume the buffer with no cross-stream ordering). Returns a device
// pointer valid for the rest of this graph eval.
static const block_q8_1 * tq_prerotate_q8_1_cached(ggml_backend_cuda_context & ctx,
                                                   const ggml_tensor * src1,
                                                   const float * src1_d,
                                                   int n_act_elements,
                                                   ggml_cuda_pool_alloc<block_q8_1> & fallback) {
    cudaStream_t stream   = ctx.stream();
    const int    n_blocks = n_act_elements / 32;
    const size_t bytes    = (size_t) n_blocks * sizeof(block_q8_1);

    static const bool disabled = getenv("GGML_TQ_ROTCACHE") != nullptr && atoi(getenv("GGML_TQ_ROTCACHE")) == 0;

    auto & rc = ctx.tq_rot_cache;
    const bool cacheable = !disabled && ctx.curr_stream_no == 0 && bytes <= (1u << 20);

    if (cacheable && rc.epoch == ctx.graph_epoch && rc.src1 == src1 && rc.data == src1->data &&
        rc.size == bytes && rc.dev == ctx.device) {
        return (const block_q8_1 *) rc.ptr;
    }

    block_q8_1 * dst = nullptr;
    if (cacheable) {
        if (rc.dev != ctx.device || rc.cap < bytes) {
            // Never free a buffer here: a CUDA graph captured earlier may still replay
            // kernels that point at it (several graphs per context with --n-cpu-moe splits).
            // Retire it and release everything at context teardown instead.
            if (rc.ptr != nullptr) {
                rc.retired.push_back({ rc.ptr, rc.cap, rc.dev });
            }
            // Plain device memory, not pool memory: the pool frees strict LIFO, and this
            // buffer is taken while transient pool allocations sit below it. Growing it
            // inside a graph capture is not portable: HIP on RDNA2 captures in ThreadLocal
            // mode, where the malloc fails and invalidates the capture. It does not happen
            // in practice because each graph runs once uncaptured before it is captured,
            // which sizes the buffer first.
            CUDA_CHECK(ggml_cuda_device_malloc((void **) &rc.ptr, bytes, ctx.device));
            rc.cap = bytes;
            rc.dev = ctx.device;
        }
        dst      = (block_q8_1 *) rc.ptr;
        rc.src1  = src1;
        rc.data  = src1->data;
        rc.epoch = ctx.graph_epoch;
        rc.size  = bytes;
    } else {
        dst = fallback.alloc(n_blocks);
    }

    const int  wpb = 4;
    const dim3 pblock(32, wpb);
    const dim3 pgrid((n_blocks + wpb - 1) / wpb);
    tq_prerotate_q8_1<<<pgrid, pblock, 0, stream>>>(src1_d, dst, n_act_elements);
    return dst;
}

// GGML_TQ_LPR debug knob. Only 2/4/8/16/32 have a kernel instantiation, so any other value
// sizes the grid for one lanes-per-row but launches the 32-lane kernel and leaves rows unwritten.
static int tq_lpr_env() {
    const char * env = getenv("GGML_TQ_LPR");
    if (env == nullptr) {
        return 0;
    }
    const int lpr = atoi(env);
    if (lpr != 2 && lpr != 4 && lpr != 8 && lpr != 16 && lpr != 32) {
        GGML_LOG_WARN("%s: ignoring invalid GGML_TQ_LPR=%s (want 2, 4, 8, 16 or 32)\n", __func__, env);
        return 0;
    }
    return lpr;
}

// Small-batch (decode / light speculative) TQ MoE: single fused, graph-capturable launch.
// Requires contiguous src1 (checked by the caller) so the flat WHT pre-rotation is valid.
void ggml_cuda_mul_mat_id_tq(ggml_backend_cuda_context & ctx,
                             const ggml_tensor * src0,
                             const ggml_tensor * src1,
                             const ggml_tensor * ids,
                             ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ncols_x = ne00;   // hidden size
    const int nrows_x = ne01;   // output features per expert
    GGML_ASSERT(ncols_x % 32 == 0);

    // MUL_MAT_ID layout: dst = [ne0 = nrows_x, ne1 = n_expert_used, ne2 = n_tokens]
    const int n_expert_used = ne1;
    const int n_tokens      = ne2;
    const int nchannels_y   = ne11;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    const float   * src1_d = (const float *)   src1->data;
    const int32_t * ids_d  = (const int32_t *) ids->data;
    float         * dst_d  = (float *)         dst->data;

    const int64_t nb_expert          = src0->nb[2];                              // bytes between experts
    const int     ids_stride         = ids->nb[1] / ggml_type_size(ids->type);
    const int64_t stride_channel_dst = dst->nb[1] / ggml_type_size(dst->type);
    const int64_t stride_sample_dst  = dst->nb[2] / ggml_type_size(dst->type);

    // Per-expert pointer table of the node (ggml_mul_mat_id_set_expert_table): one device address
    // per expert (I64 == pointer), owned by the caller (expert residency). Without one, experts are
    // read from the contiguous src0 stack.
    const ggml_tensor * node_table = ggml_mul_mat_id_get_expert_table(dst);
    const void ** expert_tab = node_table ? (const void **) node_table->data : nullptr;

    const int n_act_elements = ncols_x * nchannels_y * n_tokens;
    const dim3 block(WARP_SIZE, MMVQ_TQ_NWARPS);
    const dim3 grid((nrows_x + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS, n_expert_used, n_tokens);

    // int8 dp4a path or scalar float path, per tq_use_dp4a (matches the non-MoE dispatch in
    // ggml_cuda_mul_mat_tq).
    const bool use_dp4a = tq_use_dp4a(cc, src0->type);

    if (use_dp4a) {
        // Pre-rotate activations to q8_1, contiguous [ncols_x, nchannels_y, n_tokens].
        ggml_cuda_pool_alloc<block_q8_1> q8_buf(ctx.pool(id));
        const block_q8_1 * q8_act = tq_prerotate_q8_1_cached(ctx, src1, src1_d, n_act_elements, q8_buf);
        const int64_t stride_channel_y = ncols_x / 32;                           // q8_1 blocks to next y-channel
        const int64_t stride_sample_y  = (int64_t) nchannels_y * (ncols_x / 32); // q8_1 blocks to next token

        // Pick lanes-per-row so every lane gets a useful number of blocks (>= 4) while keeping
        // the reduction short. GGML_TQ_LPR overrides for experiments.
        const int blocks_per_row_h = ncols_x / 32;
        static const int lpr_env = tq_lpr_env();
        int lpr = lpr_env;
        if (lpr == 0) {
            // 16 measured best on CDNA: 4 reduction rounds instead of 5, while the warp still
            // reads only two contiguous weight regions (smaller LPR scatters reads across more
            // rows and loses more to coalescing than it saves on the reduction). Only measured
            // on AMD, so NVIDIA keeps the previous 32. Never assign more lanes than there are
            // blocks, so no lane sits idle on narrow projections.
            lpr = GGML_CUDA_CC_IS_AMD(cc) ? 16 : 32;
            while (lpr > 2 && blocks_per_row_h < lpr) {   // floor at 2: the switch below has no 1-lane kernel
                lpr /= 2;
            }
        }

        const int rows_per_warp_h = WARP_SIZE / lpr;
        const int rows_per_wg     = MMVQ_TQ_NWARPS * rows_per_warp_h;
        const dim3 grid_l((unsigned) ((nrows_x + rows_per_wg - 1) / rows_per_wg),
                          (unsigned) n_expert_used, (unsigned) n_tokens);

        const void * expert_vx = expert_tab ? (const void *) expert_tab : src0->data;
        #define TQ_MOE_ARGS expert_vx, q8_act, dst_d, ids_d, ncols_x, nrows_x,                   \
            nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,              \
            stride_channel_dst, stride_sample_dst
        #define TQ_LAUNCH_MOE_T(L, TAB) do {                                                     \
            if (src0->type == GGML_TYPE_TQ3_1S) {                                                 \
                mul_mat_tq3_1s_dp4a_moe<L, TAB><<<grid_l, block, 0, stream>>>(TQ_MOE_ARGS);        \
            } else if (src0->type == GGML_TYPE_TQ3_4S) {                                          \
                mul_mat_tq3_1s_dp4a_moe<L, TAB, GGML_TYPE_TQ3_4S>                                  \
                    <<<grid_l, block, 0, stream>>>(TQ_MOE_ARGS);                                   \
            } else {                                                                              \
                mul_mat_tq4_1s_dp4a_moe<L, TAB><<<grid_l, block, 0, stream>>>(TQ_MOE_ARGS);        \
            }                                                                                     \
        } while (0)
        #define TQ_LAUNCH_MOE(L) do {                                                            \
            if (expert_tab) { TQ_LAUNCH_MOE_T(L, true); } else { TQ_LAUNCH_MOE_T(L, false); }    \
        } while (0)

        switch (lpr) {
            case 32: TQ_LAUNCH_MOE(32); break;
            case 16: TQ_LAUNCH_MOE(16); break;
            case  8: TQ_LAUNCH_MOE( 8); break;
            case  4: TQ_LAUNCH_MOE( 4); break;
            case  2: TQ_LAUNCH_MOE( 2); break;
            default: TQ_LAUNCH_MOE(32); break;
        }
        #undef TQ_LAUNCH_MOE
        #undef TQ_LAUNCH_MOE_T
        #undef TQ_MOE_ARGS
    } else {
        // Pre-rotate activations to float (WHT), contiguous [ncols_x, nchannels_y, n_tokens].
        ggml_cuda_pool_alloc<float> act_buf(ctx.pool(id), n_act_elements);
        {
            const int n_blocks = n_act_elements / 32;
            const int wpb = 4;
            const dim3 pblock(32, wpb);
            const dim3 pgrid((n_blocks + wpb - 1) / wpb);
            tq_prerotate_activation<<<pgrid, pblock, 0, stream>>>(src1_d, act_buf.get(), n_act_elements);
        }
        const int64_t stride_channel_y = ncols_x;                                // float elems to next y-channel
        const int64_t stride_sample_y  = (int64_t) nchannels_y * ncols_x;        // float elems to next token
        if (src0->type == GGML_TYPE_TQ3_4S) {
            if (expert_tab) {
                mul_mat_tq3_1s_moe<true, GGML_TYPE_TQ3_4S><<<grid, block, 0, stream>>>(
                    (const void *) expert_tab, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            } else {
                mul_mat_tq3_1s_moe<false, GGML_TYPE_TQ3_4S><<<grid, block, 0, stream>>>(
                    src0->data, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            }
        } else if (src0->type == GGML_TYPE_TQ3_1S) {
            if (expert_tab) {
                mul_mat_tq3_1s_moe<true><<<grid, block, 0, stream>>>(
                    (const void *) expert_tab, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            } else {
                mul_mat_tq3_1s_moe<false><<<grid, block, 0, stream>>>(
                    src0->data, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            }
        } else {
            if (expert_tab) {
                mul_mat_tq4_1s_scalar_moe<true><<<grid, block, 0, stream>>>(
                    (const void *) expert_tab, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            } else {
                mul_mat_tq4_1s_scalar_moe<false><<<grid, block, 0, stream>>>(
                    src0->data, act_buf.get(), dst_d, ids_d, ncols_x, nrows_x,
                    nb_expert, ids_stride, nchannels_y, stride_channel_y, stride_sample_y,
                    stride_channel_dst, stride_sample_dst);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_tq(ggml_backend_cuda_context & ctx,
                           const ggml_tensor * src0,
                           const ggml_tensor * src1,
                           ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int ncols_x   = src0->ne[0];
    const int nrows_x   = src0->ne[1];
    const int ncols_dst = ggml_nrows(src1);   // every src1 row: the caller passes contiguous src1/dst and a 2D weight
    GGML_ASSERT(ncols_x % 32 == 0);
    // TQ3_4S has kernels for the decode widths only (the caller sends ncols_dst <= MMVQ_MAX_BATCH_SIZE).
    GGML_ASSERT(src0->type != GGML_TYPE_TQ3_4S || (ncols_x % 128 == 0 && ncols_dst <= 8));

    const void  * src0_d = src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int n_total_elements = ncols_x * ncols_dst;
    // int8 dp4a path or scalar float path, per tq_use_dp4a. Above 8 columns the dp4a branch has
    // TQ4_1S kernels only, so TQ3_1S stays on the scalar path there (the caller only sends
    // ncols_dst <= MMVQ_MAX_BATCH_SIZE today).
    const bool use_dp4a = tq_use_dp4a(cc, src0->type) && (ncols_dst <= 8 || src0->type == GGML_TYPE_TQ4_1S);

    if (use_dp4a) {
        // int8 dp4a path: TQ4_1S, and TQ3_1S on HIP
        const int n_total_blocks = n_total_elements / 32;
        ggml_cuda_pool_alloc<block_q8_1> q8_1_buf(ctx.pool(id), n_total_blocks);

        // Phase 1: Pre-rotate all tokens → q8_1
        {
            const int wpb = 4;
            const dim3 block(32, wpb);
            const dim3 grid((n_total_blocks + wpb - 1) / wpb);
            tq_prerotate_q8_1<<<grid, block, 0, stream>>>(src1_d, q8_1_buf.get(), n_total_elements);
        }

        // Phase 2: dispatch based on ncols_dst
        const int stride_col_y   = ncols_x / 32;  // q8_1 blocks per column
        const int stride_col_dst = nrows_x;

        #define TQ_LAUNCH_DENSE_DP4A(N) do {                                                           \
            if (src0->type == GGML_TYPE_TQ3_1S) {                                                      \
                launch_tq3_1s_dp4a_multi<N>(src0_d, q8_1_buf.get(), dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream);              \
            } else if (src0->type == GGML_TYPE_TQ3_4S) {                                               \
                launch_tq3_1s_dp4a_multi<N, GGML_TYPE_TQ3_4S>(src0_d, q8_1_buf.get(), dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); \
            } else {                                                                                   \
                launch_tq4_1s_multi<N>(src0_d, q8_1_buf.get(), dst_d, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream);                   \
            }                                                                                          \
        } while (0)
        if (ncols_dst <= 8) {
            switch (ncols_dst) {
                case 1: TQ_LAUNCH_DENSE_DP4A(1); break;
                case 2: TQ_LAUNCH_DENSE_DP4A(2); break;
                case 3: TQ_LAUNCH_DENSE_DP4A(3); break;
                case 4: TQ_LAUNCH_DENSE_DP4A(4); break;
                case 5: TQ_LAUNCH_DENSE_DP4A(5); break;
                case 6: TQ_LAUNCH_DENSE_DP4A(6); break;
                case 7: TQ_LAUNCH_DENSE_DP4A(7); break;
                case 8: TQ_LAUNCH_DENSE_DP4A(8); break;
            }
            #undef TQ_LAUNCH_DENSE_DP4A
        } else {
#if defined(GGML_CUDA_USE_WMMA)
            if (fp16_mma_hardware_available(cc)) {
                // Large prefill: Fused Tensor Core (WMMA) path
                ggml_cuda_pool_alloc<float> act_buf(ctx.pool(id), n_total_elements);
                {
                    const int n_total_blocks = n_total_elements / 32;
                    const int wpb = 4;
                    const dim3 block(32, wpb);
                    const dim3 grid((n_total_blocks + wpb - 1) / wpb);
                    tq_prerotate_activation<<<grid, block, 0, stream>>>(src1_d, act_buf.get(), n_total_elements);
                }
                launch_tq4_1s_wmma(src0_d, act_buf.get(), dst_d, ncols_x, nrows_x, ncols_dst, ncols_x, nrows_x, stream);
            } else
#endif
            {
                for (int j = 0; j < ncols_dst; j += 8) {
                    const int batch = min(8, ncols_dst - j);
                    const block_q8_1 * q8_j = q8_1_buf.get() + j * stride_col_y;
                    float * dst_j = dst_d + j * nrows_x;
                    switch (batch) {
                        case 1: launch_tq4_1s_multi<1>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 2: launch_tq4_1s_multi<2>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 3: launch_tq4_1s_multi<3>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 4: launch_tq4_1s_multi<4>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 5: launch_tq4_1s_multi<5>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 6: launch_tq4_1s_multi<6>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 7: launch_tq4_1s_multi<7>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                        case 8: launch_tq4_1s_multi<8>(src0_d, q8_j, dst_j, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); break;
                    }
                }
            }
        }
    } else {
        // Scalar float path, where tq_use_dp4a returns false.
        // float, not half: see the comment on tq_prerotate_activation for why.
        ggml_cuda_pool_alloc<float> act_buf(ctx.pool(id), n_total_elements);

        {
            const int n_total_blocks = n_total_elements / 32;
            const int wpb = 4;
            const dim3 block(32, wpb);
            const dim3 grid((n_total_blocks + wpb - 1) / wpb);
            tq_prerotate_activation<<<grid, block, 0, stream>>>(src1_d, act_buf.get(), n_total_elements);
        }

        const int stride_col_y   = ncols_x;  // float elements per column
        const int stride_col_dst = nrows_x;
        const bool is_tq4 = (src0->type == GGML_TYPE_TQ4_1S);

        // Macro to dispatch to the right kernel based on quant type
        #define LAUNCH_SCALAR(N, src0_ptr, act_ptr, dst_ptr) \
            if (is_tq4) { launch_tq4_1s_scalar_multi<N>(src0_ptr, act_ptr, dst_ptr, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); } \
            else if (src0->type == GGML_TYPE_TQ3_4S) { launch_tq3_1s_multi<N, GGML_TYPE_TQ3_4S>(src0_ptr, act_ptr, dst_ptr, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); } \
            else        { launch_tq3_1s_multi<N>(src0_ptr, act_ptr, dst_ptr, ncols_x, nrows_x, stride_col_y, stride_col_dst, stream); }

        if (ncols_dst <= 8) {
            switch (ncols_dst) {
                case 1: LAUNCH_SCALAR(1, src0_d, act_buf.get(), dst_d); break;
                case 2: LAUNCH_SCALAR(2, src0_d, act_buf.get(), dst_d); break;
                case 3: LAUNCH_SCALAR(3, src0_d, act_buf.get(), dst_d); break;
                case 4: LAUNCH_SCALAR(4, src0_d, act_buf.get(), dst_d); break;
                case 5: LAUNCH_SCALAR(5, src0_d, act_buf.get(), dst_d); break;
                case 6: LAUNCH_SCALAR(6, src0_d, act_buf.get(), dst_d); break;
                case 7: LAUNCH_SCALAR(7, src0_d, act_buf.get(), dst_d); break;
                case 8: LAUNCH_SCALAR(8, src0_d, act_buf.get(), dst_d); break;
            }
        } else {
#if defined(GGML_CUDA_USE_WMMA)
            if (fp16_mma_hardware_available(cc)) {
                // Large prefill: Fused Tensor Core (WMMA) path
                if (is_tq4) {
                    launch_tq4_1s_wmma(src0_d, act_buf.get(), dst_d, ncols_x, nrows_x, ncols_dst, ncols_x, nrows_x, stream);
                } else {
                    launch_tq3_1s_wmma(src0_d, act_buf.get(), dst_d, ncols_x, nrows_x, ncols_dst, ncols_x, nrows_x, stream);
                }
            } else
#endif
            {
                for (int j = 0; j < ncols_dst; j += 8) {
                    const int batch = min(8, ncols_dst - j);
                    const float * act_j = act_buf.get() + j * ncols_x;
                    float * dst_j = dst_d + j * nrows_x;
                    switch (batch) {
                        case 1: LAUNCH_SCALAR(1, src0_d, act_j, dst_j); break;
                        case 2: LAUNCH_SCALAR(2, src0_d, act_j, dst_j); break;
                        case 3: LAUNCH_SCALAR(3, src0_d, act_j, dst_j); break;
                        case 4: LAUNCH_SCALAR(4, src0_d, act_j, dst_j); break;
                        case 5: LAUNCH_SCALAR(5, src0_d, act_j, dst_j); break;
                        case 6: LAUNCH_SCALAR(6, src0_d, act_j, dst_j); break;
                        case 7: LAUNCH_SCALAR(7, src0_d, act_j, dst_j); break;
                        case 8: LAUNCH_SCALAR(8, src0_d, act_j, dst_j); break;
                    }
                }
            }
        }
        #undef LAUNCH_SCALAR
    }
}


// ============================================================================
// Large prefill: runtime TQ4_1S → q8_0 scratch + q8_0→fp16 dequant + cuBLAS
// Gets tensor core throughput without permanent 1.7× VRAM cost.
// ============================================================================

void ggml_cuda_mul_mat_tq4_1s_cublas(ggml_backend_cuda_context & ctx,
                                      const ggml_tensor * src0,
                                      const ggml_tensor * src1,
                                      ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_TQ4_1S);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];  // K (hidden dim)
    const int64_t ne01 = src0->ne[1];  // M (rows = output features)
    const int64_t ne10 = src1->ne[0];  // K
    const int64_t ne11 = ggml_nrows(src1);  // N: every src1 row (contiguous src1/dst, 2D weight; see the caller)
    GGML_ASSERT(ne00 == ne10);

    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();

    const int64_t n_elements = ne00 * ne01;

    // Step 1: TQ4_1S → fp16 via warp-cooperative dequant (WHT in-warp)
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(id), n_elements);
    {
        const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_TQ4_1S);
        GGML_ASSERT(to_fp16 != nullptr);
        to_fp16((const char *)src0->data, src0_f16.get(), n_elements, stream);
    }

    // Step 2: src1 f32 → fp16
    ggml_cuda_pool_alloc<half> src1_f16(ctx.pool(id), ne10 * ne11);
    {
        const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        GGML_ASSERT(to_fp16 != nullptr);
        to_fp16((const char *)src1->data, src1_f16.get(), ne10 * ne11, stream);
    }

    // Step 3: cuBLAS fp16 GEMM with fp32 compute (tensor cores)
    // dst[M×N] = src0[M×K]^T × src1[K×N]
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const int64_t ldc = dst->ne[0];  // M

    // HEAD's cublas_handle() is per (device, stream) and already bound to ctx.stream()
    CUBLAS_CHECK(
        cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne00,
                &alpha, src0_f16.get(), CUDA_R_16F, ne00,
                        src1_f16.get(), CUDA_R_16F, ne10,
                &beta,  (float *)dst->data, CUDA_R_32F, ldc,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Phase 2: native MFMA-i8 MMQ prefill for TQ4_1S (gfx90a). The block-local turbo WHT cancels on
// the activation side, so we pre-rotate src1 (forward WHT via tq_prerotate_activation) into a
// pooled f32 scratch and run the stock MMQ with the TQ4_1S int8-centroid load_tiles (the weight
// stays as rotated-domain centroids). Env-gated by GGML_TQ_MMQ. src1/dst assumed contiguous f32
// with ne10 % QK_TQ4_1S == 0 (checked by the caller's tq_fast_path_ok).
static void ggml_cuda_mul_mat_tq_mmq_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int64_t n_act    = ggml_nelements(src1);   // contiguous f32
    const int64_t n_blocks = n_act / 32;             // 32-elem WHT blocks along ne0

    ggml_cuda_pool_alloc<float> act_buf(ctx.pool(), n_act);

    const dim3 block(32, MMVQ_TQ_NWARPS);
    const dim3 grid((n_blocks + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    tq_prerotate_activation<<<grid, block, 0, stream>>>((const float *) src1->data, act_buf.get(), (int) n_act);

    // Shallow tensor over the rotated activation (same shape/strides, still contiguous f32).
    ggml_tensor src1_rot = *src1;
    src1_rot.data = act_buf.get();

    ggml_cuda_mul_mat_q(ctx, src0, &src1_rot, nullptr, dst, false);
}

void ggml_cuda_mul_mat_tq4_1s_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_mul_mat_tq_mmq_impl(ctx, src0, src1, dst);
}

// TQ3_1S uses the same 32-element block-local WHT (tq3_0_rht_forward) and the same
// sign pattern as TQ4_1S, so the activation pre-rotation is identical; only the
// int8-centroid load_tiles differ, and those are selected from src0->type.
void ggml_cuda_mul_mat_tq3_1s_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cuda_mul_mat_tq_mmq_impl(ctx, src0, src1, dst);
}

// Phase 2 (MoE): native MFMA-i8 MMQ prefill for TQ4_1S experts (gfx90a). Same trick as the dense
// wrapper above -- the block-local turbo WHT is per-hidden-vector and identical across experts, so
// we pre-rotate the whole activation once, then let the stock MMQ_ID (ggml_cuda_mul_mat_q with ids)
// gather per-expert against the rotated-domain TQ4_1S centroids. This replaces the 2x-slower
// dequant-to-f16 cuBLAS fallback for native (GGML_TQ_NATIVE) MoE, so experts can stay at native
// 5bpw (avoiding the ~1.7x-VRAM Q8_0 load-time conversion) without the prefill penalty. Env-gated
// by GGML_TQ_MMQ. src1 assumed contiguous f32 with ne10 % QK_TQ4_1S == 0.
// The TQ types share the MoE MMQ path: the block-local turbo WHT is cancelled on the
// activation side, so the pre-rotation is identical for TQ3_1S and TQ4_1S and only
// the int8-centroid load_tiles differ (selected from src0->type).
static void ggml_cuda_mul_mat_id_tq_mmq_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                             const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int64_t n_act    = ggml_nelements(src1);   // contiguous f32
    const int64_t n_blocks = n_act / 32;             // 32-elem WHT blocks along ne0

    ggml_cuda_pool_alloc<float> act_buf(ctx.pool(), n_act);

    const dim3 block(32, MMVQ_TQ_NWARPS);
    const dim3 grid((n_blocks + MMVQ_TQ_NWARPS - 1) / MMVQ_TQ_NWARPS);
    tq_prerotate_activation<<<grid, block, 0, stream>>>((const float *) src1->data, act_buf.get(), (int) n_act);

    // Shallow tensor over the rotated activation (same shape/strides, still contiguous f32).
    ggml_tensor src1_rot = *src1;
    src1_rot.data = act_buf.get();

    ggml_cuda_mul_mat_q(ctx, src0, &src1_rot, ids, dst, false);
}

void ggml_cuda_mul_mat_id_tq4_1s_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                     const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_id_tq_mmq_impl(ctx, src0, src1, ids, dst);
}

void ggml_cuda_mul_mat_id_tq3_1s_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                     const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_id_tq_mmq_impl(ctx, src0, src1, ids, dst);
}
