// PTQ1_0 mat-vec inner loop on a planar-transposed Q8_1 activation layout.
//
// Why: the stock mmvq path hands each thread one 128-weight PTQ1_0 block and
// walks the activations as 32 scattered 4-byte loads per column out of
// 36-byte block_q8_1 structs. The weight decode is shared across columns but
// the activation traffic is not, so every extra column costs a full pass
// (measured 2.2x at 2 columns, 3.3x at 3 on an RTX 3060). Here the activations
// are stored so that the 128 quants a thread needs are 8 aligned 16-byte
// pieces, one per plane, and the 4 (d, s) scales are one more 16-byte piece.
// Adjacent threads read adjacent 16-byte pieces of the same plane, so a warp
// load touches 4 cache lines instead of 32, and a thread reuses each piece
// for every row it owns. GGML_CUDA_BATCH_INVARIANT=1 keeps the older
// warp-reduce epilogue so a column verified in a 2-4 wide MTP batch matches
// the same column decoded alone. The faster four-accumulator epilogue is the
// default; it can flip a late near-tie (5080: "coastal waters" vs "coastal areas").
//
// PT layout, per activation column (all sizes for the padded row length):
//   plane t (t = 0..7):   nblk * 16 bytes, byte b of block kb is the quant of
//                         element kb*128 + t*16 + b
//   plane 8:              nblk * 16 bytes, block kb holds 4 half2 (d, s), one
//                         per 32-element sub-block
// Column stride is 9 * nblk * 16 = padded_row * 9/8 bytes, exactly the
// block_q8_1 stride (padded_row/32 blocks of 36 bytes), so every stride the
// mmvq launcher computes in block_q8_1 units stays valid.
#pragma once

#include "common.cuh"
#include "l2-hint.cuh"
#include "mma.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <type_traits>

#define PTQ1_0_PT_PLANES 9

// dedicated 2D kernel geometry, see mul_mat_vec_ptq1_0_pt below
#define PTQ1_0_PT_THREADS      128
#define PTQ1_0_PT_MAX_ROWS     16
#define PTQ1_0_PT_MAX_COLS     8    // equals MMVQ_MAX_BATCH_SIZE, checked in mmvq.cu
#define PTQ1_0_PT_SMEM_FLOATS  4096 // 16 KiB target when choosing rows per CTA; the launch may request more for one item

// L2 prefetch of the next mat-vec's weights by the last CTAs of the running kernel (see mul_mat_vec_ptq1_0_pt and
// ggml_cuda_l2_hint_for_node): percent of the next tensor and upper bound in bytes. One CTA per SM prefetches.
// Ada (cc 8.9) only: 8 MiB costs nothing on an RTX 4070 (36 MiB L2, measured). Turing (RTX 2060 SUPER) and
// Hopper (H200) measured neutral, so other GPUs do not prefetch.
#define PTQ1_0_L2_PREFETCH_PCT       50
#define PTQ1_0_L2_PREFETCH_BYTES_ADA (8u << 20)

// the PT path is CUDA only; HIP keeps the block_q8_1 layout and the old vec_dot
static constexpr __host__ __device__ bool ptq1_0_pt_enabled() {
#if defined(GGML_USE_HIP)
    return false;
#else
    return true;
#endif
}

// rows of the weight matrix one thread handles per K block: more rows reuse
// each activation piece more often, fewer rows keep the register count down
static constexpr __host__ __device__ int ptq1_0_pt_rows_per_block(const int ncols_dst) {
    return ncols_dst == 1 ? 1 : 2;
}

// number of 128-element blocks in a row padded to MATRIX_ROW_PADDING
static __host__ __device__ __forceinline__ int ptq1_0_pt_nblk(const int ncols_x) {
    return ((ncols_x + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * (MATRIX_ROW_PADDING / QK_PTQ1_0);
}

static __device__ __forceinline__ int int4_at(const int4 & v, const int k) {
    switch (k & 3) {
        case 0:  return v.x;
        case 1:  return v.y;
        case 2:  return v.z;
        default: return v.w;
    }
}

// one base-3 digit step on four bytes held as two 16-bit-lane words:
// returns the raw digits (0, 1, 2) as four unsigned bytes, advances the remainders.
// The digit bias is not applied here: the dot product uses the digits as-is with a mixed-sign
// dp4a and subtracts the exact integer activation sum of the 32-block once (see ptq1_0_pt_block_dot),
// which is the same integer as the biased sum, two ALU ops per 4 weights cheaper.
static __device__ __forceinline__ uint32_t ptq1_0_trit_step(uint32_t & vlo, uint32_t & vhi) {
    const uint32_t wlo = vlo * 3;
    const uint32_t whi = vhi * 3;
    vlo = wlo & 0x00FF00FF;
    vhi = whi & 0x00FF00FF;
    return __byte_perm(wlo, whi, 0x7531);
}

// digit t (0..4 in order) of the four bytes. sm_86 takes it from the unchanged lanes as F(t+1) - 3 F(t) with
// F(t) = floor(q * 3^t / 256), kept in f: one operation less per digit, same value
static __device__ __forceinline__ uint32_t ptq1_0_trit_at(uint32_t & vlo, uint32_t & vhi, uint32_t & f, const int t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
    const uint32_t fn = __byte_perm(vlo * pow3[t], vhi * pow3[t], 0x7531);
    const uint32_t q  = fn - 3*f;
    f = fn;
    return q;
#else
    GGML_UNUSED(f);
    GGML_UNUSED(t);
    return ptq1_0_trit_step(vlo, vhi);
#endif
}

// Dot products of nrows PTQ1_0 blocks with the same block index of ncols
// activation columns. bq[i] points at the weight block of row i, ycol[j] at
// the PT column base of column j, kbx is the block index along K.
//
// The integer sum of each 32-element sub-block k is folded into the fp32
// accumulator as soon as the sub-block is complete, in the order k = 0..3,
// which is the expression acc = sum_k d8_k * sumi_k of the block_q8_1 kernel.
// sumi_k is accumulated from the raw digits {0,1,2} and corrected by the exact
// integer activation sum stored in the layout: sum((q-1)*a) = sum(q*a) - sum(a),
// exact in int32, so the result is bit-identical to the biased-weight form.
template <int ncols, int nrows>
static __device__ __forceinline__ void ptq1_0_pt_block_dot(
        const block_ptq1_0 * const (&bq)[nrows],
        const char * const (&ycol)[ncols],
        const int kbx, const int nblk,
        float (&result)[ncols][nrows]) {
    int4 dsraw[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        dsraw[j] = *((const int4 *) ycol[j] + 8*nblk + kbx);
    }

    int   sumi[ncols][nrows];
    float acc[ncols][nrows];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            sumi[j][i] = 0;
            acc[j][i]  = 0.0f;
        }
    }

    auto fold = [&](const int k) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const half2 ds   = ((const half2 *) &dsraw[j])[k];
            const float d8   = __low2float(ds);
            const int   isum = __half_as_short(__high2half(ds)); // exact sum of the 32 quantized activations
#pragma unroll
            for (int i = 0; i < nrows; ++i) {
                acc[j][i] = __fmaf_rn(d8, (float) (sumi[j][i] - isum), acc[j][i]); // one FFMA in every instantiation
                sumi[j][i] = 0;
            }
        }
    };

    // qs[0..15]: four groups of four bytes, five trits each: element 16*t + 4*g + b,
    // plane t holds words 4*t .. 4*t+3
    uint32_t vlo[nrows][4];
    uint32_t vhi[nrows][4];
    uint32_t vf[nrows][4];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t packed = get_int_b4(bq[i]->qs, g);
            vlo[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi[i][g] = __byte_perm(packed, 0, 0x4342);
            vf[i][g]  = 0;
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        int4 u[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            u[j] = *((const int4 *) ycol[j] + t*nblk + kbx);
        }
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t q = ptq1_0_trit_at(vlo[i][g], vhi[i][g], vf[i][g], t);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u[j], g), sumi[j][i]);
                }
            }
        }
        if (t == 1) {
            fold(0); // elements 0..31 done
        }
        if (t == 3) {
            fold(1); // elements 32..63 done
        }
    }

    // qs[16..23]: two groups of four bytes, five trits each: element 80 + 8*t + 4*g + b,
    // words 20..29 live in planes 5, 6 and the lower half of 7
    uint32_t vlo2[nrows][2];
    uint32_t vhi2[nrows][2];
    uint32_t vf2[nrows][2];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t packed = get_int_b4(bq[i]->qs + 16, g);
            vlo2[i][g] = __byte_perm(packed, 0, 0x4140);
            vhi2[i][g] = __byte_perm(packed, 0, 0x4342);
            vf2[i][g]  = 0;
        }
    }
    int4 u2[ncols];
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        if (t % 2 == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u2[j] = *((const int4 *) ycol[j] + (5 + t/2)*nblk + kbx);
            }
        }
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t q = ptq1_0_trit_at(vlo2[i][g], vhi2[i][g], vf2[i][g], t);
                const int w = 20 + 2*t + g; // word index within the 128-element block
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], w & 3), sumi[j][i]);
                }
            }
        }
        if (t == 1) {
            fold(2); // elements 64..95 done (words 16..23)
        }
    }

    // qh: two bytes, four trits each, interleaved: element 120 + 2*t + h -> words 30, 31,
    // the upper half of plane 7 that u2 still holds
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        uint32_t v = (uint32_t) bq[i]->qh[0] | ((uint32_t) bq[i]->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3;
            v                 = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3;
            v                 = w1 & 0x00FF00FF;
            const uint32_t q = __byte_perm(w0, w1, 0x7531);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sumi[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], 2 + t/2), sumi[j][i]);
            }
        }
    }
    fold(3); // elements 96..127 done

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            result[j][i] = __fmul_rn((float) bq[i]->d, acc[j][i]);
        }
    }
}

// Fused gate+up helper: at nrows == 2 and ncols >= 2, pack the two up rows and two gate rows
// into one 4-row dot product so activation planes load once across all four blocks without spilling.
template <int ncols, int nrows>
static __device__ __forceinline__ void ptq1_0_pt_block_dot_gate(
        const block_ptq1_0 * const (&bq)[nrows],
        const block_ptq1_0 * const (&bg)[nrows],
        const char * const (&ycol)[ncols],
        const int kbx, const int nblk,
        float (&dots)[ncols][nrows],
        float (&dots_gate)[ncols][nrows]) {
    if constexpr (nrows == 2 && ncols >= 2) {
        const block_ptq1_0 * bqg[4] = { bq[0], bq[1], bg[0], bg[1] };
        float both[ncols][4];
        ptq1_0_pt_block_dot<ncols, 4>(bqg, ycol, kbx, nblk, both);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            dots[j][0]      = both[j][0];
            dots[j][1]      = both[j][1];
            dots_gate[j][0] = both[j][2];
            dots_gate[j][1] = both[j][3];
        }
        return;
    }
    ptq1_0_pt_block_dot<ncols, nrows>(bq, ycol, kbx, nblk, dots);
    ptq1_0_pt_block_dot<ncols, nrows>(bg, ycol, kbx, nblk, dots_gate);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int ROWS>
static __device__ __forceinline__ void ptq1_0_ks_block_dot(
        const uint32_t (&w)[ROWS][7], const int (&ua)[36], float (&dd)[ROWS], float (&aa)[ROWS]);

// The SM86 one-column path uses the same dot product as KS with planar Q8 activations.
template <>
__device__ __forceinline__ void ptq1_0_pt_block_dot<1, 1>(
        const block_ptq1_0 * const (&bq)[1], const char * const (&ycol)[1],
        const int kbx, const int nblk, float (&result)[1][1]) {
    uint32_t w[1][7];
    int ua[36];
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        w[0][k] = get_int_b4(bq[0], k);
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int4 v = ((const int4 *) ycol[0])[k*nblk + kbx];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            ua[4*k + a] = int4_at(v, a);
        }
    }
    float d[1], acc[1];
    ptq1_0_ks_block_dot(w, ua, d, acc);
    result[0][0] = __fmul_rn(d[0], acc[0]);
}
#endif

// ---------------------------------------------------------------------------
// Dedicated PTQ1_0 mat-vec for plain 2D MUL_MAT (no batch dims, no expert ids).
//
// The generic mmvq kernel gives every thread of a 128-thread block one
// 128-weight K block of the same row, so a K = 5120 projection (40 blocks per
// row) keeps 40 of 128 threads busy and K = 17408 (136 blocks) keeps 53%. Here
// the work items are (row group, K block) pairs of `rows_per_cta` rows
// flattened into one index space, with rows_per_cta chosen on the host so that
// the items fill whole 128-thread iterations where possible. A thread handles
// ROWS adjacent rows per item so that each activation piece it loads serves
// ROWS rows. Each thread writes one fp32 partial per (row, column, K block) to
// shared memory and one warp per (row, column) sums them in a fixed order
// (lane-strided sequential, then a butterfly). That order depends only on the
// weight shape, so the result for a column is the same bits for every column
// count.
// ---------------------------------------------------------------------------

// rows_per_cta: fill whole 128-thread iterations where possible, within the shared memory budget
static __host__ int ptq1_0_pt_rows_per_cta(const int blocks_per_row, const int ncols_dst, const int nrows_x, const int rows_per_item,
        const bool has_gate, const int cc) {
    // sm_86, 2 and 3 columns: measured on an RTX A4000 with K = 5120, 6144 and 17408 (40, 48 and 136 blocks)
    if (cc == GGML_CUDA_CC_AMPERE_GA10X && ncols_dst > 1 && ncols_dst < GGML_CUDA_MMA_VEC_MIN_COLS && blocks_per_row >= 32) {
        const int rows = 12;
        if (ncols_dst * rows * (blocks_per_row + 1) * (has_gate ? 2 : 1) <= 2*PTQ1_0_PT_SMEM_FLOATS) {
            return rows;
        }
    }
    int rmax = PTQ1_0_PT_SMEM_FLOATS / (ncols_dst * (blocks_per_row + 1));
    rmax = rmax < rows_per_item ? rows_per_item : (rmax > PTQ1_0_PT_MAX_ROWS ? PTQ1_0_PT_MAX_ROWS : rmax);
    rmax -= rmax % rows_per_item;
    int best = rows_per_item;
    double best_util = 0.0;
    for (int r = rows_per_item; r <= rmax; r += rows_per_item) {
        const int items = (r / rows_per_item) * blocks_per_row;
        const int iters = (items + PTQ1_0_PT_THREADS - 1) / PTQ1_0_PT_THREADS;
        const double util = (double) items / (double) (iters * PTQ1_0_PT_THREADS);
        if (util > best_util + 1e-9) {
            best_util = util;
            best = r;
        }
        if (util > 0.999) {
            break;
        }
    }
    GGML_UNUSED(nrows_x);
    return best;
}

#ifndef PTQ1_0_PT_MINB_34
#define PTQ1_0_PT_MINB_34 3
#endif
#ifndef PTQ1_0_PT_ROWS_1
#define PTQ1_0_PT_ROWS_1 1
#endif
#ifndef PTQ1_0_PT_ROWS_34
#define PTQ1_0_PT_ROWS_34 4
#endif

// Same row-per-item rule the launcher instantiates.
static constexpr __host__ __device__ int ptq1_0_pt_rows_per_item(const int ncols_dst) {
    return ncols_dst <= 2 ? 4 : (ncols_dst <= 4 ? PTQ1_0_PT_ROWS_34 : 2);
}

static __host__ int ptq1_0_pt_rows_per_item_for_cc(const int ncols_dst, const int cc, const bool has_gate) {
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == 860) {
        if (ncols_dst == 1) {
            return PTQ1_0_PT_ROWS_1;
        }
        // measured on an RTX A4000: two weight streams per item (gate and up) are faster with two rows each
        if (ncols_dst < GGML_CUDA_MMA_VEC_MIN_COLS) {
            return has_gate || ncols_dst == 2 ? 2 : 4;
        }
    }
    // Fused gate/up benefits from two rows on sm_61; standalone projections use four.
    if (has_gate && ncols_dst == 2 && cc == GGML_CUDA_CC_DP4A) {
        return 2;
    }
    return ptq1_0_pt_rows_per_item(ncols_dst);
}

// Bytes the launch requests: one fp32 partial per (column, row, K block + 1 pad) for the CTA,
// twice that with gate fusion. The +1 is the odd stride the epilogue uses to avoid bank conflicts.
// Guard and launcher both call this so a shape that would exceed smpb falls back to the generic kernel.
static __host__ size_t ptq1_0_pt_smem_bytes(const int blocks_per_row, const int ncols_dst, const int nrows_x,
        const int rows_per_item, const bool has_gate, const int cc) {
    const int rows_per_cta = ptq1_0_pt_rows_per_cta(blocks_per_row, ncols_dst, nrows_x, rows_per_item, has_gate, cc);
    return (size_t) ncols_dst * rows_per_cta * (blocks_per_row + 1) * sizeof(float) * (has_gate ? 2 : 1);
}

#ifndef GGML_USE_HIP
// bias, gate and GLU of output i after the row sums
template <bool has_fusion, bool has_gate>
static __device__ __forceinline__ float ptq1_0_pt_finish(
        const ggml_cuda_mm_fusion_args_device & fusion, float result, float gate_value, const int64_t i) {
    if constexpr (has_fusion) {
        if (fusion.x_bias) {
            result += ((const float *) fusion.x_bias)[i];
        }
        if constexpr (has_gate) {
            if (fusion.gate_bias) {
                gate_value += ((const float *) fusion.gate_bias)[i];
            }
            switch (fusion.glu_op) {
                case GGML_GLU_OP_SWIGLU:       return result * ggml_cuda_op_silu_single(gate_value);
                case GGML_GLU_OP_GEGLU:        return result * ggml_cuda_op_gelu_single(gate_value);
                case GGML_GLU_OP_SWIGLU_OAI:   return ggml_cuda_op_swiglu_oai_single(gate_value, result);
                case GGML_GLU_OP_SWIGLU_CLAMP: return ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                default:                       return result * gate_value;
            }
        }
    }
    GGML_UNUSED(gate_value);
    return result;
}

template <int ncols, int ROWS, bool has_fusion, bool has_gate>
__launch_bounds__(PTQ1_0_PT_THREADS, (ncols <= 2 ? 4 : (ncols <= 4 ? (has_gate && ROWS == 2 ? 2 : PTQ1_0_PT_MINB_34) : 2)))
static __global__ void mul_mat_vec_ptq1_0_pt(
        const void * vx_, const void * vy_, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int rows_per_cta, const uint3 bpr_fd, const uint3 rpc_fd, const bool invariant,
        const char * pf_ptr, const int pf_lines_per_cta, const int pf_ctas) {
    // GGML_CUDA_RESTRICT stays off the formal parameters: cudafe's host stub drops __restrict
    // from the explicit specialization and MSVC/GCC then reject it (C2912 / "does not match
    // any template declaration") when compiling sm_90/sm_120. Same pattern as mul_mat_vec_q.
    const void * GGML_CUDA_RESTRICT vx = vx_;
    const void * GGML_CUDA_RESTRICT vy = vy_;
    float      * GGML_CUDA_RESTRICT dst = dst_;
    // launched through ggml_cuda_kernel_launch, which opts into PDL on Hopper and newer: wait for the kernel
    // that wrote vy (the q8_1 activation quantization) before reading it
    ggml_cuda_pdl_sync();
    extern __shared__ float partials[];        // [ncols][rows_per_cta][bprp], then partials_gate
    const int bpr  = ncols_x / QK_PTQ1_0;      // K blocks per row
    const int bprp = bpr + 1;                  // partials row stride: odd, so the per-pair epilogue reads are bank-conflict-free
    [[maybe_unused]] float * partials_gate = partials + ncols*rows_per_cta*bprp;

    const int nblk = ptq1_0_pt_nblk(ncols_x);  // plane stride of the PT layout
    const int row0 = rows_per_cta * blockIdx.x;
    const int tid  = threadIdx.x;

    // rows this CTA really owns (the last CTA may be short); clamped item rows read the last real row
    const int n_rows_cta = min(rows_per_cta, nrows_x - row0);

    const char * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = (const char *) ((const block_q8_1 *) vy + j*stride_col_y);
    }

    const int n_items = (rows_per_cta / ROWS) * bpr;
    for (int idx = tid; idx < n_items; idx += PTQ1_0_PT_THREADS) {
        const int rg  = fastdiv((uint32_t) idx, bpr_fd); // row group within the CTA
        const int kbx = idx - rg*bpr;

        const block_ptq1_0 * bq[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            int r = rg*ROWS + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1; // clamp the tail, that result is not written
            bq[i] = (const block_ptq1_0 *) vx + (int64_t) (row0 + r)*stride_row_x + kbx;
        }
        float dots[ncols][ROWS];
        if constexpr (has_gate) {
            const block_ptq1_0 * bg[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                int r = rg*ROWS + i;
                r = r < n_rows_cta ? r : n_rows_cta - 1;
                bg[i] = (const block_ptq1_0 *) fusion.gate + (int64_t) (row0 + r)*stride_row_x + kbx;
            }
            float dots_gate[ncols][ROWS];
            ptq1_0_pt_block_dot_gate<ncols, ROWS>(bq, bg, ycol, kbx, nblk, dots, dots_gate);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    partials[(j*rows_per_cta + rg*ROWS + i)*bprp + kbx]      = dots[j][i];
                    partials_gate[(j*rows_per_cta + rg*ROWS + i)*bprp + kbx] = dots_gate[j][i];
                }
            }
        } else {
            ptq1_0_pt_block_dot<ncols, ROWS>(bq, ycol, kbx, nblk, dots);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    partials[(j*rows_per_cta + rg*ROWS + i)*bprp + kbx] = dots[j][i];
                }
            }
        }
    }

    // the last CTAs have finished their loads and the DRAM is about to go idle: pull the head of the next
    // mat-vec's weights into L2 (prefetch.global.L2 keeps the loads off the critical path of this kernel)
    if (pf_ptr != nullptr && (int) blockIdx.x + pf_ctas >= (int) gridDim.x) {
        const char * pf = pf_ptr + (size_t) ((int) blockIdx.x - ((int) gridDim.x - pf_ctas)) * pf_lines_per_cta * 128;
        for (int i = tid; i < pf_lines_per_cta; i += PTQ1_0_PT_THREADS) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf + (size_t) i * 128));
#else
            GGML_UNUSED(pf);
#endif // defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        }
    }

    __syncthreads();

    if (invariant) {
        // Warp-per-(row, column) lane-strided sum + butterfly. Same bits at 1 column and at
        // 2-4 columns, which is what BATCH_INVARIANT needs for MTP-on == MTP-off. The four-
        // accumulator path below is faster and can diverge (5080 bisect: 5300cd1).
        const int warp = tid / WARP_SIZE;
        const int lane = tid % WARP_SIZE;
        for (int w = warp; w < rows_per_cta*ncols; w += PTQ1_0_PT_THREADS / WARP_SIZE) {
            const int j   = w / rows_per_cta;
            const int r   = w - j*rows_per_cta;
            const int row = row0 + r;

            float sum = 0.0f;
            [[maybe_unused]] float sum_gate = 0.0f;
            for (int kbx = lane; kbx < bpr; kbx += WARP_SIZE) {
                sum += partials[(j*rows_per_cta + r)*bprp + kbx];
                if constexpr (has_gate) {
                    sum_gate += partials_gate[(j*rows_per_cta + r)*bprp + kbx];
                }
            }
            sum = warp_reduce_sum<WARP_SIZE>(sum);
            if constexpr (has_gate) {
                sum_gate = warp_reduce_sum<WARP_SIZE>(sum_gate);
            }

            if (lane == 0 && row < nrows_x) {
                const int64_t i = j*stride_col_dst + row;
                dst[i] = ptq1_0_pt_finish<has_fusion, has_gate>(fusion, sum, sum_gate, i);
            }
        }
        return;
    }

    // One thread per (row, column): four interleaved accumulators (k mod 4), then (s0+s1)+(s2+s3).
    // Faster than the warp path (~3% decode). Association depends on column count enough to break
    // MTP-on vs MTP-off identity. GGML_CUDA_BATCH_INVARIANT takes the warp path above.
    for (int p = tid; p < rows_per_cta*ncols; p += PTQ1_0_PT_THREADS) {
        const int j   = fastdiv((uint32_t) p, rpc_fd); // column
        const int r   = p - j*rows_per_cta;             // row within the CTA
        const int row = row0 + r;
        const float * src = partials + (j*rows_per_cta + r)*bprp;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        [[maybe_unused]] float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        int kbx = 0;
        for (; kbx + 4 <= bpr; kbx += 4) {
            s0 += src[kbx + 0]; s1 += src[kbx + 1]; s2 += src[kbx + 2]; s3 += src[kbx + 3];
            if constexpr (has_gate) {
                const float * sg = partials_gate + (j*rows_per_cta + r)*bprp;
                g0 += sg[kbx + 0]; g1 += sg[kbx + 1]; g2 += sg[kbx + 2]; g3 += sg[kbx + 3];
            }
        }
        for (; kbx < bpr; ++kbx) {
            s0 += src[kbx];
            if constexpr (has_gate) {
                g0 += partials_gate[(j*rows_per_cta + r)*bprp + kbx];
            }
        }
        const float sum = (s0 + s1) + (s2 + s3);
        [[maybe_unused]] const float sum_gate = (g0 + g1) + (g2 + g3);

        if (row < nrows_x) {
            const int64_t i = j*stride_col_dst + row;
            dst[i] = ptq1_0_pt_finish<has_fusion, has_gate>(fusion, sum, sum_gate, i);
        }
    }
}

#if !defined(GGML_USE_MUSA)
// Tensor core version for 4-16 columns, used on sm_86. One int8 MMA multiplies 16 rows by 8 columns over 32 weights, which is one
// activation scale, so the weights are decoded once for all columns and the time hardly depends on their number.
// Warp w takes the K blocks with kb % 4 == w. These are the four partial sums of mul_mat_vec_ptq1_0_pt, added in the same order: same bits.
// block_t: block_ptq1_0 or block_pq2_0. PQ2_0 has the same blocks and scales, its codes 0..3 take the place of the digits 0..2.
// Tiles of 16 rows per warp, with a gate half of them of each matrix. Measured on an RTX A4000.
template <typename block_t, int ngroups>
static constexpr __host__ __device__ int ptq1_0_mma_tiles() {
    return std::is_same<block_t, block_pq2_0>::value == (ngroups == 1) ? 2 : 4;
}

template <int ntiles, int ngroups> // ngroups of 8 columns
struct ptq1_0_mma_step {
    uint32_t w[ntiles][2][3]; // weights of the rows g and g + 8, see ptq1_0_mma_load_w
    int      y[ngroups][8];   // activations of column g of the group, two words per scale, see ptq1_0_mma_load_y
    int4     ds[ngroups][2];  // scales and sums of the columns 2t and 2t + 1 of the group
};

// PTQ1_0: the words t, 4 + t % 2 and 6 of a block, the scale is the upper half of the last one
static __device__ __forceinline__ void ptq1_0_mma_load_w(const block_ptq1_0 * x, const int t, uint32_t (&w)[3]) {
    w[0] = ((const uint32_t *) x)[t];
    w[1] = ((const uint32_t *) x)[4 + t % 2];
    w[2] = ((const uint32_t *) x)[6];
}

// PQ2_0: the codes of the elements 32k + 8t .. + 7, k = 0..3, then the scale in the same place
static __device__ __forceinline__ void ptq1_0_mma_load_w(const block_pq2_0 * x, const int t, uint32_t (&w)[3]) {
    const uint16_t * q = (const uint16_t *) x->qs; // blocks are only 2-byte aligned
    w[0] = q[t]     | (uint32_t) q[4 + t]  << 16;
    w[1] = q[8 + t] | (uint32_t) q[12 + t] << 16;
    w[2] = (uint32_t) *(const uint16_t *) &x->d << 16;
}

// the elements 32k + 4t .. + 3 and 32k + 16 + 4t .. + 3 of a column: word t of every piece, y: the first piece of the block
static __device__ __forceinline__ void ptq1_0_mma_load_y(const block_ptq1_0 *, const int4 * yq, const int t, int (&y)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        y[k] = ((const int *) (yq + 8*k))[t];
    }
}

// the elements 32k + 8t + {0, 4, 1, 5} and + {2, 6, 3, 7}, the order in which ptq1_0_mma_decode finds the codes
static __device__ __forceinline__ void ptq1_0_mma_load_y(const block_pq2_0 *, const int4 * yq, const int t, int (&y)[8]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int2 v = ((const int2 *) (yq + 8*(2*k + t/2)))[t % 2];
        y[2*k]     = __byte_perm(v.x, v.y, 0x5140);
        y[2*k + 1] = __byte_perm(v.x, v.y, 0x7362);
    }
}

// 3^e, e = 0..5
static __device__ __forceinline__ uint32_t ptq1_0_mma_pow3(const int e) {
    return (e & 1 ? 3 : 1) * (e & 2 ? 9 : 1) * (e & 4 ? 81 : 1);
}

// digit = F(e + 1) - 3 F(e) of four bytes, F(e) = floor(q * 3^e / 256), see ptq1_0_trit_at. mlo and mhi are 3^e for the two byte pairs
static __device__ __forceinline__ uint32_t ptq1_0_mma_digit(const uint32_t lo, const uint32_t hi, const uint32_t mlo, const uint32_t mhi) {
    const uint32_t vlo = lo*mlo;
    const uint32_t vhi = hi*mhi;
    return __byte_perm(vlo*3, vhi*3, 0x7531) - 3*__byte_perm(vlo, vhi, 0x7531);
}

// the A fragments of lane (g, t) for one block of a row: a[k][0] holds the elements 32k + 4t .. + 3, a[k][1] the elements 32k + 16 + 4t .. + 3
// m: 3^e for the digits t/2 and t/2 + 2 of word 4 + t % 2, then for the two halves of the last word
static __device__ __forceinline__ void ptq1_0_mma_decode(
        const block_ptq1_0 *, const uint32_t (&w)[3], const int t, const uint32_t (&m)[4], int (&a)[4][2]) {
    uint32_t vlo = __byte_perm(w[0], 0, 0x4140);
    uint32_t vhi = __byte_perm(w[0], 0, 0x4342);
    uint32_t f = 0;
#pragma unroll
    for (int e = 0; e < 5; ++e) {
        constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
        const uint32_t fn = __byte_perm(vlo*pow3[e], vhi*pow3[e], 0x7531);
        a[e/2][e % 2] = fn - 3*f;
        f = fn;
    }
    vlo = __byte_perm(w[1], 0, 0x4140);
    vhi = __byte_perm(w[1], 0, 0x4342);
    a[2][1] = ptq1_0_mma_digit(vlo, vhi, m[0], m[0]);
    a[3][0] = ptq1_0_mma_digit(vlo, vhi, m[1], m[1]);
    if (t >= 2) { // the two bytes with four digits, interleaved
        vlo = vhi = __byte_perm(w[2], 0, 0x4140);
    }
    a[3][1] = ptq1_0_mma_digit(vlo, vhi, m[2], m[3]);
}

// PQ2_0: a[k][0] holds the elements 32k + 8t + {0, 4, 1, 5}, a[k][1] + {2, 6, 3, 7}: 8 codes with one shift and one mask per word
static __device__ __forceinline__ void ptq1_0_mma_decode(
        const block_pq2_0 *, const uint32_t (&w)[3], const int, const uint32_t (&)[4], int (&a)[4][2]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = w[k/2];
        const uint32_t v = k % 2 == 0 ? (q & 0xFFFFu) | (q << 14 & 0xFFFF0000u) : q >> 16 | (q >> 2 & 0xFFFF0000u);
        a[k][0] = v & 0x03030303u;
        a[k][1] = v >> 4 & 0x03030303u;
    }
}

template <typename block_t, int ngroups, bool has_fusion, bool has_gate>
__launch_bounds__(PTQ1_0_PT_THREADS, 2)
static __global__ void mul_mat_vec_ptq1_0_mma(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int bpr, const int nrows_x, const int ncols, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
#ifdef TURING_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    constexpr int ntiles = ptq1_0_mma_tiles<block_t, ngroups>();
    constexpr int nup    = has_gate ? ntiles/2 : ntiles; // tiles of vx, the others are of the gate matrix
    __shared__ float partials[4][4*ngroups*ntiles][WARP_SIZE];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int row0 = 16*nup*blockIdx.x;

    // PT8 activations: a load of the warp reads one cache line. The buffer has room for 8 columns per group, the results of missing ones are not written
    const int4 * yq[ngroups];
    const int4 * yd[ngroups][2];
#pragma unroll
    for (int c = 0; c < ngroups; ++c) {
        const int4 * y = (const int4 *) ((const block_q8_1 *) vy + 8*c*stride_col_y);
        yq[c]    = y + g;
        yd[c][0] = y + 8*8 + 2*t;
        yd[c][1] = y + 8*8 + 2*t + 1;
    }

    const block_t * x[ntiles][2];
#pragma unroll
    for (int i = 0; i < ntiles; ++i) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = min(row0 + 16*(i % nup) + g + 8*r, nrows_x - 1);
            x[i][r] = (const block_t *) (i < nup ? vx : fusion.gate) + (int64_t) row*stride_row_x;
        }
    }
    const uint32_t m[4] = {
        ptq1_0_mma_pow3(t/2), ptq1_0_mma_pow3(t/2 + 2), ptq1_0_mma_pow3(t < 2 ? 4 : 2*t - 4), ptq1_0_mma_pow3(t < 2 ? 4 : 2*t - 3)};

    const auto load = [&](ptq1_0_mma_step<ntiles, ngroups> & st, const int kb) {
#pragma unroll
        for (int i = 0; i < ntiles; ++i) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                ptq1_0_mma_load_w(x[i][r] + kb, t, st.w[i][r]);
            }
        }
#pragma unroll
        for (int c = 0; c < ngroups; ++c) {
            ptq1_0_mma_load_y(x[0][0], yq[c] + 9*8*kb, t, st.y[c]);
            st.ds[c][0] = yd[c][0][9*8*kb];
            st.ds[c][1] = yd[c][1][9*8*kb];
        }
    };

    float sum[ntiles][ngroups][4] = {{{0.0f}}};
    ptq1_0_mma_step<ntiles, ngroups> next;
    if (warp < bpr) {
        load(next, warp);
    }
    for (int kb = warp; kb < bpr; kb += 4) {
        const ptq1_0_mma_step<ntiles, ngroups> st = next;
        if (kb + 4 < bpr) {
            load(next, kb + 4); // one step ahead, so that the loads overlap the arithmetic
        }
#pragma unroll
        for (int i = 0; i < ntiles; ++i) {
            int a[2][4][2];
            ptq1_0_mma_decode(x[i][0], st.w[i][0], t, m, a[0]);
            ptq1_0_mma_decode(x[i][1], st.w[i][1], t, m, a[1]);
            float d[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                d[r] = __half2float(__ushort_as_half((unsigned short) (st.w[i][r][2] >> 16)));
            }
#pragma unroll
            for (int c = 0; c < ngroups; ++c) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // rows g, g, g + 8, g + 8 and columns 2t, 2t + 1, 2t, 2t + 1
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const half2 ds[2] = {((const half2 *) &st.ds[c][0])[k], ((const half2 *) &st.ds[c][1])[k]};
                    tile<16, 8, int> A;
                    tile< 8, 8, int> B;
                    tile<16, 8, int> C;
                    A.x[0] = a[0][k][0];
                    A.x[1] = a[1][k][0];
                    A.x[2] = a[0][k][1];
                    A.x[3] = a[1][k][1];
                    B.x[0] = st.y[c][2*k];
                    B.x[1] = st.y[c][2*k + 1];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        C.x[l] = -__half_as_short(__high2half(ds[l % 2])); // the digits are 0..2: subtract the activation sum
                    }
                    mma(C, A, B);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[l] = __fmaf_rn(__low2float(ds[l % 2]), (float) C.x[l], acc[l]);
                    }
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[i][c][l] = __fadd_rn(sum[i][c][l], __fmul_rn(d[l/2], acc[l]));
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < ntiles; ++i) {
#pragma unroll
        for (int c = 0; c < ngroups; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                partials[warp][4*(ngroups*i + c) + l][lane] = sum[i][c][l];
            }
        }
    }
    __syncthreads();

    const auto total = [&](const int q) {
        return (partials[0][q][lane] + partials[1][q][lane]) + (partials[2][q][lane] + partials[3][q][lane]);
    };
    for (int q = warp; q < 4*ngroups*nup; q += 4) {
        const int j   = 8*((q/4) % ngroups) + 2*t + q % 2;
        const int row = row0 + 16*(q/(4*ngroups)) + g + 8*((q/2) % 2);
        if (j < ncols && row < nrows_x) {
            const int64_t i = (int64_t) j*stride_col_dst + row;
            dst[i] = ptq1_0_pt_finish<has_fusion, has_gate>(fusion, total(q), has_gate ? total(4*ngroups*nup + q) : 0.0f, i);
        }
    }
#else
    GGML_UNUSED_VARS(vx, vy, fusion, dst, bpr, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}

template <typename block_t, int ngroups>
static void mul_mat_vec_ptq1_0_mma_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const int  bpr      = ncols_x / QK_PTQ1_0;
    const bool has_gate = fusion.gate != nullptr;
    const int  nrows    = 16*ptq1_0_mma_tiles<block_t, ngroups>()/(has_gate ? 2 : 1);
    const dim3 block_nums((nrows_x + nrows - 1)/nrows, 1, 1);
    const dim3 block_dims(PTQ1_0_PT_THREADS, 1, 1);
    if (has_gate) {
        mul_mat_vec_ptq1_0_mma<block_t, ngroups, true, true><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, fusion, dst, bpr, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst);
    } else {
        mul_mat_vec_ptq1_0_mma<block_t, ngroups, true, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, fusion, dst, bpr, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst);
    }
}

template <typename block_t>
static void mul_mat_vec_ptq1_0_mma_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    if (ncols <= 8) {
        mul_mat_vec_ptq1_0_mma_launch<block_t, 1>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst, stream);
    } else {
        mul_mat_vec_ptq1_0_mma_launch<block_t, 2>(vx, vy, fusion, dst, ncols_x, nrows_x, ncols, stride_row_x, stride_col_y, stride_col_dst, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

template <int ncols, int ROWS = ptq1_0_pt_rows_per_item(ncols)>
static void mul_mat_vec_ptq1_0_pt_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const int bpr = ncols_x / QK_PTQ1_0;
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_gate   = fusion.gate != nullptr;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr, ncols, nrows_x, ROWS, has_gate, cc);
    const uint3 bpr_fd = init_fastdiv_values((uint32_t) bpr);
    const uint3 rpc_fd = init_fastdiv_values((uint32_t) rows_per_cta);
    const dim3 block_nums((nrows_x + rows_per_cta - 1) / rows_per_cta, 1, 1);
    const dim3 block_dims(PTQ1_0_PT_THREADS, 1, 1);

    const size_t smem = ptq1_0_pt_smem_bytes(bpr, ncols, nrows_x, ROWS, has_gate, cc);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, smem, stream);

    // L2 prefetch of the next mat-vec's weights (hint from the node loop)
    const char * pf_ptr = nullptr;
    int pf_lines_per_cta = 0;
    const auto & pf_dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int pf_ctas = std::min(pf_dev.nsm, (int) block_nums.x);
    if (g_ggml_cuda_l2_hint.ptr != nullptr && GGML_CUDA_CC_IS_NVIDIA(pf_dev.cc) && pf_dev.cc == GGML_CUDA_CC_ADA_LOVELACE) {
        const size_t pf_bytes = std::min(g_ggml_cuda_l2_hint.bytes / 100 * PTQ1_0_L2_PREFETCH_PCT, (size_t) PTQ1_0_L2_PREFETCH_BYTES_ADA);
        pf_lines_per_cta = (int) (pf_bytes / 128 / pf_ctas);
        if (pf_lines_per_cta > 0) {
            pf_ptr = g_ggml_cuda_l2_hint.ptr;
        }
    }

#define PTQ1_0_PT_LAUNCH(FUS, GATE)                                                                                      \
    ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_pt<ncols, ROWS, FUS, GATE>, lp,                                           \
        vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, rows_per_cta, bpr_fd, rpc_fd, \
        ggml_cuda_batch_invariant(), pf_ptr, pf_lines_per_cta, pf_ctas)

    if (has_fusion) {
        if (has_gate) {
            PTQ1_0_PT_LAUNCH(true, true);
        } else {
            PTQ1_0_PT_LAUNCH(true, false);
        }
        return;
    }
    PTQ1_0_PT_LAUNCH(false, false);
#undef PTQ1_0_PT_LAUNCH
}

#if !defined(GGML_USE_MUSA)
static bool mul_mat_vec_ptq1_0_pt_ks_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, cudaStream_t stream);
#endif

// true when a dedicated kernel handles this call (plain 2D, K a multiple of 128, up to 8 columns)
static bool mul_mat_vec_ptq1_0_pt_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_dst, const int nsamples_dst, cudaStream_t stream) {
    if (!ptq1_0_pt_enabled() || nchannels_dst != 1 || nsamples_dst != 1 || ncols_x % QK_PTQ1_0 != 0 ||
        ncols_dst < 1) {
        return false;
    }
#if !defined(GGML_USE_MUSA)
    if (ncols_dst == 1 && mul_mat_vec_ptq1_0_pt_ks_switch(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stream)) {
        return true;
    }
#endif
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    if (ncols_dst > PTQ1_0_PT_MAX_COLS) {
        return false;
    }
    const int rows_per_item = ptq1_0_pt_rows_per_item_for_cc(ncols_dst, cc, fusion.gate != nullptr);
    const size_t smem = ptq1_0_pt_smem_bytes(ncols_x / QK_PTQ1_0, ncols_dst, nrows_x,
            rows_per_item, fusion.gate != nullptr, cc);
    if (smem > ggml_cuda_info().devices[device].smpb) {
        return false;
    }
    switch (ncols_dst) {
        case 1:
            if (rows_per_item == PTQ1_0_PT_ROWS_1) {
                mul_mat_vec_ptq1_0_pt_launch<1, PTQ1_0_PT_ROWS_1>(
                        vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mul_mat_vec_ptq1_0_pt_launch<1, 4>(
                        vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case 2:
            if (rows_per_item == 2) {
                mul_mat_vec_ptq1_0_pt_launch<2, 2>(
                        vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mul_mat_vec_ptq1_0_pt_launch<2>(
                        vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case 3:
            if (rows_per_item == 2) {
                mul_mat_vec_ptq1_0_pt_launch<3, 2>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mul_mat_vec_ptq1_0_pt_launch<3>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case 4:
            if (rows_per_item == 2) {
                mul_mat_vec_ptq1_0_pt_launch<4, 2>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mul_mat_vec_ptq1_0_pt_launch<4>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case 5: mul_mat_vec_ptq1_0_pt_launch<5>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_ptq1_0_pt_launch<6>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_ptq1_0_pt_launch<7>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_ptq1_0_pt_launch<8>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: return false;
    }
    return true;
}
#endif // GGML_USE_HIP

// ---------------------------------------------------------------------------
// One-column PTQ1_0 mat-vec on the warp-transposed exact-isum (SoA) activation layout, Hopper.
//
// The generic kernel gives every lane one 128-weight K block per row, so each block re-loads
// its 36 activation words (32 q8 words + 4 (d, isum) words) and a K = 5120 row keeps 40 of 64
// lane slots busy. Here thread (g, kb) of a CTA loads the activations of K block kb into
// registers once and walks rows g, g + G, g + 2G, ... of the CTA, two rows per step, so the
// activation traffic is paid once per CTA instead of once per row and every thread is busy.
// The digit decode also drops the remainder masks: with F_t = floor(q * 3^t / 256), the high
// bytes of the 16-bit-lane product q * 3^t, the base-3 digit is F_{t+1} - 3 F_t, and that
// difference taken on the packed 32-bit word leaves every byte in 0..2 (no borrows). The
// integer sums are the same as the multiply-and-mask walk of vec_dot_ptq1_0_q8_1_multi.
//
// Bit-exact with the generic kernel: each (row, K block) partial is the same float expression
// (d and the sub-block fold are kept apart until the epilogue), and the epilogue replays the
// generic kernel's K partition and order: lane l sums blocks l, l + S, l + 2S, ... with an FMA
// per block (the generic loop contracts acc += d * acc_block the same way), the S / 32 lane
// groups are added in warp order, then the same butterfly. S = 32 for K < 128 blocks (the
// warp-per-row small-K geometry), S = 128 otherwise (four warps per row). Bias and GLU fusion
// follow the respective path.
// ---------------------------------------------------------------------------
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// five base-3 digits of each byte of P, digit t of all four bytes packed into D[t]
static __device__ __forceinline__ void ptq1_0_ks_trits5(const uint32_t P, uint32_t (&D)[5]) {
    const uint32_t vlo = __byte_perm(P, 0, 0x4140);
    const uint32_t vhi = __byte_perm(P, 0, 0x4342);
    uint32_t Fp = 0;
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        constexpr uint32_t pow3[5] = {3, 9, 27, 81, 243};
        const uint32_t Fn = __byte_perm(vlo * pow3[t], vhi * pow3[t], 0x7531);
        D[t] = Fn - 3*Fp;
        Fp = Fn;
    }
}

// ROWS weight blocks (7 words each: qs[0..23], then qh[0..1] | d << 16) against one activation
// block held in registers (ua[0..31] = q8 words sub*8 + m, ua[32..35] = (d8, isum) words).
// dd = weight scale, aa = sum_k d8_k * (sumi_k - isum_k), the operands of the generic kernel's d * acc.
template <int ROWS>
static __device__ __forceinline__ void ptq1_0_ks_block_dot(
        const uint32_t (&w)[ROWS][7], const int (&ua)[36], float (&dd)[ROWS], float (&aa)[ROWS]) {
    int sumi[ROWS][4];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi[i][k] = 0;
        }
    }
#pragma unroll
    for (int g = 0; g < 6; ++g) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            uint32_t D[5];
            ptq1_0_ks_trits5(w[i][g], D);
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                // qs[0..15]: element 16 t + 4 g + b; qs[16..23]: element 80 + 8 t + 4 (g - 4) + b
                const int e = g < 4 ? 16*t + 4*g : 80 + 8*t + 4*(g - 4);
                sumi[i][e >> 5] = ggml_cuda_dp4a((int) D[t], ua[(e >> 5)*8 + ((e & 31) >> 2)], sumi[i][e >> 5]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        // qh: two bytes, four trits each, interleaved: element 120 + 2 t + h
        uint32_t v = __byte_perm(w[i][6], 0, 0x4140);
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3;
            v                 = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3;
            v                 = w1 & 0x00FF00FF;
            const int q = __byte_perm(w0, w1, 0x7531);
            sumi[i][3] = ggml_cuda_dp4a(q, ua[3*8 + 6 + t/2], sumi[i][3]);
        }
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int   ds_bits = ua[32 + k];
            const half2 ds      = *reinterpret_cast<const half2 *>(&ds_bits);
            const int   isum    = (int) __half_as_short(__high2half(ds));
            acc += __low2float(ds) * (float) (sumi[i][k] - isum);
        }
        dd[i] = __half2float(__ushort_as_half((unsigned short) (w[i][6] >> 16)));
        aa[i] = acc;
    }
}

static __device__ __forceinline__ float ptq1_0_ks_glu(const ggml_glu_op op, float result, const float gate_value, const float glu_limit) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:
            result *= ggml_cuda_op_silu_single(gate_value);
            break;
        case GGML_GLU_OP_GEGLU:
            result *= ggml_cuda_op_gelu_single(gate_value);
            break;
        case GGML_GLU_OP_SWIGLU_OAI:
            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
            break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
            break;
        default:
            result = result * gate_value;
            break;
    }
    return result;
}

// G row groups of RPT rows per CTA (R = G * RPT rows), ROWS rows per step. Launch with
// round_up(G * blocks_per_row, 32) threads; threads past G * blocks_per_row only join the epilogue.
template <int G, int RPT, int ROWS, int LB, int MINB, bool has_fusion, bool has_gate>
__launch_bounds__(LB, MINB)
static __global__ void mul_mat_vec_ptq1_0_ks(
        const void * vx_, const void * vy_, const ggml_cuda_mm_fusion_args_device fusion, float * dst_,
        const int ncols_x, const int nrows_x, const int stride_row_x, const uint3 bpr_fd, const bool small_k_order) {
    static_assert(RPT % ROWS == 0, "RPT must be a multiple of ROWS");
    constexpr int R  = G * RPT;
    constexpr int NM = has_gate ? 2 : 1;
    const void * GGML_CUDA_RESTRICT vx  = vx_;
    const void * GGML_CUDA_RESTRICT vy  = vy_;
    float      * GGML_CUDA_RESTRICT dst = dst_;

    extern __shared__ float2 ptq1_0_ks_part[]; // [NM][R][bpr]: (d, acc) of every (row, K block)

    const int bpr  = ncols_x / QK_PTQ1_0;
    const int row0 = R * blockIdx.x;
    const int nr   = min(R, nrows_x - row0);
    const int g    = fastdiv((uint32_t) threadIdx.x, bpr_fd);
    const int kb   = threadIdx.x - g*bpr;

    // the activations are written by the preceding quantize kernel
    ggml_cuda_pdl_sync();

    if (g < G) {
        int ua[36];
        const int * yw = (const int *) vy + (kb / GGML_CUDA_PTQ1_Q8_GROUP_KB) * GGML_CUDA_PTQ1_Q8_GROUP_WORDS
                                          + kb % GGML_CUDA_PTQ1_Q8_GROUP_KB;
#pragma unroll
        for (int k = 0; k < 36; ++k) {
            ua[k] = yw[k * GGML_CUDA_PTQ1_Q8_GROUP_KB];
        }
#pragma unroll
        for (int j = 0; j < RPT; j += ROWS) {
            uint32_t w[ROWS*NM][7];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = min(g + G*(j + i), nr - 1); // clamp the tail, that result is not stored
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const uint32_t * p = (const uint32_t *) ((const block_ptq1_0 *) (m == 0 ? vx : fusion.gate) +
                                                             (int64_t) (row0 + r)*stride_row_x + kb);
#pragma unroll
                    for (int k = 0; k < 7; ++k) {
                        w[i*NM + m][k] = p[k];
                    }
                }
            }
            float dd[ROWS*NM];
            float aa[ROWS*NM];
            ptq1_0_ks_block_dot<ROWS*NM>(w, ua, dd, aa);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = g + G*(j + i);
                if (r < nr) {
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        ptq1_0_ks_part[(m*R + r)*bpr + kb] = make_float2(dd[i*NM + m], aa[i*NM + m]);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int S    = small_k_order ? WARP_SIZE : 4*WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    for (int r = warp; r < nr; r += blockDim.x / WARP_SIZE) {
        float sum[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float2 * p = ptq1_0_ks_part + (m*R + r)*bpr;
            float tot = 0.0f;
            for (int w0 = 0; w0 < S; w0 += WARP_SIZE) {
                float a = 0.0f;
                for (int k = w0 + lane; k < bpr; k += S) {
                    const float2 v = p[k];
                    a += v.x * v.y;
                }
                tot = w0 == 0 ? a : tot + a;
            }
            sum[m] = warp_reduce_sum<WARP_SIZE>(tot);
        }
        const int row = row0 + r;
        if (lane == 0) {
            float result = sum[0];
            if constexpr (has_fusion) {
                const float * x_bias    = (const float *) fusion.x_bias;
                const float * gate_bias = (const float *) fusion.gate_bias;
                if (small_k_order) {
                    // warp-per-row small-K path: biases are added only when present
                    if (x_bias) {
                        result += x_bias[row];
                    }
                    if constexpr (has_gate) {
                        float gate_value = sum[NM - 1];
                        if (gate_bias) {
                            gate_value += gate_bias[row];
                        }
                        result = ptq1_0_ks_glu(fusion.glu_op, result, gate_value, fusion.glu_limit);
                    }
                } else {
                    // four-warp path: the bias registers default to 0.0f and are always added
                    result += x_bias ? x_bias[row] : 0.0f;
                    if constexpr (has_gate) {
                        const float gate_value = sum[NM - 1] + (gate_bias ? gate_bias[row] : 0.0f);
                        result = ptq1_0_ks_glu(fusion.glu_op, result, gate_value, fusion.glu_limit);
                    }
                }
            }
            dst[row] = result;
        }
    }
}

// GATE selects the gate-fused instantiation; the others cover the plain and bias-fused calls
template <int G, int RPT, int ROWS, int LB, int MINB, bool GATE>
static void mul_mat_vec_ptq1_0_ks_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const bool small_k_order, cudaStream_t stream) {
    constexpr int R = G * RPT;
    const int bpr = ncols_x / QK_PTQ1_0;
    const int nthreads = (G*bpr + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
    GGML_ASSERT(nthreads <= LB);
    GGML_ASSERT(GATE == (fusion.gate != nullptr));
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const size_t smem = (size_t) (GATE ? 2 : 1) * R * bpr * sizeof(float2);
    const dim3 block_nums((nrows_x + R - 1) / R, 1, 1);
    const dim3 block_dims(nthreads, 1, 1);
    const uint3 bpr_fd = init_fastdiv_values((uint32_t) bpr);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, smem, stream);
    if constexpr (GATE) {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_ks<G, RPT, ROWS, LB, MINB, true, true>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd, small_k_order);
    } else if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_ks<G, RPT, ROWS, LB, MINB, true, false>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd, small_k_order);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_ks<G, RPT, ROWS, LB, MINB, false, false>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd, small_k_order);
    }
}

static bool ggml_cuda_ptq1_0_ks_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_PTQ1_KS");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// One-column K-block-stationary PTQ1_0 mat-vec on the planar-transposed (PT) Q8_1 layout.
// Thread (g, kb) keeps activation block kb in registers across RPT rows; four lanes per row reduce
// partials with the exact (s0 + s1) + (s2 + s3) order of mul_mat_vec_ptq1_0_pt.
template <int G, int RPT, int ROWS, int LB, int MINB, bool has_fusion, bool has_gate>
__launch_bounds__(LB, MINB)
static __global__ void mul_mat_vec_ptq1_0_pt_ks(
        const void * vx_, const void * vy_, const ggml_cuda_mm_fusion_args_device fusion, float * dst_,
        const int ncols_x, const int nrows_x, const int stride_row_x, const uint3 bpr_fd) {
    static_assert(RPT % ROWS == 0, "RPT must be a multiple of ROWS");
    constexpr int R  = G * RPT;
    constexpr int NM = has_gate ? 2 : 1;
    const void * GGML_CUDA_RESTRICT vx  = vx_;
    const void * GGML_CUDA_RESTRICT vy  = vy_;
    float      * GGML_CUDA_RESTRICT dst = dst_;

    ggml_cuda_pdl_sync();

    extern __shared__ float ptq1_0_pt_ks_part[]; // [NM][R][bprp]

    const int bpr  = ncols_x / QK_PTQ1_0;
    const int bprp = bpr + 1;
    const int nblk = ptq1_0_pt_nblk(ncols_x);
    const int row0 = R * blockIdx.x;
    const int nr   = min(R, nrows_x - row0);
    const int tid  = threadIdx.x;
    const int g    = fastdiv((uint32_t) tid, bpr_fd);
    const int kb   = tid - g*bpr;

    if (g < G) {
        int ua[36];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int4 v = ((const int4 *) vy)[k*nblk + kb];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                ua[4*k + a] = int4_at(v, a);
            }
        }
#pragma unroll
        for (int j = 0; j < RPT; j += ROWS) {
            uint32_t w[ROWS*NM][7];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = min(g + G*(j + i), nr - 1);
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const block_ptq1_0 * blk = (const block_ptq1_0 *) (m == 0 ? vx : fusion.gate) +
                                               (int64_t) (row0 + r)*stride_row_x + kb;
#pragma unroll
                    for (int k = 0; k < 7; ++k) {
                        w[i*NM + m][k] = get_int_b4(blk, k);
                    }
                }
            }
            float dd[ROWS*NM];
            float aa[ROWS*NM];
            ptq1_0_ks_block_dot<ROWS*NM>(w, ua, dd, aa);
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const int r = g + G*(j + i);
                if (r < nr) {
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        ptq1_0_pt_ks_part[(m*R + r)*bprp + kb] = __fmul_rn(dd[i*NM + m], aa[i*NM + m]);
                    }
                }
            }
        }
    }

    __syncthreads();

    const int      sub  = tid & 3;
    const int      bpr4 = bpr & ~3;
    const uint32_t msk  = 0xfu << (tid & 28);
    for (int r = tid >> 2; r < nr; r += blockDim.x / 4) {
        const float * src = ptq1_0_pt_ks_part + r*bprp;
        [[maybe_unused]] const float * sg = ptq1_0_pt_ks_part + (R + r)*bprp;

        float s = 0.0f;
        [[maybe_unused]] float gv = 0.0f;
        for (int kbx = sub; kbx < bpr4; kbx += 4) {
            s += src[kbx];
            if constexpr (has_gate) {
                gv += sg[kbx];
            }
        }
        if (sub == 0) {
            for (int kbx = bpr4; kbx < bpr; ++kbx) {
                s += src[kbx];
                if constexpr (has_gate) {
                    gv += sg[kbx];
                }
            }
        }
        s += __shfl_down_sync(msk, s, 1, 4);
        const float sum = s + __shfl_down_sync(msk, s, 2, 4);
        [[maybe_unused]] float sum_gate = 0.0f;
        if constexpr (has_gate) {
            gv += __shfl_down_sync(msk, gv, 1, 4);
            sum_gate = gv + __shfl_down_sync(msk, gv, 2, 4);
        }

        if (sub == 0) {
            const int row = row0 + r;
            float result = sum;
            if constexpr (has_fusion) {
                if (fusion.x_bias) {
                    result += ((const float *) fusion.x_bias)[row];
                }
                if constexpr (has_gate) {
                    float gate_value = sum_gate;
                    if (fusion.gate_bias) {
                        gate_value += ((const float *) fusion.gate_bias)[row];
                    }
                    result = ptq1_0_ks_glu(fusion.glu_op, result, gate_value, fusion.glu_limit);
                }
            }
            dst[row] = result;
        }
    }
}

template <int G, int RPT, int ROWS, int LB, int MINB, bool GATE>
static void mul_mat_vec_ptq1_0_pt_ks_launch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, cudaStream_t stream) {
    constexpr int R = G * RPT;
    const int bpr = ncols_x / QK_PTQ1_0;
    const int nthreads = (G*bpr + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
    GGML_ASSERT(nthreads <= LB);
    GGML_ASSERT(GATE == (fusion.gate != nullptr));
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const size_t smem = (size_t) (GATE ? 2 : 1) * R * (bpr + 1) * sizeof(float);
    const dim3 block_nums((nrows_x + R - 1) / R, 1, 1);
    const dim3 block_dims(nthreads, 1, 1);
    const uint3 bpr_fd = init_fastdiv_values((uint32_t) bpr);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, smem, stream);
    if constexpr (GATE) {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_pt_ks<G, RPT, ROWS, LB, MINB, true, true>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd);
    } else if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_pt_ks<G, RPT, ROWS, LB, (MINB > 5 ? 5 : MINB), true, false>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_ptq1_0_pt_ks<G, RPT, ROWS, LB, MINB, false, false>, lp,
            vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, bpr_fd);
    }
}

static bool mul_mat_vec_ptq1_0_pt_ks_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc != 860 || ggml_cuda_batch_invariant() || !ggml_cuda_ptq1_0_ks_enabled()) {
        return false;
    }
    if (nrows_x < 512 || ncols_x % QK_PTQ1_0 != 0 || fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
        (uintptr_t) vx % 4 != 0 || (uintptr_t) fusion.gate % 4 != 0) {
        return false;
    }
    const int  bpr      = ncols_x / QK_PTQ1_0;
    const bool has_gate = fusion.gate != nullptr;
    if (bpr >= 32 && bpr < 64 && !has_gate && (nrows_x < 2048 || nrows_x >= 32768)) {
        const size_t smem = (size_t) (nrows_x < 2048 ? 8 : 16) * (bpr + 1) * sizeof(float);
        if (smem > ggml_cuda_info().devices[device].smpb) {
            return false;
        }
        if (nrows_x < 2048) {
            mul_mat_vec_ptq1_0_pt_ks_launch<4, 2, 2, 256, 4, false>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stream);
        } else {
            mul_mat_vec_ptq1_0_pt_ks_launch<4, 4, 2, 256, 4, false>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stream);
        }
        return true;
    }
    if (bpr > 128 && bpr <= 160 && !has_gate) {
        const size_t smem = (size_t) 8 * (bpr + 1) * sizeof(float);
        if (smem > ggml_cuda_info().devices[device].smpb) {
            return false;
        }
        mul_mat_vec_ptq1_0_pt_ks_launch<1, 8, 2, 160, 5, false>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, stream);
        return true;
    }
    return false;
}

// true when the K-block-stationary kernel handled a plain 2D one-column call on the SoA layout.
// It pays where the generic kernel leaves lanes idle in its last K pass: K = 33-63 blocks (one
// warp per row) and K = 129-160 blocks (four warps per row). H200, Bonsai 2 27B decode, in-graph
// kernel time: K = 5120 projections -21..-29%, LM head -38%, K = 6144 -14%, K = 17408 down -16%.
// At K = 32 or 64 blocks every lane is already busy and this kernel was 5-10% slower in isolation
// (9B, K = 4096), so those, other K, matrices under 4096 rows, gate fusion past 64 blocks and
// non-Hopper devices keep the generic kernel. GGML_CUDA_PTQ1_KS=0 turns it off.
static bool mul_mat_vec_ptq1_0_ks_switch(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, cudaStream_t stream) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_HOPPER || cc >= GGML_CUDA_CC_BLACKWELL ||
        !ggml_cuda_ptq1_0_ks_enabled()) {
        return false;
    }
    if (nrows_x < 4096 || ncols_x % QK_PTQ1_0 != 0 || fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
        (uintptr_t) vx % 4 != 0 || (uintptr_t) fusion.gate % 4 != 0) {
        return false;
    }
    const int  bpr      = ncols_x / QK_PTQ1_0;
    const bool has_gate = fusion.gate != nullptr;
    if (bpr > 32 && bpr < 64) {
        if (has_gate) {
            mul_mat_vec_ptq1_0_ks_launch<4, 1, 1, 256, 4, true>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, true, stream);
        } else {
            mul_mat_vec_ptq1_0_ks_launch<4, 2, 2, 256, 4, false>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, true, stream);
        }
        return true;
    }
    if (bpr > 128 && bpr <= 160 && !has_gate) {
        mul_mat_vec_ptq1_0_ks_launch<1, 8, 2, 160, 6, false>(vx, vy, fusion, dst, ncols_x, nrows_x, stride_row_x, false, stream);
        return true;
    }
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
