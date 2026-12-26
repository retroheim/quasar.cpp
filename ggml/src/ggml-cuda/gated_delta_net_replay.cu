#include "gated_delta_net_replay.cuh"

// ARC-LAB rollback by replay for the gated delta net (see ggml_gated_delta_net_replay): instead of K state
// snapshots the op keeps one base state plus, for every later token, its update record
//     S <- g * S + k (x) delta,   record = [ delta: S_v*H | k: S_v*H | g: H ]   (R = H*(2*S_v + 1) floats)
// A warp owns one value column, so the transposed state row s[col][0..S_v) is spread over the lanes and the
// k-contractions are warp reductions, as in the plain recurrent kernel (gated_delta_net.cu).
//
// Output layout (floats): [ attn S_v*H*n_tokens*n_seqs | base D*n_seqs | records (K-1)*R*n_seqs ], D = S_v*S_v*H
//   m = min(n_tokens - 1, K - 1), t_base = n_tokens - 1 - m: base = state after token t_base, record j = token t_base+1+j.

// MUSA disables replay in supports_op. Its compiler crashes on the 128-wide kernel.
#ifndef GGML_USE_MUSA
namespace {

constexpr int GDN_REPLAY_WARPS_PER_BLOCK = 4;

struct gdn_replay_raw_slot {
    const ggml_tensor *            gdn = nullptr;
    ggml_cuda_gdn_replay_raw_gates gates;
};

thread_local gdn_replay_raw_slot g_gdn_replay_raw_slots[GGML_CUDA_MAX_DEVICES];

static constexpr __host__ __device__ int gdn_replay_cols_per_warp(int arch, int S_v) {
#if defined(GGML_USE_HIP)
    (void) arch;
    (void) S_v;
    return 1;
#else
    return GGML_CUDA_CC_IS_NVIDIA(arch) && arch >= GGML_CUDA_CC_AMPERE && S_v == 128 ? 4 : 1;
#endif
}

// Sums 4 columns over a 32-lane warp with 6 shuffles instead of 20. The two halves of each exchange carry different
// columns; the additions are those of warp_reduce_sum, so the bits match. Column c ends in lanes gdn_replay_col_lane(c)..+7.
static __device__ __forceinline__ float gdn_replay_reduce_4(const float * x, const int lane) {
    const bool  hi = lane & 16;
    const float ab = (hi ? x[1] : x[0]) + ggml_cuda_shfl_xor(hi ? x[0] : x[1], 16);
    const float cd = (hi ? x[3] : x[2]) + ggml_cuda_shfl_xor(hi ? x[2] : x[3], 16);
    const bool  up = lane & 8;
    float sum = (up ? cd : ab) + ggml_cuda_shfl_xor(up ? ab : cd, 8);
    sum += ggml_cuda_shfl_xor(sum, 4);
    sum += ggml_cuda_shfl_xor(sum, 2);
    sum += ggml_cuda_shfl_xor(sum, 1);
    return sum;
}

static constexpr __device__ int gdn_replay_col_lane(const int c) {
    return (c & 1) * 16 + (c >> 1) * 8;
}

template <int S_v, int cols_per_warp, bool RAW>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * GDN_REPLAY_WARPS_PER_BLOCK, 2)
gdn_replay_f32(const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * raw_dt_bias, const float * raw_a,
        const float * state, const float * rec, const int32_t * ctrl, float * dst,
        const int64_t H, const int64_t n_tokens, const int64_t n_seqs,
        const int64_t sq1, const int64_t sq2, const int64_t sq3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const int64_t sb1, const int64_t sb2, const int64_t sb3,
        const int64_t neq1, const int64_t rq3, const float scale, const int K,
        const int64_t state_nb3, const int64_t rec_nb_bank, const int64_t rec_nb_seq,
        const int32_t * s_ids, const int64_t s_row_stride,
        float * fused_base, float * fused_rec, const int64_t * rec_rows, const int64_t rec_out_stride, const int64_t rec_out_seq_stride) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of the warp size");
    constexpr int rows_per_lane = S_v / warp_size;

    const int64_t h_idx    = blockIdx.x;
    const int64_t sequence = blockIdx.y;
    const int     lane     = threadIdx.x;
    const int     col      = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp;

    const int64_t iq1 = h_idx % neq1;
    const int64_t iq3 = sequence / rq3;

    const int64_t R = H * (2 * S_v + 1);
    const int64_t D = (int64_t) S_v * S_v * H;

    const int64_t m      = (n_tokens - 1 < (int64_t) K - 1) ? n_tokens - 1 : (int64_t) K - 1;
    const int64_t t_base = n_tokens - 1 - m;

    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;
    float * base_out  = (fused_base ? fused_base : dst + S_v * H * n_tokens * n_seqs) + (sequence * H + h_idx) * S_v * S_v;
    float * rec_out   = fused_rec ? fused_rec + sequence * rec_out_seq_stride + rec_rows[sequence] * rec_out_stride
                                  : dst + S_v * H * n_tokens * n_seqs + D * n_seqs + sequence * (K - 1) * R;

    // transposed state: row col is contiguous, s_shard[c][r] = S[i][col + c] with i = r*warp_size + lane
    const int64_t s_seq_off = s_ids ? (int64_t) s_ids[sequence] * s_row_stride : sequence * state_nb3;
    const float * s_in = state + s_seq_off + h_idx * S_v * S_v;
    float s_shard[cols_per_warp][rows_per_lane];
#pragma unroll
    for (int c = 0; c < cols_per_warp; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = s_in[(col + c) * S_v + r * warp_size + lane];
        }
    }

    // re-apply the stored updates of the tokens kept since the base state
    const int n_rec = ctrl[2 * sequence + 0];
    const int bank  = ctrl[2 * sequence + 1];
    const float * rec_in = rec + sequence * rec_nb_seq + bank * rec_nb_bank;
    for (int j = 0; j < n_rec; j++) {
        const float * r_j = rec_in + j * R;
        const float g_j   = r_j[2 * H * S_v + h_idx];
        const float * rk  = r_j + H * S_v + h_idx * S_v;
        float rk_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            rk_reg[r] = rk[r * warp_size + lane];
        }
#pragma unroll
        for (int c = 0; c < cols_per_warp; ++c) {
            const float d_col = r_j[h_idx * S_v + col + c];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[c][r] = g_j * s_shard[c][r] + rk_reg[r] * d_col;
            }
        }
    }

    for (int64_t t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        float beta_val = beta[gb_offset];
        float g0       = g[gb_offset];
        if constexpr (RAW) {
            beta_val = 1.0f / (1.0f + expf(-beta_val));
            const float x = g0 + raw_dt_bias[h_idx];
            g0 = raw_a[h_idx] * ggml_cuda_softplus_fused(x);
        }
        const float g_val = expf(g0);

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        // the same expressions, in the same order, as gated_delta_net_cuda (gated_delta_net.cu) so a replayed state is
        // bit-identical to the state the snapshot kernel stores for the same token
        float delta_cols[cols_per_warp];
#if !defined(GGML_USE_HIP)
        if constexpr (cols_per_warp == 4) {
            static_assert(warp_size == 32, "the shared reduction needs 32 lanes");
            const int own = ((lane >> 4) & 1) + ((lane >> 3) & 1) * 2; // the column whose sum this lane holds

            float sums[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sums[c] = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    sums[c] += s_shard[c][r] * k_reg[r];
                }
            }
            const float kv_col    = gdn_replay_reduce_4(sums, lane);
            const float delta_own = (v_t[col + own] - g_val * kv_col) * beta_val;

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float delta_col = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, delta_own, gdn_replay_col_lane(c));
                delta_cols[c] = delta_col;
                sums[c] = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    sums[c] += s_shard[c][r] * q_reg[r];
                }
            }
            const float attn_col = gdn_replay_reduce_4(sums, lane);
            if ((lane & 7) == 0) {
                attn_data[col + own] = attn_col * scale;
            }
        } else
#endif // !defined(GGML_USE_HIP)
        {
#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[c][r] * k_reg[r];
                }
                const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                const float delta_col = (v_t[col + c] - g_val * kv_col) * beta_val;
                delta_cols[c] = delta_col;

                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    attn_partial += s_shard[c][r] * q_reg[r];
                }
                const float attn_col = warp_reduce_sum<warp_size>(attn_partial);

                if (lane == 0) {
                    attn_data[col + c] = attn_col * scale;
                }
            }
        }
        attn_data += S_v * H;

        if (t == t_base) {
#pragma unroll
            for (int c = 0; c < cols_per_warp; ++c) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    base_out[(col + c) * S_v + r * warp_size + lane] = s_shard[c][r];
                }
            }
        } else if (t > t_base) {
            float * r_out = rec_out + (t - t_base - 1) * R;
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < cols_per_warp; ++c) {
                    r_out[h_idx * S_v + col + c] = delta_cols[c];
                }
            }
            if (col == 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    r_out[H * S_v + h_idx * S_v + r * warp_size + lane] = k_reg[r];
                }
                if (lane == 0) {
                    r_out[2 * H * S_v + h_idx] = g_val;
                }
            }
        }
    }
}

template <int S_v>
void launch_gdn_replay(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        const ggml_cuda_gdn_replay_fused * fused, cudaStream_t stream) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * rec   = dst->src[6];
    const ggml_tensor * ctrl  = dst->src[7];

    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int     K        = ggml_get_op_params_i32(dst, 0);

    const float *   s_d          = (const float *) state->data;
    const int32_t * s_ids        = nullptr;
    int64_t         s_row_stride = 0;
    if (const ggml_cuda_gated_delta_net_gather * gather = ctx.gdn_gathers().find(dst)) {
        s_d          = gather->base;
        s_ids        = gather->ids;
        s_row_stride = gather->row_stride;
    }

    const size_t  fs   = sizeof(float);
    const float * g_d  = (const float *) g->data;
    const float * b_d  = (const float *) beta->data;
    const float * rb_d = nullptr;
    const float * ra_d = nullptr;
    int64_t       sb1  = beta->nb[1] / fs;
    int64_t       sb2  = beta->nb[2] / fs;
    int64_t       sb3  = beta->nb[3] / fs;

    ggml_cuda_gdn_replay_raw_gates raw;
    const bool use_raw = ggml_cuda_gdn_replay_take_raw_gates(ctx.device, dst, raw);
    if (use_raw) {
        g_d  = raw.g;
        b_d  = raw.beta;
        rb_d = raw.dt_bias;
        ra_d = raw.a;
        sb1  = 1;
        sb2  = H;
        sb3  = H * n_tokens;
    }

    static_assert(S_v % GDN_REPLAY_WARPS_PER_BLOCK == 0, "S_v must be a multiple of the warps per block");

    const int dev       = ggml_cuda_get_device();
    const int phys_warp = ggml_cuda_info().devices[dev].warp_size;
    const int cc        = ggml_cuda_info().devices[dev].cc;
    const int warp_size = phys_warp < S_v ? phys_warp : S_v;

    const int cpw = GGML_CUDA_CC_IS_NVIDIA(cc)
                        ? gdn_replay_cols_per_warp(ggml_cuda_highest_compiled_arch(cc), S_v)
                        : 1;

    const dim3 grid_dims(H, n_seqs, S_v / (GDN_REPLAY_WARPS_PER_BLOCK * cpw));
    const dim3 block_dims(warp_size, GDN_REPLAY_WARPS_PER_BLOCK, 1);

#define LAUNCH_GDN_REPLAY_K(CPW, RAW_B)                                                                   \
    gdn_replay_f32<S_v, CPW, RAW_B><<<grid_dims, block_dims, 0, stream>>>(                                \
        (const float *) q->data, (const float *) k->data, (const float *) v->data, g_d, b_d, rb_d, ra_d,  \
        s_d, (const float *) rec->data, (const int32_t *) ctrl->data, (float *) dst->data,                \
        H, n_tokens, n_seqs,                                                                              \
        q->nb[1] / fs, q->nb[2] / fs, q->nb[3] / fs,                                                      \
        v->nb[1] / fs, v->nb[2] / fs, v->nb[3] / fs,                                                      \
        sb1, sb2, sb3,                                                                                    \
        q->ne[1], v->ne[3] / q->ne[3], 1.0f / sqrtf((float) S_v), K,                                      \
        state->nb[3] / fs, rec->nb[1] / fs, rec->nb[2] / fs,                                              \
        s_ids, s_row_stride,                                                                              \
        fused ? fused->base : nullptr,                                                                    \
        fused ? fused->rec : nullptr,                                                                     \
        fused ? fused->rec_rows : nullptr,                                                                \
        fused ? fused->rec_row_stride : 0,                                                                \
        fused ? fused->rec_seq_stride : 0)

    if constexpr (S_v == 128) {
        if (cpw == 4) {
            if (use_raw) {
                LAUNCH_GDN_REPLAY_K(4, true);
            } else {
                LAUNCH_GDN_REPLAY_K(4, false);
            }
            return;
        }
    }
    if (use_raw) {
        LAUNCH_GDN_REPLAY_K(1, true);
    } else {
        LAUNCH_GDN_REPLAY_K(1, false);
    }
#undef LAUNCH_GDN_REPLAY_K
}

} // namespace

void ggml_cuda_gdn_replay_set_raw_gates(
        int device, const ggml_tensor * gdn, const ggml_cuda_gdn_replay_raw_gates & gates) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_gdn_replay_raw_slots[device] = { gdn, gates };
    }
}

bool ggml_cuda_gdn_replay_take_raw_gates(
        int device, const ggml_tensor * gdn, ggml_cuda_gdn_replay_raw_gates & gates) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && g_gdn_replay_raw_slots[device].gdn == gdn) {
        gates = g_gdn_replay_raw_slots[device].gates;
        g_gdn_replay_raw_slots[device].gdn = nullptr;
        return true;
    }
    return false;
}

bool ggml_cuda_gated_delta_net_replay_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    for (int i = 0; i < 7; i++) {
        if (op->src[i] == nullptr || op->src[i]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const ggml_tensor * ctrl = op->src[7];
    if (ctrl == nullptr || ctrl->type != GGML_TYPE_I32 || !ggml_is_contiguous(ctrl)) {
        return false;
    }
    const int64_t S_v = op->src[2]->ne[0];
    if (S_v != 32 && S_v != 64 && S_v != 128) {
        return false;
    }
    // the kernel addresses k with the strides of q, and g with those of beta
    for (int d = 1; d < GGML_MAX_DIMS; d++) {
        if (op->src[1]->nb[d] != op->src[0]->nb[d] || op->src[3]->nb[d] != op->src[4]->nb[d]) {
            return false;
        }
    }
    // scalar gate, contiguous state, tightly packed records inside a bank
    return op->src[3]->ne[0] == 1 && ggml_is_contiguous(op->src[5]) && op->src[6]->nb[0] == sizeof(float) &&
           op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float) && op->src[2]->nb[0] == sizeof(float);
}

void ggml_cuda_op_gated_delta_net_replay(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gdn_replay_fused * fused) {
    GGML_ASSERT(ggml_cuda_gated_delta_net_replay_supported(dst));

    cudaStream_t stream = ctx.stream();

    switch (dst->src[2]->ne[0]) {
        case 32:  launch_gdn_replay<32>(ctx, dst, fused, stream);  break;
        case 64:  launch_gdn_replay<64>(ctx, dst, fused, stream);  break;
        case 128: launch_gdn_replay<128>(ctx, dst, fused, stream); break;
        default:  GGML_ABORT("unsupported S_v for GATED_DELTA_NET_REPLAY");
    }
}
#endif // GGML_USE_MUSA
