#pragma once

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream);

// zero the dst rows of the slots whose id is negative (no expert, as on the CPU): the MoE MMQ leaves them unwritten.
// dst row of (token it, slot iex) starts at dst + it*s_token + iex*s_slot floats and holds ne0 floats
void ggml_cuda_launch_mm_ids_zero_skipped(
        const int32_t * __restrict__ ids, float * __restrict__ dst, const int n_tokens, const int n_expert_used,
        const int si1, const int64_t ne0, const int64_t s_slot, const int64_t s_token, cudaStream_t stream);
