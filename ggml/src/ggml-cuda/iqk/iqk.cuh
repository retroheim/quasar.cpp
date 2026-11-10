// CUDA support for the ik_llama.cpp quant types Q6_0, IQ2_K..IQ6_K, IQ*_KS, IQ4_KSS, IQ2_KL and IQ1_KT..IQ4_KT
// (ported from ik_llama.cpp, MIT, Copyright (C) 2024 Iwan Kawrakow)
//
// - mat-vec (MUL_MAT and MUL_MAT_ID with up to MMVQ_MAX_BATCH_SIZE columns) against q8_1 activations
// - dequantization to f16/bf16/f32, used by the cuBLAS path for larger batches
// - GET_ROWS
// MMQ (NVIDIA only) lives in iqk-mmq.cuh.

#pragma once

#include "../common.cuh"
#include "../convert.cuh"

static inline bool ggml_cuda_is_iqk_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q6_0:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ4_KSS:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ1_KT:
        case GGML_TYPE_IQ2_KT:
        case GGML_TYPE_IQ3_KT:
        case GGML_TYPE_IQ4_KT:
            return true;
        default:
            return false;
    }
}

struct ggml_cuda_iqk_mmvq_args {
    const void    * vx;              // src0 data
    const void    * vy;              // src1 quantized to plain block_q8_1, rows padded to nrows_y
    float         * dst;
    const int32_t * ids;             // MUL_MAT_ID expert ids, nullptr for MUL_MAT
    const int64_t * expert_table;    // MUL_MAT_ID per-expert pointer table (device-readable addresses), or nullptr
    int             ncols_x;         // src0 ne00
    int             nrows_x;         // src0 ne01
    int             nrows_y;         // padded src1 row length (elements)
    int             nrows_dst;       // MUL_MAT: dst column stride (elements); MUL_MAT_ID: dst ne0
    int64_t         nb02;            // src0 matrix (expert) stride in bytes
    // MUL_MAT
    int             ncols_y;         // src1 columns (<= 8)
    int             n_channels;      // src1 ne12
    int             channel_ratio;   // ne12 / ne02
    int64_t         y_channel_bytes;
    int64_t         dst_channel_stride; // elements
    // MUL_MAT_ID
    int             n_ids;           // ids ne0 (experts used per token)
    int             n_tokens;        // ids ne1
    int64_t         ids_stride;      // elements between tokens in ids
    int             ne11;            // src1 ne11 (1 = broadcast to all experts)
    int64_t         y_row_bytes;
    int64_t         dst_s1;          // elements between expert slots
    int64_t         dst_s2;          // elements between tokens
    // fused gate/up/GLU (vx is the up weight): dst = glu(gate, up); vx_gate == nullptr = plain mat-vec
    const void    * vx_gate;         // gate weight, same layout as vx
    const int64_t * gate_table;      // MUL_MAT_ID per-expert pointer table of the gate weight, or nullptr
    ggml_glu_op     glu_op;
    float           glu_limit;
};

void ggml_cuda_iqk_mul_mat_vec_q_type(ggml_type type, const ggml_cuda_iqk_mmvq_args & args, cudaStream_t stream);

// MUL_MAT (ids == nullptr) or MUL_MAT_ID with src0 of an ik_llama.cpp type; src1 f32 with at most
// MMVQ_MAX_BATCH_SIZE columns (MUL_MAT) or one token per expert column (MUL_MAT_ID).
// fusion: src0 is the up weight, fusion->gate the gate weight and dst the GLU output (fusion->glu_op/glu_limit);
// no bias or scale fusion.
void ggml_cuda_iqk_mul_mat_vec_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                 const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// contiguous dequantization of k elements; nullptr for the row-scaled types, which need the row length
to_fp16_cuda_t ggml_cuda_iqk_get_to_fp16(ggml_type type);
to_bf16_cuda_t ggml_cuda_iqk_get_to_bf16(ggml_type type);
to_fp32_cuda_t ggml_cuda_iqk_get_to_fp32(ggml_type type);

// dequantize nrows rows of n_per_row elements stored back to back (works for every ik_llama.cpp type)
template <typename T>
using ggml_cuda_iqk_to_t_rows_t = void (*)(const void * x, T * y, int64_t nrows, int64_t n_per_row, cudaStream_t stream);
ggml_cuda_iqk_to_t_rows_t<half>        ggml_cuda_iqk_get_to_fp16_rows(ggml_type type);
ggml_cuda_iqk_to_t_rows_t<nv_bfloat16> ggml_cuda_iqk_get_to_bf16_rows(ggml_type type);
ggml_cuda_iqk_to_t_rows_t<float>       ggml_cuda_iqk_get_to_fp32_rows(ggml_type type);

// GET_ROWS with src0 of an ik_llama.cpp type and an f32 destination
void ggml_cuda_iqk_get_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
