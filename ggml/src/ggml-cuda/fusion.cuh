#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <map>

// whether a mat-vec node can use the fused MMVQ path; bias0/bias1: the fused bias ADDs (indexed like dst by the
// 2..4 column PTQ1_0 kernel)
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const ggml_tensor * bias0 = nullptr, const ggml_tensor * bias1 = nullptr);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// returns whether the write (out) nodes overwrite the read nodes in operation, see fusion.cu
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count, const int * out_nodes, int out_count,
                                          const ggml_tensor * may_alias = nullptr, bool allow_exact_alias = false);

// the fork fusions that ggml_cuda_graph_evaluate_and_capture tries before ggml_cuda_try_fuse (defined in fusion.cu)
int  ggml_cuda_try_glu_fwht_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
int  ggml_cuda_try_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_conv_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_conv_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_gdn_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);
bool ggml_cuda_try_attn_gate_cont_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);

// the evaluating context's q8 rows registry, set while a graph is evaluated (defined in fusion.cu)
extern thread_local const ggml_cuda_fwht_q8_context * g_fwht_q8_ctx;

// GGML_CUDA_TAIL_VERIFY: fused Gemma 4 MoE tails waiting for their bit-for-bit check after the unfused node ran
struct ggml_cuda_tail_verify_entry {
    float * scratch; int tag;
    // q8_1 check of the attn_norm output (GGML_CUDA_TAIL_FUSION=3): the fused rows and a scratch for the reference quantize
    const void * q8_fused = nullptr; void * q8_ref = nullptr; const ggml_tensor * norm_out = nullptr;
    int64_t ne0_pad = 0; int64_t nrows = 0;
};
std::map<const ggml_tensor *, ggml_cuda_tail_verify_entry> & ggml_cuda_tail_verify_pending();

// GGML_CUDA_IQK_MMQ=0 sends prefill on the ik_llama.cpp quant types back to dequantize + cuBLAS (defined in ggml-cuda.cu)
bool ggml_cuda_iqk_mmq_enabled();
