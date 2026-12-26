#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
// the fork fusions moved here from ggml-cuda.cu use the same op headers
#include "allreduce.cuh"
#include "common.cuh"
#include "acc.cuh"
#include "add-id.cuh"
#include "arange.cuh"
#include "argmax.cuh"
#include "argsort.cuh"
#include "batch-copy.cuh"
#include "clamp.cuh"
#include "col2im-1d.cuh"
#include "concat.cuh"
#include "conv-transpose-1d.cuh"
#include "conv2d.cuh"
#include "conv2d-dw.cuh"
#include "conv2d-transpose.cuh"
#include "conv3d.cuh"
#include "convert.cuh"
#include "count-equal.cuh"
#include "convrot.cuh"
#include "cpy.cuh"
#include "cross-entropy-loss.cuh"
#include "cumsum.cuh"
#include "diag.cuh"
#include "fattn.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "im2col.cuh"
#include "internal-ops.cuh"
#include "mmf.cuh"
#include "mmv-cr.cuh"
#include "iqk/iqk.cuh"
#include "moe-reduce.cuh"
#include "l2-hint.cuh"
#include "opt-step-adamw.cuh"
#include "opt-step-sgd.cuh"
#include "out-prod.cuh"
#include "pad.cuh"
#include "pool2d.cuh"
#include "pool1d.cuh"
#include "quantize.cuh"
#include "roll.cuh"
#include "scale.cuh"
#include "sleep.cuh"
#include "softmax.cuh"
#include "sum.cuh"
#include "sumrows.cuh"
#include "top-k.cuh"
#include "mean.cuh"
#include "tsembd.cuh"
#include "upscale.cuh"
#include "wkv.cuh"
#include "gla.cuh"
#include "gated_delta_net_replay.cuh"
#include "set.cuh"
#include "set-rows.cuh"
#include "mmvq-tq.cuh"
#include "chain.cuh"
#include "pad_reflect_1d.cuh"
#include "solve_tri.cuh"
#include "tri.cuh"
#include "fill.cuh"
#include "lightning-indexer.cuh"
#include "top-k-mask.cuh"
#include "moe-devsort.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

// Graph-shape checks shared by every fused gate/up/GLU path, for any weight type. The ik_llama.cpp types fuse only in
// their own mat-vec (ggml_cuda_should_fuse_iqk_mul_mat_vec_q) and in the MMQ kernel (ggml_cuda_should_fuse_mul_mat_q);
// the generic mat-vec / bias / scale fusions go through ggml_cuda_should_fuse_mul_mat, which rejects them.
static bool ggml_cuda_should_fuse_mul_mat_any_type(const ggml_tensor * ffn_up,
                                                   const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    // per-expert pointer tables fuse only when both projections read through one (MMVQ/MMVF read both on device)
    if ((ggml_mul_mat_id_get_expert_table(ffn_up) != nullptr) != (ggml_mul_mat_id_get_expert_table(ffn_gate) != nullptr)) {
        return false;
    }

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    // CR weights need their activations rotated first, not supported by the fused kernels
    if (ffn_up->src[0]->type == GGML_TYPE_Q8_CR ||
            ffn_up->src[0]->type == GGML_TYPE_Q5_CR ||
            ffn_up->src[0]->type == GGML_TYPE_Q6_CR) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    // the ik_llama.cpp types have their own unfused mat-vec path; their MMQ fusion is checked by ggml_cuda_should_fuse_mul_mat_q
    if (ggml_cuda_is_iqk_type(ffn_up->src[0]->type) || ggml_cuda_is_iqk_type(ffn_gate->src[0]->type)) {
        return false;
    }
    return ggml_cuda_should_fuse_mul_mat_any_type(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias);
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const ggml_tensor * bias0, const ggml_tensor * bias1) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                               src0->type == GGML_TYPE_TQ3_4S);
    // MUL_MAT_ID: src1->ne[1] counts expert slots, not columns; the batch limit is checked below with get_mmvq_mmid_max_batch
    const bool mmvq_ok = tensor->op == GGML_OP_MUL_MAT_ID ? ggml_is_quantized(src0->type) :
                                                             ggml_cuda_should_use_mmvq(src0, src1, cc);
    bool use_mul_mat_vec_q = mmvq_ok && !bad_padding_clear && !is_tq_weight &&
                             !ggml_cuda_is_iqk_type(src0->type) &&
                             src0->type != GGML_TYPE_Q8_CR &&
                             src0->type != GGML_TYPE_Q5_CR &&
                             src0->type != GGML_TYPE_Q6_CR &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1, except the dedicated PTQ1_0 kernels (2..4 columns, sm_86 2..16)
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1 && !ggml_cuda_mmvq_ptq1_0_can_fuse_mc(src0, dst)) {
        return false;
    }

    // the multi-column kernel indexes the bias like dst
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1 &&
            ((bias0 && !ggml_is_contiguous(bias0)) || (bias1 && !ggml_is_contiguous(bias1)))) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    if (ggml_mul_mat_id_get_expert_table(graph->nodes[routed_idx]) || ggml_mul_mat_id_get_expert_table(graph->nodes[routed_idx + 1])) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// GGML_CUDA_IQK_FUSION=0 turns off the fused gate/up/GLU paths of the ik_llama.cpp quant types (mat-vec and MMQ) and
// leaves every other fusion alone (A/B knob; GGML_CUDA_DISABLE_FUSION=1 turns off all of them).
static bool ggml_cuda_iqk_fusion_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_IQK_FUSION");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// The fused up/gate MMQ kernels of the ik_llama.cpp quant types are on by default; GGML_CUDA_IQK_MMQ_FUSION=0 turns them
// off (the mat-vec fusion is not affected by this knob). Run on an RTX A4000 (sm_86, docs/quasar/IK-GPU-GATE-A4000.md):
// 84/84 MUL_MAT_VEC_FUSION cases, mean KLD bit-identical to the unfused graph on IQ4_KS, IQ3_K and IQ2_KL, pp512 +4.5% to
// +12.5% on four models and no slower cell.
static bool ggml_cuda_iqk_mmq_fusion_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_IQK_MMQ_FUSION");
        return s == nullptr || atoi(s) != 0;
    }();
    return enabled;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // quasar: with expert residency the experts are read through per-expert pointer tables
    // (ggml_mul_mat_id_set_expert_table); the fused MMQ kernel reads the up and the gate weights through their tables
    // (the idea of InferSSD #154: one quantized input, up and gate in one call), so both need one or neither
    if ((ggml_mul_mat_id_get_expert_table(up) != nullptr) != (ggml_mul_mat_id_get_expert_table(gate) != nullptr)) {
        return false;
    }

    // ik_llama.cpp types: no MMQ (fused or not) when it is switched off, see ggml_cuda_mul_mat
    if (ggml_cuda_is_iqk_type(x_up->type) &&
        (!ggml_cuda_iqk_mmq_enabled() || !ggml_cuda_iqk_fusion_enabled() || !ggml_cuda_iqk_mmq_fusion_enabled())) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    // ggml_cuda_mmq_fusion_supported above already limits the weight types (ik_llama.cpp types included).
    if (!ggml_cuda_should_fuse_mul_mat_any_type(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up, y, cc);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

// Fused gate/up/GLU mat-vec for the ik_llama.cpp types (ik_llama.cpp's fused up/gate mat-vec, see
// ggml_cuda_iqk_mul_mat_vec_q): taken exactly where the unfused up and gate would both use the iqk mat-vec,
// i.e. same batch conditions as the iqk branches of ggml_cuda_mul_mat and ggml_cuda_mul_mat_id.
static bool ggml_cuda_should_fuse_iqk_mul_mat_vec_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    const ggml_tensor * x = up->src[0];
    const ggml_tensor * y = up->src[1];
    if (!ggml_cuda_is_iqk_type(x->type) || !ggml_cuda_iqk_fusion_enabled() ||
            y->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_cuda_should_fuse_mul_mat_any_type(up, gate, glu)) {
        return false;
    }
    // the fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }
    // the kernel addresses rows by the row size (asserted in ggml_cuda_iqk_mul_mat_vec_q)
    if (x->nb[1] != ggml_row_size(x->type, x->ne[0]) || !ggml_is_contiguous(glu)) {
        return false;
    }
    if (up->op == GGML_OP_MUL_MAT) {
        return y->ne[1] <= MMVQ_MAX_BATCH_SIZE;
    }
    GGML_ASSERT(up->op == GGML_OP_MUL_MAT_ID);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return !(ggml_cuda_iqk_mmq_enabled() && up->ne[2] > MMVQ_MAX_BATCH_SIZE &&
             ggml_cuda_should_use_mmq(x->type, cc, y->ne[2], /*n_experts=*/x->ne[2]));
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// Every use of the Hadamard transform output at node i_mm (directly or through a reshape view of the whole
// tensor) must be src1 of a PTQ1_0 (or, with accept_pq2, PQ2_0) MUL_MAT that ggml_cuda_mul_mat routes to
// ggml_cuda_mul_mat_vec_q, all consumers of one weight type so they share one q8_1 layout. The consumers'
// src1 shape [K, ncols] is what gets quantized. Fills u (the output and its views, K, ncols, weight type).
struct ggml_cuda_fwht_q8_uses {
    const ggml_tensor * aliases[8] = {};
    int       n_aliases = 0;
    int64_t   K         = 0;
    int64_t   ncols     = 0;
    ggml_type wtype     = GGML_TYPE_COUNT;
};

static bool ggml_cuda_fwht_q8_find_uses(const ggml_cgraph * cgraph, const int i_mm, const int cc, const bool accept_pq2,
                                        ggml_cuda_fwht_q8_uses & u) {
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    const ggml_tensor ** aliases = u.aliases;
    int &     n_aliases = u.n_aliases;
    int64_t & K         = u.K;
    int64_t & ncols     = u.ncols;
    ggml_type & wtype   = u.wtype;
    aliases[0] = mm;
    n_aliases  = 1;
    int uses_expected = ggml_node_get_use_count(cgraph, i_mm);
    int uses_found    = 0;
    for (int j = i_mm + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (!src) {
                continue;
            }
            bool is_alias = false;
            for (int a = 0; a < n_aliases; ++a) {
                if (src == aliases[a]) {
                    is_alias = true;
                    break;
                }
            }
            if (!is_alias) {
                continue;
            }
            uses_found++;
            if (t->op == GGML_OP_RESHAPE && t->view_src == mm && t->data == mm->data &&
                    ggml_nelements(t) == ggml_nelements(mm) && ggml_is_contiguous(t)) {
                if (n_aliases == 8 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    return false; // an output view of the transform must stay F32
                }
                aliases[n_aliases++] = t;
                uses_expected += ggml_node_get_use_count(cgraph, j);
                continue;
            }
            const ggml_type ct = t->src[0] ? t->src[0]->type : GGML_TYPE_COUNT;
            const bool type_ok = ct == GGML_TYPE_PTQ1_0 || (accept_pq2 && ct == GGML_TYPE_PQ2_0);
            if (t->op != GGML_OP_MUL_MAT || s != 1 || !type_ok || (wtype != GGML_TYPE_COUNT && ct != wtype) ||
                    ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                    t->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
                    src->ne[2] != 1 || src->ne[3] != 1 ||
                    (K != 0 && (src->ne[0] != K || src->ne[1] != ncols)) ||
                    !ggml_cuda_should_use_mmvq(t->src[0], src, cc)) {
                return false;
            }
            if (ct == GGML_TYPE_PQ2_0 && cc >= GGML_CUDA_CC_PASCAL && cc < GGML_CUDA_CC_VOLTA) {
                return false; // ggml_cuda_mul_mat_pq2_0_ordered quantizes src1 itself
            }
            K     = src->ne[0];
            ncols = src->ne[1];
            wtype = ct;
            // ggml_cuda_mul_mat sends a padded compute-buffer view to cuBLAS instead
            const ggml_tensor * w = t->src[0];
            if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w) && w->view_src) {
                return false;
            }
        }
    }
    if (uses_found == 0 || uses_found != uses_expected || K == 0) {
        return false;
    }
    return true;
}

// GGML_CUDA_FWHT_MMQ: like ggml_cuda_fwht_q8_find_uses, but every use must be an MMQ mat-mul (prefill widths) of
// PTQ1_0/PQ2_0 weights (q8_1 D4 layout), so the rotation can write their shared block_q8_1_mmq rows.
static bool ggml_cuda_fwht_mmq_find_uses(const ggml_cgraph * cgraph, const int i_mm, const int cc, ggml_cuda_fwht_q8_uses & u) {
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    u = ggml_cuda_fwht_q8_uses();
    u.aliases[0] = mm;
    u.n_aliases  = 1;
    int uses_expected = ggml_node_get_use_count(cgraph, i_mm);
    int uses_found    = 0;
    for (int j = i_mm + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (!src) {
                continue;
            }
            bool is_alias = false;
            for (int a = 0; a < u.n_aliases; ++a) {
                if (src == u.aliases[a]) {
                    is_alias = true;
                    break;
                }
            }
            if (!is_alias) {
                continue;
            }
            uses_found++;
            if (t->op == GGML_OP_RESHAPE && t->view_src == mm && t->data == mm->data &&
                    ggml_nelements(t) == ggml_nelements(mm) && ggml_is_contiguous(t)) {
                if (u.n_aliases == 8 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    return false; // an output view of the transform must stay F32 (as in ggml_cuda_fwht_q8_find_uses)
                }
                u.aliases[u.n_aliases++] = t;
                uses_expected += ggml_node_get_use_count(cgraph, j);
                continue;
            }
            const ggml_type ct = t->src[0] ? t->src[0]->type : GGML_TYPE_COUNT;
            if (t->op != GGML_OP_MUL_MAT || s != 1 || (ct != GGML_TYPE_PTQ1_0 && ct != GGML_TYPE_PQ2_0) ||
                    ggml_get_op_params_i32(t, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                    t->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
                    src->ne[2] != 1 || src->ne[3] != 1 || t->src[0]->ne[2] != 1 || t->src[0]->ne[3] != 1 ||
                    (u.K != 0 && (src->ne[0] != u.K || src->ne[1] != u.ncols)) ||
                    src->ne[0] % 512 != 0 ||  // no padding blocks (ne10_padded == K)
                    ggml_cuda_should_use_mmvq(t->src[0], src, cc) || !ggml_cuda_should_use_mmq(ct, cc, src->ne[1], 0)) {
                return false;
            }
            const ggml_tensor * w = t->src[0];
            if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                return false;
            }
            u.K     = src->ne[0];
            u.ncols = src->ne[1];
            u.wtype = ct;
        }
        if (uses_found == uses_expected) {
            break; // every use seen (host time: the uses sit a few nodes after the rotation)
        }
    }
    return uses_found > 0 && uses_found == uses_expected && u.K != 0;
}

// GGML_CUDA_FWHT_MMQ_GLU: GLU(swiglu, split gate/up, not swapped) -> MUL(signs) -> RESHAPE -> MUL_MAT(Hadamard) whose
// uses are all MMQ mat-muls: one launch computes silu(gate)*up, rotates and quantizes. Returns nodes consumed (4) or 0.
int ggml_cuda_try_glu_fwht_mmq(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    // GGML_CUDA_FWHT_MMQ and GGML_CUDA_FWHT_MMQ_GLU: 1 = on, 0 = off, unset = follow GGML_CUDA_PREFILL_OPT
    static const int mmq_env = ggml_cuda_env_tristate("GGML_CUDA_FWHT_MMQ");
    static const int glu_env = ggml_cuda_env_tristate("GGML_CUDA_FWHT_MMQ_GLU");
    const int  cc  = ggml_cuda_info().devices[ctx.device].cc;
    const bool def = ggml_cuda_prefill_opt(cc);
    const bool on  = (mmq_env >= 0 ? mmq_env == 1 : def) && (glu_env >= 0 ? glu_env == 1 : def);
    if (!on || !ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_GLU, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { node_idx + 3 })) {
        return 0;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return 0;
    }
    const ggml_tensor * glu     = cgraph->nodes[node_idx];
    const ggml_tensor * mul     = cgraph->nodes[node_idx + 1];
    const ggml_tensor * reshape = cgraph->nodes[node_idx + 2];
    const ggml_tensor * mm      = cgraph->nodes[node_idx + 3];
    const ggml_tensor * g0      = glu->src[0];
    const ggml_tensor * g1      = glu->src[1];
    const ggml_tensor * signs   = mul->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || g1 == nullptr || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->type != GGML_TYPE_F32 || g0->type != GGML_TYPE_F32 || g1->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(glu) || !ggml_is_contiguous(g0) || !ggml_is_contiguous(g1) ||
            !ggml_are_same_shape(g0, glu) || !ggml_are_same_shape(g1, glu) ||
            mul->src[0] != glu || mul->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD || mm->src[1] != reshape || reshape->src[0] != mul ||
            signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs) || signs->ne[1] != 1 || signs->ne[2] != 1 ||
            signs->ne[3] != 1 || signs->ne[0] != glu->ne[0] ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_nelements(mm) != ggml_nelements(glu)) {
        return 0;
    }
    const int n = (int) mm->src[0]->ne[0];
    ggml_cuda_fwht_q8_uses u;
    if (signs->ne[0] % n != 0 || !ggml_cuda_fwht_mmq_find_uses(cgraph, node_idx + 3, cc, u) || u.K % n != 0 ||
            signs->ne[0] != u.K) {
        return 0;
    }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data;
        const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const size_t q8_bytes = (size_t) (u.ncols * u.K) / 128 * 144 + 256*1024;
    std::unique_ptr<ggml_cuda_pool_alloc<char>> blk;
    void * out = mm->data; // stable address (CUDA graphs) unless it overlaps an input
    if (overlaps(g0, mm) || overlaps(g1, mm) || overlaps(signs, mm) || q8_bytes > ggml_nbytes(mm)) {
        blk = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
        out = blk->get();
    }
    if (!ggml_cuda_fwht_quantize_mmq_d4(g0->data, g0->type, (const float *) signs->data, n, out, u.K, u.ncols, ctx.stream(),
                                        (const float *) g1->data)) {
        return 0;
    }
    if (blk) {
        ctx.fwht_q8().held.push_back(std::move(blk));
    }
    ggml_cuda_fwht_q8 e;
    e.layout = GGML_CUDA_Q8_1_MMQ_D4;
    e.ne0    = u.K;
    e.ncols  = u.ncols;
    e.data   = out;
    for (int a = 0; a < u.n_aliases; ++a) {
        ctx.fwht_q8().set(u.aliases[a], e);
    }
    return 4;
}

// A Hadamard rotation of an activation ([MUL signs, RESHAPE,] MUL_MAT with GGML_HINT_SRC0_IS_HADAMARD)
// whose every use is a PTQ1_0 mat-vec on the mmvq path does not need to exist in F32: each of those
// mat-vecs quantizes it to q8_1 straight away, so the transform kernel quantizes as it goes and writes
// the q8_1 rows (in the layout the mat-vecs expect) into its own output buffer; the mat-vecs then skip
// their quantize launch (ggml_cuda_fwht_q8). On Bonsai 2 that removes ~390 launches per decode step.
// PQ2_0 consumers are accepted too, on the q8_1 AoS layout or the PQ2 multi-column layout: the same butterfly and the
// same per-32 quantizer as the unfused pair, so the q8_1 rows are bit-identical. GGML_CUDA_FWHT_FUSION_PQ2=0 limits
// the fusion to PTQ1_0 consumers and transforms of at most 2048 (the previous default). It does not affect the q8_1
// output of the fused norm + transform kernel (GGML_CUDA_NORM_FWHT_Q8=0 turns that off) or the PQ2_0 multi-column
// mat-vec range (GGML_CUDA_PQ2_MC_MIN).
// The check walks every later node, so any other use of the output (or of a view of it) keeps the
// plain transform, and use counts guard against consumers outside this graph. Returns the number of
// nodes consumed (3 or 1) or 0 to fall through. GGML_CUDA_FWHT_FUSION=0 disables it.
int ggml_cuda_try_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const bool disabled = getenv("GGML_CUDA_FWHT_FUSION") != nullptr &&
                                 atoi(getenv("GGML_CUDA_FWHT_FUSION")) == 0;
    if (disabled) {
        return 0;
    }
    static const bool pq2_enabled = getenv("GGML_CUDA_FWHT_FUSION_PQ2") == nullptr ||
                                    atoi(getenv("GGML_CUDA_FWHT_FUSION_PQ2")) != 0;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return 0; // the PTQ1_0 mmvq predicate below is only meaningful there
    }

    const ggml_tensor * x     = nullptr;
    const ggml_tensor * signs = nullptr;
    ggml_tensor *       mm    = nullptr;
    int consumed = 0;
    int i_mm     = -1;

    if (ggml_can_fuse_subgraph(cgraph, node_idx, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { node_idx + 2 })) {
        const ggml_tensor * mul     = cgraph->nodes[node_idx];
        const ggml_tensor * reshape = cgraph->nodes[node_idx + 1];
        mm    = cgraph->nodes[node_idx + 2];
        x     = mul->src[0];
        signs = mul->src[1];
        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->type == GGML_TYPE_F32 && mul->type == x->type &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) &&
            signs->ne[0] == x->ne[0] && signs->ne[0] % mm->src[0]->ne[0] == 0;
        if (!pattern_ok) {
            return 0;
        }
        consumed = 3;
        i_mm     = node_idx + 2;
    } else {
        mm = cgraph->nodes[node_idx];
        if (mm->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
            return 0;
        }
        x = mm->src[1];
        if (!ggml_is_contiguous(x) || !ggml_are_same_shape(x, mm)) {
            return 0;
        }
        consumed = 1;
        i_mm     = node_idx;
    }

    const int n = (int) mm->src[0]->ne[0];
    if (mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) || ggml_nelements(mm) != ggml_nelements(x)) {
        return 0;
    }

    // The fused kernel reads x (and signs) in the same launch that writes its output. The separate transform
    // and quantize launches never needed those apart, and ggml-alloc does hand mm the block of x when x is a
    // reshape view (no in-place reuse through a view parent, so the viewed tensor is released at the MUL and
    // mm takes it two nodes later - the output-projection input on every Bonsai layer). Blocks storing q8_1
    // rows early would then overwrite f32 input other blocks have not loaded yet: sporadic garbage that on a
    // hybrid model lands in the recurrent state and poisons the rest of the sequence. In that case the rows
    // go to a pool block held until the next graph evaluation instead of mm's buffer.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data;
        const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    bool out_aliases_in = overlaps(x, mm) || (signs && overlaps(signs, mm));

    // x is only known to be contiguous with the same element count as the consumers' src1 [K, ncols];
    // in the unsigned pattern it is the [n, rows] reshape
    ggml_cuda_fwht_q8_uses u;
    if (!ggml_cuda_fwht_q8_find_uses(cgraph, i_mm, cc, pq2_enabled, u)) {
        static const int fwht_mmq_env = ggml_cuda_env_tristate("GGML_CUDA_FWHT_MMQ");
        const bool fwht_mmq = fwht_mmq_env >= 0 ? fwht_mmq_env == 1 : ggml_cuda_prefill_opt(cc);
        if (!fwht_mmq || !ggml_cuda_fwht_mmq_find_uses(cgraph, i_mm, cc, u) || u.K % n != 0 ||
                (signs && signs->ne[0] != u.K)) {
            return 0;
        }
        // rows in the rotation's own F32 output (4 bytes per value vs 1.125: room for the MMQ tile reads past the
        // last column; a stable address, so CUDA graphs stay valid), or in a pool block held for this graph when
        // that buffer overlaps the input (see out_aliases_in above)
        const size_t q8_bytes = (size_t) (u.ncols * u.K) / 128 * 144 + 256*1024;
        std::unique_ptr<ggml_cuda_pool_alloc<char>> blk;
        void * out = mm->data;
        if (out_aliases_in || q8_bytes > ggml_nbytes(mm)) {
            blk = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
            out = blk->get();
        }
        if (!ggml_cuda_fwht_quantize_mmq_d4(x->data, x->type, signs ? (const float *) signs->data : nullptr, n, out,
                                            u.K, u.ncols, ctx.stream())) {
            return 0;
        }
        if (blk) {
            ctx.fwht_q8().held.push_back(std::move(blk));
        }
        ggml_cuda_fwht_q8 e;
        e.layout = GGML_CUDA_Q8_1_MMQ_D4;
        e.ne0    = u.K;
        e.ncols  = u.ncols;
        e.data   = out;
        for (int a = 0; a < u.n_aliases; ++a) {
            ctx.fwht_q8().set(u.aliases[a], e);
        }
        return consumed;
    }
    // a gate/up pair that the mat-vec fuses with its SwiGLU writes that GLU output while other blocks still read the q8 rows:
    // when the allocator put the GLU output over this buffer, the rows have to go to a pool block (see out_aliases_in)
    for (int j = i_mm + 1; j < cgraph->n_nodes && !out_aliases_in; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT) {
            continue;
        }
        bool uses_x = false;
        for (int a = 0; a < u.n_aliases; ++a) {
            uses_x = uses_x || t->src[1] == u.aliases[a];
        }
        for (int j2 = j + 1; uses_x && j2 < std::min(j + 4, cgraph->n_nodes); ++j2) {
            const ggml_tensor * g = cgraph->nodes[j2];
            if ((g->op == GGML_OP_GLU || g->op == GGML_OP_ADD) && (g->src[0] == t || g->src[1] == t) && overlaps(g, mm)) {
                out_aliases_in = true;
            }
        }
    }
    const int64_t K     = u.K;
    const int64_t ncols = u.ncols;
    const ggml_type wtype = u.wtype;
    int64_t ne0_padded = 0;
    ggml_cuda_q8_1_layout layout = GGML_CUDA_Q8_1_AOS;
    if (K % n != 0 || !ggml_cuda_fwht_quantize_supported(n, K) || (signs && signs->ne[0] != K)) {
        return 0;
    }
    if (n > 2048 && !pq2_enabled) {
        return 0; // 4096-wide fused transforms go with the PQ2_0 switch
    }

    // same (type, ncols, ids) -> layout and padding as ggml_cuda_mul_mat_vec_q
    layout     = ggml_cuda_q8_1_layout_host(wtype, (int) ncols, false);
    if (layout != GGML_CUDA_Q8_1_AOS && layout != GGML_CUDA_Q8_1_PT && layout != GGML_CUDA_Q8_1_PT8 && layout != GGML_CUDA_Q8_1_SOA_ISUM &&
            layout != GGML_CUDA_Q8_1_PQ2) {
        return 0;
    }
    ne0_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    if (layout == GGML_CUDA_Q8_1_SOA_ISUM) {
        ne0_padded = GGML_PAD(ne0_padded, GGML_CUDA_PTQ1_K_PAD);
    }
    if (ne0_padded % n != 0) {
        return 0; // the fused quantizer writes pad blocks in transform-width units
    }
    const size_t q8_bytes = (size_t) (ggml_cuda_q8_1_layout_cols(layout, ncols) * ne0_padded) * sizeof(block_q8_1) / QK8_1;
    void * out = mm->data;
    if (out_aliases_in) {
        auto blk = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
        out = blk->get();
        ctx.fwht_q8().held.push_back(std::move(blk));
    } else if ((int64_t) q8_bytes > (int64_t) ggml_nbytes(mm)) {
        return 0; // the quantized rows must fit in the F32 output allocation
    }

    fwht_quantize_row_q8_1_cuda(x->data, x->type, signs ? (const float *) signs->data : nullptr, n,
                                out, layout, K, ne0_padded, ncols, ctx.stream());

    ggml_cuda_fwht_q8 e;
    e.layout = layout;
    e.ne0    = ne0_padded;
    e.ncols  = ncols;
    e.data   = out;
    for (int a = 0; a < u.n_aliases; ++a) {
        ctx.fwht_q8().set(u.aliases[a], e);
    }
    return consumed;
}

// GDN conv chain (on by default, GGML_CUDA_GDN_FUSION=0 disables it). For n_t tokens of one sequence (a decode step, n_t = 1, or a
// speculative verify step, n_t = 2..GGML_CUDA_GDN_CONV_MAX_TOKENS), a hybrid-model gated delta net layer runs these
// launch-bound kernels between the qkv projection and the GDN op:
//   GET_ROWS(conv cache, s_copy) -> RESHAPE -> CONCAT(state, qkv^T)
//   -> CPY(window -> conv cache row), once, or once per rollback snapshot (1 + n_rs_seq rows, #379 batches them)
//   -> SSM_CONV + SILU -> L2_NORM(q/k heads of the SILU output)
// ggml_cuda_ssm_conv_gdn_fused computes all of them in one launch with the same arithmetic per element (bit-identical
// outputs). The GET_ROWS is skipped where it stands and registered under its CONCAT (the conv cache is read there
// instead: nothing in between may write the cache or the ids); the CONCAT launches the fused kernel and marks the CPYs,
// SSM_CONV, SILU and L2_NORM done. The CONCAT and SSM_CONV outputs are never materialised, so they must have no other
// readers, and every node evaluated between the CONCAT and the L2_NORM (after the fused launch instead of before parts
// of it) must not touch any memory the fused kernel reads or writes. Megakernel-style launch removal in the spirit of
// Hazy Research's "no bubbles" low-latency decode work, applied as a graph-level fusion rather than a persistent kernel.
static bool ggml_cuda_gdn_fusion_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_GDN_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

struct ggml_cuda_gdn_conv_plan {
    int                 i_gather = -1;
    int                 n_done   = 0;
    int                 i_done[GGML_CUDA_GDN_CONV_MAX_SNAP] = {};
    int                 i_conv   = -1; // the SILU is i_conv + 1
    int                 i_l2     = -1;
    const ggml_tensor * gather   = nullptr;
    ggml_cuda_ssm_conv_gdn_fused_args args;
};

struct ggml_cuda_byte_range {
    uintptr_t beg = 0;
    uintptr_t end = 0;
};

static ggml_cuda_byte_range ggml_cuda_tensor_range(const ggml_tensor * t) {
    ggml_cuda_byte_range r;
    r.beg = (uintptr_t) t->data;
    r.end = r.beg + (t->data ? ggml_nbytes(t) : 0);
    return r;
}

static bool ggml_cuda_ranges_overlap(const ggml_cuda_byte_range & a, const ggml_cuda_byte_range & b) {
    return a.beg < a.end && b.beg < b.end && a.beg < b.end && b.beg < a.end;
}

static int ggml_cuda_find_node(const ggml_cgraph * cgraph, const ggml_tensor * t, int from, int to) {
    for (int j = std::max(from, 0); j < to; ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// readers that touch data: upstream's state code leaves an empty view on every gathered state row
static int ggml_cuda_data_use_count(const ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * t = cgraph->nodes[node_idx];
    int n = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (u->src[s] == t && !ggml_is_empty(u)) {
                ++n;
            }
        }
    }
    return n;
}

// the gathered row itself, or the whole-row view upstream's state code puts on top of it
static const ggml_tensor * ggml_cuda_skip_whole_view(const ggml_tensor * t) {
    const ggml_tensor * src = t ? t->src[0] : nullptr;
    if (t && t->op == GGML_OP_VIEW && src && t->data == src->data && ggml_are_same_shape(t, src) && t->nb[1] == src->nb[1]) {
        return src;
    }
    return t;
}

static bool ggml_cuda_gdn_conv_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int ic,
                                     ggml_cuda_gdn_conv_plan & p) {
    const int n_nodes = cgraph->n_nodes;
    const ggml_tensor * cc = cgraph->nodes[ic];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 ||
            (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(cc) || cc->ne[2] != 1 || cc->ne[3] != 1) {
        return false;
    }

    // conv state: RESHAPE(GET_ROWS(cache, ids)) of one cache row, [d_conv - 1, C], maybe with a view in between
    const ggml_tensor * s0 = cc->src[0];
    const ggml_tensor * sv = s0 ? s0->src[0] : nullptr;
    const ggml_tensor * gr = ggml_cuda_skip_whole_view(sv);
    if (!s0 || s0->op != GGML_OP_RESHAPE || s0->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t d_conv = s0->ne[0] + 1;
    const int64_t C      = cc->ne[1];
    const int64_t n_t    = cc->ne[0] - (d_conv - 1);
    if (d_conv < 3 || d_conv > 5 || C > INT_MAX / 8 || n_t < 1 || n_t > GGML_CUDA_GDN_CONV_MAX_TOKENS) {
        return false;
    }
    if ((s0->flags & GGML_TENSOR_FLAG_OUTPUT) || (sv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (gr && (gr->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return false;
    }
    if (s0->ne[1] != C || !gr || gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
            (gr->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(gr) || gr->ne[0] != (d_conv - 1) * C ||
            ggml_nrows(gr) != 1) {
        return false;
    }
    const ggml_tensor * cache = gr->src[0];
    const ggml_tensor * ids   = gr->src[1];
    if (cache->type != GGML_TYPE_F32 || cache->data == nullptr || cache->nb[0] != sizeof(float) ||
            cache->ne[0] != gr->ne[0] || cache->nb[1] % sizeof(float) != 0 || cache->ne[2] != 1 || cache->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->data == nullptr || !ggml_is_contiguous(ids) || ggml_nelements(ids) != 1) {
        return false;
    }
    const int i_gr = ggml_cuda_find_node(cgraph, gr, 0, ic);
    const int i_s0 = ggml_cuda_find_node(cgraph, s0, i_gr + 1, ic);
    if (i_gr < 0 || i_s0 < 0 || ggml_cuda_data_use_count(cgraph, i_gr) != 1 || ggml_node_get_use_count(cgraph, i_s0) != 1) {
        return false;
    }
    if (sv != gr) {
        const int i_sv = ggml_cuda_find_node(cgraph, sv, i_gr + 1, i_s0);
        if (i_sv < 0 || ggml_node_get_use_count(cgraph, i_sv) != 1) {
            return false;
        }
    }

    // new tokens: [n_t, C] (the transposed projection output), token t of channel c at x + t*nb[0] + c*nb[1]
    const ggml_tensor * x = cc->src[1];
    if (x->type != GGML_TYPE_F32 || x->data == nullptr || x->ne[0] != n_t || x->ne[1] != C || x->ne[2] != 1 ||
            x->ne[3] != 1 || x->nb[1] % sizeof(float) != 0 || (n_t > 1 && x->nb[0] % sizeof(float) != 0)) {
        return false;
    }
    const int64_t x_stride     = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t x_tok_stride = n_t > 1 ? (int64_t) (x->nb[0] / sizeof(float)) : 0;

    // the next real nodes: CPYs of d_conv - 1 consecutive conv inputs back into whole cache rows, each row written once
    // (one CPY at a plain step, one per rollback snapshot when the memory keeps n_rs_seq > 0 snapshots)
    const ggml_cuda_byte_range r_cache = ggml_cuda_tensor_range(cache);
    ggml_cuda_byte_range r_dsts[GGML_CUDA_GDN_CONV_MAX_SNAP];
    int n_snap = 0;
    int n_done = 0;
    int i_last_store = ic;
    for (int j = ic + 1; j < n_nodes; ++j) {
        const ggml_tensor * cpy = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(cpy)) {
            continue;
        }
        if (cpy->op != GGML_OP_CPY || cpy->src[0]->op != GGML_OP_VIEW || cpy->src[0]->view_src != cc) {
            break;
        }
        const ggml_tensor * win = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];
        if (n_snap == GGML_CUDA_GDN_CONV_MAX_SNAP || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                (win->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                win->view_offs % sizeof(float) != 0 || win->view_offs / sizeof(float) > (size_t) n_t ||
                win->type != GGML_TYPE_F32 || win->ne[0] != d_conv - 1 || win->ne[1] != C || win->ne[2] != 1 ||
                win->ne[3] != 1 || win->nb[0] != sizeof(float) || win->nb[1] != cc->nb[1] ||
                dst->type != GGML_TYPE_F32 || dst->data == nullptr || !ggml_is_contiguous(dst) ||
                ggml_nelements(dst) != (d_conv - 1) * C) {
            return false;
        }
        const int i_win = ggml_cuda_find_node(cgraph, win, ic + 1, j);
        if (i_win < 0 || ggml_node_get_use_count(cgraph, i_win) != 1) {
            return false;
        }
        const ggml_cuda_byte_range r_dst = ggml_cuda_tensor_range(dst);
        if (r_dst.beg < r_cache.beg || r_dst.end > r_cache.end || (r_dst.beg - r_cache.beg) % cache->nb[1] != 0 ||
                r_dst.end - r_dst.beg != (uintptr_t) cache->ne[0] * sizeof(float)) {
            return false;
        }
        for (int k = 0; k < n_snap; ++k) {
            if (ggml_cuda_ranges_overlap(r_dst, r_dsts[k])) {
                return false;
            }
        }
        r_dsts[n_snap] = r_dst;
        p.i_done[n_done++] = j;
        p.args.snap_offs[n_snap] = (int64_t) ((r_dst.beg - r_cache.beg) / sizeof(float));
        p.args.snap_pos [n_snap] = (int) (win->view_offs / sizeof(float));
        ++n_snap;
        i_last_store = j;
    }

    // Rollback-window conv store (build_conv_state_store with n_rs_seq > 0): ARANGE -> SCALE -> CAST(CPY) -> SET_ROWS
    if (n_snap == 0) {
        int real_idx[4] = { -1, -1, -1, -1 };
        int n_real = 0;
        for (int j = ic + 1; j < n_nodes && n_real < 4; ++j) {
            if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                continue;
            }
            real_idx[n_real++] = j;
        }
        if (n_real == 4) {
            const ggml_tensor * ar = cgraph->nodes[real_idx[0]];
            const ggml_tensor * sc = cgraph->nodes[real_idx[1]];
            const ggml_tensor * ca = cgraph->nodes[real_idx[2]];
            const ggml_tensor * sr = cgraph->nodes[real_idx[3]];
            const ggml_tensor * win = sr->op == GGML_OP_SET_ROWS ? sr->src[0] : nullptr;
            const ggml_tensor * so  = sr->op == GGML_OP_SET_ROWS ? sr->src[1] : nullptr;
            const int64_t K  = sr->op == GGML_OP_SET_ROWS ? sr->ne[1] : 0;
            const int64_t Kw = win ? win->ne[1] : 0;
            if (ar->op == GGML_OP_ARANGE && sc->op == GGML_OP_SCALE && ca->op == GGML_OP_CPY && sr->op == GGML_OP_SET_ROWS &&
                    !(ar->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sc->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !(ca->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sr->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_node_get_use_count(cgraph, real_idx[0]) == 1 &&
                    ggml_node_get_use_count(cgraph, real_idx[1]) == 1 &&
                    ggml_node_get_use_count(cgraph, real_idx[2]) == 2 && // ggml_cast: the node is its own src[1]
                    K >= 2 && Kw == std::min<int64_t>(n_t, K) && Kw >= 1 && Kw <= GGML_CUDA_GDN_CONV_MAX_SNAP &&
                    ar->type == GGML_TYPE_F32 && ar->ne[0] == K && ggml_nrows(ar) == 1 &&
                    ggml_get_op_params_f32(ar, 0) == 0.0f && ggml_get_op_params_f32(ar, 1) == (float) K &&
                    ggml_get_op_params_f32(ar, 2) == 1.0f &&
                    sc->src[0] == ar && sc->type == GGML_TYPE_F32 &&
                    ggml_get_op_params_f32(sc, 0) == -1.0f && ggml_get_op_params_f32(sc, 1) == (float) (K - 1) &&
                    ca->src[0] == sc && ca->src[1] == ca && ca->type == GGML_TYPE_I32 && ggml_is_contiguous(ca) &&
                    so && !(so->flags & GGML_TENSOR_FLAG_OUTPUT) && so->op == GGML_OP_VIEW && so->view_src == ca && so->ne[0] == Kw && ggml_nrows(so) == 1 &&
                    so->nb[0] == sizeof(int32_t) && so->view_offs == (size_t) (K - Kw) * sizeof(int32_t) &&
                    win && !(win->flags & GGML_TENSOR_FLAG_OUTPUT) && win->op == GGML_OP_VIEW && win->view_src == cc && win->type == GGML_TYPE_F32 &&
                    win->ne[0] == d_conv - 1 && win->ne[2] == C && win->ne[3] == 1 &&
                    win->nb[0] == sizeof(float) && win->nb[1] == sizeof(float) && win->nb[2] == cc->nb[1] &&
                    win->view_offs == (size_t) (n_t - (Kw - 1)) * sizeof(float) &&
                    sr->type == GGML_TYPE_F32 && sr->data != nullptr &&
                    sr->ne[0] == d_conv - 1 && sr->ne[2] == C && sr->ne[3] == 1 &&
                    sr->nb[0] == sizeof(float) && sr->nb[2] == (size_t) (d_conv - 1) * sizeof(float) &&
                    sr->nb[1] % cache->nb[1] == 0) {
                const int i_win = ggml_cuda_find_node(cgraph, win, ic + 1, real_idx[3]);
                const int i_so  = ggml_cuda_find_node(cgraph, so,  ic + 1, real_idx[3]);
                bool rows_ok = i_win >= 0 && ggml_node_get_use_count(cgraph, i_win) == 1 &&
                               i_so  >= 0 && ggml_node_get_use_count(cgraph, i_so)  == 1 &&
                               ggml_node_get_use_count(cgraph, ic) == 2;
                for (int w_idx = 0; rows_ok && w_idx < (int) Kw; ++w_idx) {
                    const int64_t slot = (Kw - 1) - w_idx;
                    ggml_cuda_byte_range r_dst;
                    r_dst.beg = (uintptr_t) sr->data + (size_t) slot * sr->nb[1];
                    r_dst.end = r_dst.beg + (size_t) C * (d_conv - 1) * sizeof(float);
                    if (r_dst.beg < r_cache.beg || r_dst.end > r_cache.end ||
                            (r_dst.beg - r_cache.beg) % cache->nb[1] != 0 ||
                            r_dst.end - r_dst.beg != (uintptr_t) cache->ne[0] * sizeof(float)) {
                        rows_ok = false;
                        break;
                    }
                    for (int k = 0; k < w_idx; ++k) {
                        if (ggml_cuda_ranges_overlap(r_dst, r_dsts[k])) {
                            rows_ok = false;
                            break;
                        }
                    }
                    r_dsts[w_idx] = r_dst;
                    p.args.snap_offs[w_idx] = (int64_t) ((r_dst.beg - r_cache.beg) / sizeof(float));
                    p.args.snap_pos [w_idx] = (int) (n_t - (Kw - 1) + w_idx);
                }
                if (rows_ok) {
                    n_snap = (int) Kw;
                    for (int k = 0; k < 4; ++k) {
                        p.i_done[n_done++] = real_idx[k];
                    }
                    i_last_store = real_idx[3];
                }
            }
        }
        if (n_snap == 0) {
            return false;
        }
    } else if (ggml_node_get_use_count(cgraph, ic) != n_snap + 1) {
        return false;
    }

    // SSM_CONV(concat) followed by its SILU
    int i_conv = -1;
    for (int j = i_last_store + 1; j < n_nodes - 1 && j < i_last_store + 64; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SSM_CONV && cgraph->nodes[j]->src[0] == cc) {
            i_conv = j;
            break;
        }
    }
    if (i_conv < 0) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[i_conv];
    const ggml_tensor * silu = cgraph->nodes[i_conv + 1];
    const ggml_tensor * w    = conv->src[1];
    if (conv->type != GGML_TYPE_F32 || (conv->flags & GGML_TENSOR_FLAG_OUTPUT) || conv->ne[0] != C ||
            conv->ne[1] != n_t || conv->ne[2] != 1 || ggml_node_get_use_count(cgraph, i_conv) != 1 ||
            w->type != GGML_TYPE_F32 || w->data == nullptr || w->ne[0] != d_conv || w->ne[1] != C ||
            w->nb[0] != sizeof(float) || w->nb[1] % sizeof(float) != 0 ||
            silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv ||
            silu->type != GGML_TYPE_F32 || (silu->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(silu) ||
            !ggml_are_same_shape(silu, conv)) {
        return false;
    }

    // L2_NORM over rows of a leading view of each token's SILU output (the q and k heads)
    int i_l2 = i_conv + 2;
    while (i_l2 < n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i_l2])) {
        ++i_l2;
    }
    if (i_l2 >= n_nodes) {
        return false;
    }
    const ggml_tensor * l2  = cgraph->nodes[i_l2];
    const ggml_tensor * qkv = l2->src[0];
    if (l2->op != GGML_OP_L2_NORM || l2->type != GGML_TYPE_F32 || (l2->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(l2) || qkv->op != GGML_OP_VIEW || qkv->view_src != silu || qkv->view_offs != 0 ||
            !ggml_are_same_shape(qkv, l2) || qkv->nb[0] != sizeof(float) ||
            qkv->nb[1] != qkv->ne[0] * sizeof(float) || qkv->ne[2] != n_t || qkv->ne[3] != 1 ||
            (n_t > 1 && qkv->nb[2] != silu->nb[1])) {
        return false;
    }
    const int64_t row_len = qkv->ne[0];
    const int64_t n_l2    = qkv->ne[0] * qkv->ne[1];
    float eps;
    memcpy(&eps, l2->op_params, sizeof(float));
    if (row_len % WARP_SIZE != 0 || row_len >= 1024 || C % row_len != 0 || n_l2 > C || eps < 0.0f ||
            ((d_conv - 1 + 2*n_t)*row_len + n_t)*sizeof(float) > 48*1024) {
        return false;
    }

    // memory: outputs against inputs (the SILU may overwrite the new tokens in place, element for element)
    const uintptr_t x_span = (uintptr_t) ((n_t - 1) * x_tok_stride * sizeof(float) + (C - 1) * x->nb[1] + sizeof(float));
    const ggml_cuda_byte_range r_x    = { (uintptr_t) x->data, (uintptr_t) x->data + x_span };
    const ggml_cuda_byte_range r_w    = ggml_cuda_tensor_range(w);
    const ggml_cuda_byte_range r_ids  = ggml_cuda_tensor_range(ids);
    const ggml_cuda_byte_range r_y    = ggml_cuda_tensor_range(silu);
    const ggml_cuda_byte_range r_l2   = ggml_cuda_tensor_range(l2);
    const bool y_in_place  = silu->data == x->data && x_stride == 1 && (n_t == 1 || x_tok_stride == C);
    const bool l2_in_place = l2->data   == x->data && x_stride == 1 && n_t == 1;
    if ((!y_in_place && ggml_cuda_ranges_overlap(r_y, r_x)) || ggml_cuda_ranges_overlap(r_y, r_cache) ||
            ggml_cuda_ranges_overlap(r_y, r_w) || ggml_cuda_ranges_overlap(r_y, r_ids) || ggml_cuda_ranges_overlap(r_y, r_l2) ||
            (!l2_in_place && ggml_cuda_ranges_overlap(r_l2, r_x)) || ggml_cuda_ranges_overlap(r_l2, r_cache) ||
            ggml_cuda_ranges_overlap(r_l2, r_w) || ggml_cuda_ranges_overlap(r_l2, r_ids)) {
        return false;
    }
    for (int k = 0; k < n_snap; ++k) {
        if (ggml_cuda_ranges_overlap(r_dsts[k], r_x) || ggml_cuda_ranges_overlap(r_dsts[k], r_w) ||
                ggml_cuda_ranges_overlap(r_dsts[k], r_ids)) {
            return false;
        }
    }

    // between the GET_ROWS and the CONCAT nothing may write the cache or the ids (the read moves to the CONCAT)
    for (int j = i_gr + 1; j < ic; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        const ggml_cuda_byte_range r = ggml_cuda_tensor_range(t);
        if (ggml_cuda_ranges_overlap(r, r_cache) || ggml_cuda_ranges_overlap(r, r_ids)) {
            return false;
        }
    }
    // nodes evaluated after the fused launch instead of before parts of it. The SILU and L2_NORM outputs are written
    // early (at the CONCAT instead of at their own nodes), so no node in between may write or read their memory (the
    // allocator may lend it out until those nodes run); the cache rows, weights and ids must not be written either,
    // and the cache must not be read. The new tokens are read at the CONCAT position as before, and the CONCAT and
    // SSM_CONV buffers are never written by the fused launch, so nodes in between may reuse that memory freely.
    for (int j = ic + 1; j < i_l2; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (j <= i_last_store || j == i_conv || j == i_conv + 1 || ggml_cuda_is_view_or_noop(t)) {
            continue; // (ic, i_last_store] holds only the conv-state store chain and its views
        }
        const ggml_cuda_byte_range r = ggml_cuda_tensor_range(t);
        for (const ggml_cuda_byte_range & o : { r_y, r_l2, r_cache, r_w, r_ids }) {
            if (ggml_cuda_ranges_overlap(r, o)) {
                return false;
            }
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == nullptr) {
                continue;
            }
            const ggml_cuda_byte_range rs = ggml_cuda_tensor_range(t->src[s]);
            for (const ggml_cuda_byte_range & o : { r_y, r_l2, r_cache }) {
                if (ggml_cuda_ranges_overlap(rs, o)) {
                    return false;
                }
            }
        }
    }
    // concurrent streams would run other nodes alongside
    for (const auto & [fork_node, event] : ctx.stream_context().concurrent_events) {
        GGML_UNUSED(fork_node);
        for (const ggml_tensor * t : { gr, cc, conv, silu, l2 }) {
            if (event.stream_mapping.find(t) != event.stream_mapping.end()) {
                return false;
            }
        }
        for (int k = 0; k < n_done; ++k) {
            if (event.stream_mapping.find(cgraph->nodes[p.i_done[k]]) != event.stream_mapping.end()) {
                return false;
            }
        }
    }

    p.i_gather = i_gr;
    p.n_done   = n_done;
    p.i_conv   = i_conv;
    p.i_l2     = i_l2;
    p.gather   = gr;

    ggml_cuda_ssm_conv_gdn_fused_args & a = p.args;
    a.cache        = (const float *) cache->data;
    a.ids          = (const int32_t *) ids->data;
    a.row_stride   = (int64_t) (cache->nb[1] / sizeof(float));
    a.x            = (const float *) x->data;
    a.x_stride     = x_stride;
    a.x_tok_stride = x_tok_stride;
    a.w            = (const float *) w->data;
    a.w_stride     = (int) (w->nb[1] / sizeof(float));
    a.cache_dst    = (float *) cache->data;
    a.n_snap       = n_snap;
    a.y            = (float *) silu->data;
    a.l2           = (float *) l2->data;
    a.n_l2         = (int) n_l2;
    a.n_channels   = (int) C;
    a.n_t          = (int) n_t;
    a.row_len      = (int) row_len;
    a.d_conv       = (int) d_conv;
    a.eps          = eps;
    return true;
}

// at the conv-state GET_ROWS: skip it when its CONCAT will run the fused chain
bool ggml_cuda_try_gdn_conv_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_cuda_gdn_fusion_enabled() || !GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    for (int j = node_idx + 1; j < cgraph->n_nodes && j < node_idx + 128; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_CONCAT || t->src[0] == nullptr || t->src[0]->op != GGML_OP_RESHAPE ||
                ggml_cuda_skip_whole_view(t->src[0]->src[0]) != gr) {
            continue;
        }
        ggml_cuda_gdn_conv_plan p;
        if (!ggml_cuda_gdn_conv_match(ctx, cgraph, j, p) || p.i_gather != node_idx) {
            return false;
        }
        ctx.gdn_conv().gathers[t] = gr;
        return true;
    }
    return false;
}

// at the CONCAT whose GET_ROWS was skipped: one launch for the chain
bool ggml_cuda_try_gdn_conv_fused(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    auto & reg = ctx.gdn_conv();
    const ggml_tensor * cc = cgraph->nodes[node_idx];
    const auto it = reg.gathers.find(cc);
    if (it == reg.gathers.end()) {
        return false;
    }
    ggml_cuda_gdn_conv_plan p;
    if (!ggml_cuda_gdn_conv_match(ctx, cgraph, node_idx, p) || p.gather != it->second) {
        // not expected (the match is a pure function of the graph): materialise the skipped gather, run unfused
        ggml_cuda_op_get_rows(ctx, const_cast<ggml_tensor *>(it->second));
        return false;
    }
    ggml_cuda_ssm_conv_gdn_fused(ctx, p.args);
    ctx.fusion_stats.gdn_conv++;
    for (int k = 0; k < p.n_done; ++k) {
        reg.done.insert(cgraph->nodes[p.i_done[k]]);
    }
    reg.done.insert(cgraph->nodes[p.i_conv]);
    reg.done.insert(cgraph->nodes[p.i_conv + 1]);
    reg.done.insert(cgraph->nodes[p.i_l2]);
    return true;
}

// GET_ROWS and let the kernel index the cache row directly. Single-sequence only: with several
// sequences a gathered row may alias a row another sequence writes in the same op.
// GGML_CUDA_GDN_GATHER_FUSION=0 disables it. The registration lives in the evaluating context
// (ctx.gdn_gathers()), so concurrent contexts or threads never see each other's skips.
bool ggml_cuda_try_gdn_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const bool disabled = getenv("GGML_CUDA_GDN_GATHER_FUSION") != nullptr &&
                                 atoi(getenv("GGML_CUDA_GDN_GATHER_FUSION")) == 0;
    if (disabled) {
        return false;
    }
    const ggml_tensor * gr = cgraph->nodes[node_idx];
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_is_contiguous(gr)) {
        return false;
    }
    const ggml_tensor * cache = gr->src[0];
    const ggml_tensor * ids   = gr->src[1];
    if (cache->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || cache->data == nullptr || ids->data == nullptr ||
        cache->nb[0] != sizeof(float) || cache->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(ids) ||
        ids->ne[0] != 1 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        gr->ne[1] != 1 || gr->ne[2] != 1 || gr->ne[3] != 1 || gr->ne[0] != cache->ne[0]) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, node_idx) != 1) {
        return false;
    }
    const ggml_tensor * cur = gr;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->op == GGML_OP_GATED_DELTA_NET || n->op == GGML_OP_GATED_DELTA_NET_REPLAY) && n->src[5] == cur) {
            const ggml_tensor * v = n->src[2];
            const int64_t       D = v->ne[0] * v->ne[0] * v->ne[1];
            if (gr->ne[0] != D || v->ne[3] != 1 || ggml_nelements(cur) != D) {
                return false;
            }
            // ggml-alloc sees the GET_ROWS as the last reader of ids, so a later node can reuse ids memory before the GDN kernel reads it
            const char * ids_beg = (const char *) ids->data;
            const char * ids_end = ids_beg + ggml_nbytes(ids);

            // the same hazard applies to the gathered-from state cache: skipping the GET_ROWS removes its
            // only visible reader too, so a later node may reuse the cache's memory while the GDN kernel
            // still reads it through gather.base. that is what happens when the state cache is a copy in
            // a reusable compute buffer (e.g. the host copy made by the scheduler with --no-kv-offload).
            const char * cache_beg = (const char *) cache->data;
            const char * cache_end = cache_beg + ggml_nbytes(cache);

            for (int k = node_idx + 1; k <= j; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                const char *        b = (const char *) t->data;
                if (b == nullptr || ggml_cuda_is_view_or_noop(t)) {
                    continue; // a view writes nothing (the replay records are a view of the same cache)
                }
                if (b < ids_end && ids_beg < b + ggml_nbytes(t)) {
                    return false;
                }
                if (b < cache_end && cache_beg < b + ggml_nbytes(t)) {
                    return false;
                }
            }

            // a cache living in a reusable compute buffer can be overwritten by any later node
            if (cache->buffer && ggml_backend_buffer_get_usage(cache->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
                return false;
            }

            // on a concurrent stream, other nodes can run at the same time as the GDN op
            for (const auto & [fork_node, event] : ctx.stream_context().concurrent_events) {
                if (event.stream_mapping.find(n) != event.stream_mapping.end()) {
                    return false;
                }
            }
            ggml_cuda_gated_delta_net_gather gather;
            gather.base       = (const float *) cache->data;
            gather.ids        = (const int32_t *) ids->data;
            gather.row_stride = (int64_t) (cache->nb[1] / sizeof(float));
            ctx.gdn_gathers().set(n, gather);
            return true;
        }
        if (n->op == GGML_OP_RESHAPE && n->src[0] == cur) {
            if (ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            cur = n;
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == cur || (n->view_src != nullptr && n->view_src == gr)) {
                return false;
            }
        }
    }
    return false;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

#ifndef GGML_USE_MUSA
// match gated_delta_net_replay + the CPY of its base state + the SET_ROWS of its update records into the cache
static int ggml_cuda_try_gdn_replay_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_replay_fused & fused) {
    static const bool disabled = getenv("GGML_CUDA_GDN_REPLAY_FUSION") != nullptr &&
                                 atoi(getenv("GGML_CUDA_GDN_REPLAY_FUSION")) == 0;
    if (disabled) {
        return 0;
    }
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET_REPLAY || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * src_v    = gdn->src[2];
    const int64_t       S_v      = src_v->ne[0];
    const int64_t       H        = src_v->ne[1];
    const int64_t       n_tokens = src_v->ne[2];
    const int64_t       n_seqs   = src_v->ne[3];
    const int64_t       K        = ggml_get_op_params_i32(gdn, 0);
    const int64_t       D        = S_v * S_v * H;
    const int64_t       R        = H * (2 * S_v + 1);
    if (K <= 1) {
        return 0;
    }
    const size_t base_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);
    const size_t rec_off  = base_off + ggml_row_size(GGML_TYPE_F32, D * n_seqs);

    const ggml_tensor * cpy  = nullptr;
    const ggml_tensor * sr   = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && (cpy == nullptr || sr == nullptr); ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if ((n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        if (n->op == GGML_OP_CPY && cpy == nullptr) {
            cpy = n;
        } else if (n->op == GGML_OP_SET_ROWS && sr == nullptr) {
            sr = n;
        } else {
            return 0;
        }
        skip = j - node_idx;
    }
    if (cpy == nullptr || sr == nullptr) {
        return 0;
    }

    const ggml_tensor * cs = cpy->src[0];
    const ggml_tensor * cd = cpy->src[1];
    if (cs->op != GGML_OP_VIEW || cs->view_src != gdn || cs->view_offs != base_off || !ggml_is_contiguous(cs) ||
        (cs->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_nelements(cs) != D * n_seqs || cd->type != GGML_TYPE_F32 || cd->data == nullptr ||
        !ggml_is_contiguous(cd)) {
        return 0;
    }

    const ggml_tensor * rs = sr->src[0];
    const ggml_tensor * ri = sr->src[1];
    if (rs->op != GGML_OP_VIEW || rs->view_src != gdn || rs->view_offs != rec_off || !ggml_is_contiguous(rs) ||
        (rs->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        rs->ne[0] != R * (K - 1) || ggml_nrows(rs) != n_seqs || sr->type != GGML_TYPE_F32 || sr->data == nullptr ||
        sr->ne[0] != R * (K - 1) || sr->nb[0] != sizeof(float) || sr->nb[1] % sizeof(float) != 0 ||
        sr->ne[2] != n_seqs || sr->ne[3] != 1 || sr->nb[2] % sizeof(float) != 0 ||
        ri->type != GGML_TYPE_I64 || ggml_nelements(ri) != n_seqs || !ggml_is_contiguous(ri) || ri->data == nullptr ||
        (ri->buffer && ggml_backend_buffer_is_host(ri->buffer))) {
        return 0;
    }

    const ggml_backend_buffer_t cd_buf = cd->view_src ? cd->view_src->buffer : cd->buffer;
    const ggml_backend_buffer_t sr_buf = sr->view_src ? sr->view_src->buffer : sr->buffer;
    if ((cd_buf && ggml_backend_buffer_get_usage(cd_buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
        (sr_buf && ggml_backend_buffer_get_usage(sr_buf) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return 0;
    }

    // the kernel writes the cache rows while other blocks still read: each sequence may only read its own output rows,
    // or rows that nothing overwrites
    const ggml_tensor * st = gdn->src[5];
    const ggml_tensor * rc = gdn->src[6];
    const bool st_own = st->data == cd->data && st->nb[3] == D * sizeof(float);
    const bool rc_own = rc->data == sr->data && rc->nb[1] == sr->nb[1] && (n_seqs == 1 || rc->nb[2] == sr->nb[2]);
    const ggml_cuda_byte_range r_cd = ggml_cuda_tensor_range(cd);
    const ggml_cuda_byte_range r_sr = ggml_cuda_tensor_range(sr);
    const ggml_cuda_byte_range r_st = ggml_cuda_tensor_range(st);
    const ggml_cuda_byte_range r_rc = ggml_cuda_tensor_range(rc);
    if ((!st_own && ggml_cuda_ranges_overlap(r_st, r_cd)) || (!rc_own && ggml_cuda_ranges_overlap(r_rc, r_sr)) ||
        ggml_cuda_ranges_overlap(r_st, r_sr) || ggml_cuda_ranges_overlap(r_rc, r_cd)) {
        return 0;
    }

    // verify nothing else reads the skipped base/record tail of gdn
    const int i_cs = ggml_cuda_find_node(cgraph, cs, node_idx + 1, node_idx + skip + 1);
    const int i_rs = ggml_cuda_find_node(cgraph, rs, node_idx + 1, node_idx + skip + 1);
    if (i_cs < 0 || i_rs < 0 || ggml_node_get_use_count(cgraph, i_cs) != 1 ||
        ggml_node_get_use_count(cgraph, i_rs) != 1) {
        return 0;
    }
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * u = cgraph->nodes[j];
        if (u == cs || u == rs) {
            continue;
        }
        bool refs_gdn = u->view_src == gdn;
        for (int s = 0; !refs_gdn && s < GGML_MAX_SRC; ++s) {
            refs_gdn = u->src[s] == gdn;
        }
        if (refs_gdn && (u->op != GGML_OP_VIEW || u->view_src != gdn || u->view_offs + ggml_nbytes(u) > base_off)) {
            return 0;
        }
    }

    fused.base           = (float *) cd->data;
    fused.rec            = (float *) sr->data;
    fused.rec_rows       = (const int64_t *) ri->data;
    fused.rec_row_stride = (int64_t) (sr->nb[1] / sizeof(float));
    fused.rec_seq_stride = (int64_t) (sr->nb[2] / sizeof(float));
    return skip;
}
#endif // GGML_USE_MUSA

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// the evaluating context's q8 rows registry, set while a graph is evaluated; lets the fusion memory check see that an input's
// quantized rows live in a pool block and not in the tensor's own buffer
thread_local const ggml_cuda_fwht_q8_context * g_fwht_q8_ctx = nullptr;

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias,
                                                 const bool          allow_exact_alias) {
    // An exact alias is a destination that shares the base pointer, type and
    // contiguous layout of a source, i.e. element k of the destination is
    // element k of the source. Fusions whose kernels are elementwise within the
    // unit they parallelize over can opt into accepting those; a partial
    // overlap is still rejected for everyone.
    auto is_exact_alias = [&](const ggml_tensor * a, const ggml_tensor * b) {
        return allow_exact_alias && a->data == b->data && a->type == b->type &&
               ggml_are_same_shape(a, b) && ggml_is_contiguous(a) && ggml_is_contiguous(b);
    };

    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias))) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_exact_alias(dst, src)) {
                    // the mat-vec reads the q8 rows from a pool block, not from this tensor: overlapping it is harmless
                    if (g_fwht_q8_ctx != nullptr) {
                        const auto it = g_fwht_q8_ctx->entries.find(src);
                        if (it != g_fwht_q8_ctx->entries.end() && it->second.data != src->data) {
                            continue;
                        }
                    }
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// GGML_CUDA_MOE_EP_VERIFY=1: compare against the existing fused reduction (REPEAT/GET_ROWS result input);
// =2: compare against the fully unfused MUL, MUL, VIEW, ADD nodes
static int ggml_cuda_moe_ep_verify_mode() {
    static const int m = getenv("GGML_CUDA_MOE_EP_VERIFY") ? atoi(getenv("GGML_CUDA_MOE_EP_VERIFY")) : 0;
    return m;
}

// GGML_CUDA_MOE_EP_FUSION bit mask: 1 = scale gather into the weighted reduction, 2 = router RMS_NORM+SCALE+MUL, 4 = router matvec + top-k
static int ggml_cuda_moe_ep_bits() {
    static const int bits = getenv("GGML_CUDA_MOE_EP_FUSION") ? atoi(getenv("GGML_CUDA_MOE_EP_FUSION")) : 0;
    return bits;
}
static bool ggml_cuda_moe_ep_fusion_enabled() {
    return (ggml_cuda_moe_ep_bits() & 1) != 0;
}

// REPEAT(w_s [1,n_expert,1] -> [1,n_expert,n_tokens]) -> GET_ROWS(.., ids) -> MUL(experts, .) -> weighted reduction.
// The gather and the repeat only feed the expert-scale MUL, so the reduction kernel can read w_s[ids] directly.
static bool ggml_cuda_match_moe_scale_gather(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match,
        const ggml_tensor *& table,
        const ggml_tensor *& ids) {
    if (node_idx + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rep = cgraph->nodes[node_idx];
    const ggml_tensor * get = cgraph->nodes[node_idx + 1];
    if (rep->op != GGML_OP_REPEAT || get->op != GGML_OP_GET_ROWS || get->src[0] != rep ||
            rep->type != GGML_TYPE_F32 || get->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w_s = rep->src[0];
    ids = get->src[1];
    if (!w_s || !ids || w_s->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_s) || w_s->ne[0] != 1 || w_s->ne[2] != 1 ||
            w_s->ne[3] != 1 || ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 ||
            rep->ne[0] != 1 || rep->ne[1] != w_s->ne[1] || rep->ne[3] != 1 ||
            get->ne[0] != 1 || get->ne[1] != ids->ne[0] || get->ne[2] != ids->ne[1] || get->ne[3] != 1 ||
            rep->ne[2] != ids->ne[1] || !ggml_is_contiguous(rep) || !ggml_is_contiguous(get)) {
        return false;
    }
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, node_idx + 2, match) || match.expert_scale != get) {
        return false;
    }
    const int count = match.node_count + 2;
    std::vector<ggml_op> ops(count);
    for (int j = 0; j < count; ++j) {
        ops[j] = cgraph->nodes[node_idx + j]->op;
    }
    const int output_idx = node_idx + count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, count, ops.data(), &output_idx, 1)) {
        return false;
    }
    table = w_s;
    return true;
}

// gate/up/GLU fusion: the fused MMVQ/MMVF kernels read per-expert pointer tables (ggml_cuda_mm_fusion_args), so
// MUL_MAT_ID nodes with a table may be fused here; ggml_cuda_should_fuse_mul_mat requires both projections to have one
static bool ggml_cuda_can_fuse_subgraph_expert_tables(const struct ggml_cgraph * cgraph, int start_idx,
        std::initializer_list<enum ggml_op> ops, std::initializer_list<int> outputs) {
    const int count = (int) ops.size();
    if (count >= 32 || start_idx + count > cgraph->n_nodes) {
        return false;
    }
    int idxs[32];
    for (int i = 0; i < count; ++i) {
        idxs[i] = start_idx + i;
    }
    return ggml_can_fuse_subgraph_ext_expert_tables(cgraph, idxs, count, ops.begin(), outputs.begin(), (int) outputs.size());
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_cuda_can_fuse_subgraph_expert_tables(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_cuda_can_fuse_subgraph_expert_tables(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        // ik_llama.cpp types: ggml_cuda_try_fuse picks the iqk mat-vec or the MMQ kernel (the generic mat-vec checks reject them)
        const bool iqk = ggml_cuda_is_iqk_type(ffn_up->src[0]->type);
        if (iqk ? (ggml_cuda_iqk_fusion_enabled() && ggml_cuda_should_fuse_mul_mat_any_type(ffn_up, ffn_gate, glu)) :
                  ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type || mul_src->nb[0] != sizeof(float)) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type || add_src->nb[0] != ggml_element_size(add_src)) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD, optionally after the copies of msg, or of cur and msg, from columns of [k, n, T] tensors
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    // the nodes before the CONCAT: none, CONT -> RESHAPE -> RESHAPE for msg, or the same for cur, VIEW and the same for msg
    int n_pre = 0;
    if (cgraph->nodes[i]->op == GGML_OP_CONT) {
        if (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONCAT) {
            n_pre = 3;
        } else if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
            n_pre = 7;
        } else {
            return 0;
        }
    }
    const int ic = i + n_pre;

    if (ic + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[ic + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + ic;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the subgraph without the VIEW of msg, which is a view of a tensor outside of it
    int     idxs[7 + n];
    ggml_op sub_ops[7 + n];
    int     count = 0;

    // the tensors the kernels read cur and msg from
    const ggml_tensor * cur_src = cur;
    const ggml_tensor * msg_src = msg;
    if (n_pre > 0) {
        ggml_tensor ** pre = cgraph->nodes + i;

        // pre[k] copies a [1, n, T] tensor to x, pre[k + 2] is x as the CONCAT input x3
        auto is_copy = [&](int k, const ggml_tensor * x, const ggml_tensor * x3) {
            const ggml_tensor * v = pre[k]->src[0];
            return pre[k]->op == GGML_OP_CONT && pre[k + 1] == x && x->op == GGML_OP_RESHAPE && x->src[0] == pre[k] && pre[k + 2] == x3 &&
                v->ne[0] == 1 && v->ne[1] == ne && v->ne[2] == T &&
                v->nb[1] % sizeof(float) == 0 && v->nb[2] % sizeof(float) == 0;
        };
        // the kernels read cur as it is, so it must be neither msg nor the copy of msg, which is skipped
        if (!is_copy(n_pre - 3, msg, cc->src[1]) || cur == msg || cur == pre[n_pre - 3]) {
            return 0;
        }
        msg_src = pre[n_pre - 3]->src[0];
        if (n_pre == 7) {
            if (!is_copy(0, cur, cc->src[0]) || pre[3] != msg_src || msg_src->op != GGML_OP_VIEW) {
                return 0;
            }
            cur_src = pre[0]->src[0];
        }
        for (int k = 0; k < n_pre; ++k) {
            if (pre[k]->op != GGML_OP_VIEW) {
                idxs[count]    = i + k;
                sub_ops[count] = pre[k]->op;
                count++;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        idxs[count]    = ic + k;
        sub_ops[count] = ops[k];
        count++;
    }

    // dst may be cur where the kernels read cur directly: both kernels read each element of cur before it is overwritten
    const bool in_place = cur_src == cur && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { ic + 3, ic + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, sub_ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_pre + n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }
    // the range check above skips the msg VIEW in the subgraph and sources without an op, so check down and dst against the columns
    for (const ggml_tensor * out : std::initializer_list<const ggml_tensor *>{ down, dst }) {
        if ((n_pre > 0 && ggml_cuda_tensors_overlap(out, msg_src)) || (n_pre == 7 && ggml_cuda_tensors_overlap(out, cur_src))) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur_src, msg_src, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n_pre + n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    // one thread runs the whole sequence of a channel, so it reads all its inputs before it writes any output
    const bool one_run      = cur_in_place || Ts <= 8;
    // with the recurrent states read in place from the cache, past is the cell itself: a thread reads the K - 1 past
    // values of its channel into registers before it stores the new ones at the same addresses, so the exact alias is
    // safe when one thread has the whole sequence
    const bool past_is_cell = one_run && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_CONT:
            return ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// Elementwise chain ("midi-kernel"): collapse a run of consecutive same-shape elementwise
// ops into a single kernel that keeps the value in a register across the whole run. Saves a
// dispatch AND a full HBM round trip per elided op. Typical runs on hybrid MoE graphs are
// SIGMOID->MUL->ADD->ADD, ADD->SOFTPLUS->MUL, CLAMP->DIV, SILU->MUL.
// Returns the number of extra nodes fused (len - 1) or -1 when nothing was fused. Lives in its
// own function (not inline in ggml_cuda_try_fuse) so its locals do not add to that function's
// frame; gcc 13 reported a stringop-overflow false positive in an unrelated fusion there once
// the frame grew.
static int ggml_cuda_fuse_elem_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return -1;
    }
    static bool disable_chain = getenv("GGML_CUDA_FUSE_CHAIN") != nullptr && std::atoi(getenv("GGML_CUDA_FUSE_CHAIN")) == 0;

    auto chain_code = [](const ggml_tensor * t, int & code, float & p0, float & p1) -> bool {
        switch (t->op) {
            case GGML_OP_ADD:   code = TQ_CHAIN_ADD;   return true;
            case GGML_OP_MUL:   code = TQ_CHAIN_MUL;   return true;
            case GGML_OP_DIV:   code = TQ_CHAIN_DIV;   return true;
            case GGML_OP_SCALE: code = TQ_CHAIN_SCALE;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_CLAMP: code = TQ_CHAIN_CLAMP;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_SQR:   code = TQ_CHAIN_SQR;   return true;
            case GGML_OP_UNARY:
                switch (ggml_get_unary_op(t)) {
                    case GGML_UNARY_OP_SILU:     code = TQ_CHAIN_SILU;     return true;
                    case GGML_UNARY_OP_SIGMOID:  code = TQ_CHAIN_SIGMOID;  return true;
                    case GGML_UNARY_OP_SOFTPLUS: code = TQ_CHAIN_SOFTPLUS; return true;
                    case GGML_UNARY_OP_GELU:     code = TQ_CHAIN_GELU;     return true;
                    case GGML_UNARY_OP_RELU:     code = TQ_CHAIN_RELU;     return true;
                    case GGML_UNARY_OP_NEG:      code = TQ_CHAIN_NEG;      return true;
                    default: return false;
                }
            default: return false;
        }
    };

    auto chain_ok_tensor = [](const ggml_tensor * t) -> bool {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };

    tq_chain_desc desc = {};
    const ggml_tensor * head_src = nullptr;
    int len = 0;

    if (!disable_chain) {
        const ggml_tensor * prev = nullptr;
        for (int j = i; j < cgraph->n_nodes && len < TQ_CHAIN_MAX_OPS; ++j) {
            ggml_tensor * nd = cgraph->nodes[j];
            int code = 0; float p0 = 0.0f, p1 = 0.0f;

            if (!chain_ok_tensor(nd) || !chain_code(nd, code, p0, p1)) break;
            if (len > 0 && !ggml_are_same_shape(nd, cgraph->nodes[i])) break;

            const bool binary = (nd->op == GGML_OP_ADD || nd->op == GGML_OP_MUL || nd->op == GGML_OP_DIV);
            const ggml_tensor * a = nd->src[0];
            const ggml_tensor * b = binary ? nd->src[1] : nullptr;

            if (!chain_ok_tensor(a)) break;
            if (binary && !chain_ok_tensor(b)) break;
            // operand may be same-shape, or a single value broadcast over the run
            const bool a_b = chain_ok_tensor(a) && (ggml_are_same_shape(a, nd) || ggml_nelements(a) == 1);
            const bool b_b = !binary || (chain_ok_tensor(b) && (ggml_are_same_shape(b, nd) || ggml_nelements(b) == 1));
            if (!a_b || !b_b) break;

            const ggml_tensor * other = nullptr;
            int chain_lhs = 1;

            if (len == 0) {
                // the value we carry must be a full-size tensor, not the broadcast scalar
                if (ggml_nelements(a) != ggml_nelements(nd)) break;
                head_src = a;
                other    = b;
            } else {
                // must consume the previous node's output
                if (a == prev)              { other = b; chain_lhs = 1; }
                else if (binary && b == prev) { other = a; chain_lhs = 0; }
                else break;
            }

            // The other operand must not be a node this chain elides: those are never written
            // (e.g. t0 = SILU(x); out = MUL(t0, t0) passes the subgraph check because both uses
            // are inside it, but t0->data would be read unset).
            if (other) {
                bool is_intermediate = false;
                for (int k = i; k < j; ++k) {
                    if (cgraph->nodes[k] == other) { is_intermediate = true; break; }
                }
                if (is_intermediate) break;
            }

            desc.bcast[len]         = other ? (ggml_nelements(other) == 1 ? 1 : 0) : 0;
            desc.code[len]          = code;
            desc.other[len]         = other ? (const float *) other->data : nullptr;
            desc.chain_is_lhs[len]  = chain_lhs;
            desc.p0[len]            = p0;
            desc.p1[len]            = p1;
            len++;
            prev = nd;
        }
    }

    if (len >= 2) {
        ggml_tensor * out = cgraph->nodes[i + len - 1];
        ggml_op ops_ch[TQ_CHAIN_MAX_OPS];
        for (int k = 0; k < len; ++k) {
            ops_ch[k] = cgraph->nodes[i + k]->op;
        }
        const int out_ch[1] = { i + len - 1 };

        // A run of same-op ADDs or MULs over same-layout operands, chained through src0, is what
        // the tuned multi-ADD/MUL kernels in ggml_cuda_try_fuse() take, and they are a little
        // faster than the chain kernel for it (MI210, four ADDs over 4096x64 f32: 3.75-3.96 us
        // per run tuned vs 4.0 us chain). Leave that pattern to them.
        {
            bool pure_run = (ops_ch[0] == GGML_OP_ADD || ops_ch[0] == GGML_OP_MUL);
            for (int k = 0; k < len && pure_run; ++k) {
                const ggml_tensor * nd = cgraph->nodes[i + k];
                pure_run = nd->op == ops_ch[0] && !desc.bcast[k] && (k == 0 || desc.chain_is_lhs[k]) &&
                           ggml_are_same_layout(nd->src[1], cgraph->nodes[i]->src[1]);
            }
            if (pure_run) {
                return -1;
            }
        }

        // Aliasing. ggml_cuda_check_fusion_memory_ranges() is not used here on purpose: it
        // vetoes any overlap between the output and an input, and exact in-place aliasing is
        // the common case for this pattern (galloc hands residual adds their input's buffer).
        // Every same-shape operand is read at index i and dst is written at index i after
        // that read, so an output that aliases an operand exactly is safe and must NOT be
        // vetoed. Anything else
        // that overlaps the output is not: a broadcast operand is read at index 0 by every
        // thread, and a same-shape operand at a different offset is read at index i after
        // another thread may already have written it.
        bool alias_veto = false;
        {
            const char * db = (const char *) out->data;
            const size_t dn = ggml_nbytes(out);
            auto overlaps = [&](const void * ptr, size_t n) {
                const char * ob = (const char *) ptr;
                return ob < db + dn && db < ob + n;
            };
            auto exact = [&](const void * ptr, size_t n) {
                return ptr == (const void *) db && n == dn;
            };
            if (overlaps(head_src->data, ggml_nbytes(head_src)) && !exact(head_src->data, ggml_nbytes(head_src))) {
                alias_veto = true;
            }
            for (int k = 0; k < len && !alias_veto; ++k) {
                if (!desc.other[k]) {
                    continue;
                }
                const ggml_tensor * nd = cgraph->nodes[i + k];
                const ggml_tensor * ot = desc.chain_is_lhs[k] ? nd->src[1] : nd->src[0];
                const size_t on = ggml_nbytes(ot);
                if (desc.bcast[k]) {
                    alias_veto |= overlaps(ot->data, on);
                } else {
                    alias_veto |= overlaps(ot->data, on) && !exact(ot->data, on);
                }
            }
        }

        if (!alias_veto &&
            ggml_are_same_shape(out, cgraph->nodes[i]) &&
            ggml_can_fuse_subgraph(cgraph, i, len, ops_ch, out_ch, 1)) {

            desc.n_ops = len;
            ctx.fusion_stats.elem_chain++;
            ggml_cuda_op_elem_chain(ctx, (const float *) head_src->data,
                                    (float *) out->data, ggml_nelements(out), desc);
            return len - 1;   // nodes consumed beyond this one
        }
    }
    return -1;
}

// MoE weighted-expert reduce, as emitted by llm_graph_context::build_moe_ffn:
//     MUL(down_out, router_weights)  ->  n_exp x VIEW  ->  (n_exp - 1) x ADD
// The MUL writes a second full-size [n_embd, n_expert_used, n_tokens] F32 tensor that only
// exists so the add chain can read it back, which at large ubatch is tens of MB written and
// read again per layer. Folding the weighting into the reduction removes that round trip and
// is bit-identical to the unfused sequence.
static bool ggml_cuda_should_fuse_moe_weighted_reduce(const ggml_cgraph * cgraph,
                                                      int                 node_idx,
                                                      int                 n_exp,
                                                      bool &              stage_weights) {
    const ggml_tensor * mul = cgraph->nodes[node_idx];
    const ggml_tensor * x   = mul->src[0];
    const ggml_tensor * w   = mul->src[1];

    stage_weights = false;

    if (!x || !w) {
        return false;
    }

    if (mul->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(mul) || !ggml_is_contiguous(x) || !ggml_are_same_shape(mul, x)) {
        return false;
    }

    const int64_t ne0   = mul->ne[0];
    const int64_t n_tok = mul->ne[2];

    // the router weights must be a per (expert, token) scalar, broadcast along ne0
    if (w->ne[0] != 1 || w->ne[1] != n_exp || w->ne[2] != n_tok || w->ne[3] != 1) {
        return false;
    }

    // one block row per token
    if (n_tok > 65535) {
        return false;
    }

    // n_exp views of the weighted tensor, one per expert slot, in slot order
    for (int e = 0; e < n_exp; ++e) {
        const ggml_tensor * v = cgraph->nodes[node_idx + 1 + e];

        if (v->view_src != mul || v->type != GGML_TYPE_F32) {
            return false;
        }
        if (v->ne[0] != ne0 || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1) {
            return false;
        }
        if (v->nb[0] != mul->nb[0] || v->nb[1] != mul->nb[2]) {
            return false;
        }
        if ((const char *) v->data != (const char *) mul->data + e*mul->nb[1]) {
            return false;
        }
    }

    // left-to-right add chain over those views
    for (int k = 0; k < n_exp - 1; ++k) {
        const ggml_tensor * add = cgraph->nodes[node_idx + 1 + n_exp + k];

        const ggml_tensor * expected_a = (k == 0) ? cgraph->nodes[node_idx + 1] : cgraph->nodes[node_idx + n_exp + k];
        const ggml_tensor * expected_b = cgraph->nodes[node_idx + 2 + k];

        if (add->src[0] != expected_a || add->src[1] != expected_b) {
            return false;
        }
        if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) {
            return false;
        }
        if (add->ne[0] != ne0 || add->ne[1] != n_tok || add->ne[2] != 1 || add->ne[3] != 1) {
            return false;
        }
    }

    // Aliasing. The fused kernel reads x and w while it is writing dst, so anything the
    // graph allocator has placed under dst is a cross-block race. ggml_cuda_check_fusion_
    // memory_ranges is not used here because it ignores sources whose op is GGML_OP_NONE
    // and because it can only reject, while the weights case has a cheap repair.
    const ggml_tensor * dst = cgraph->nodes[node_idx + 2*n_exp - 1];

    if (ggml_cuda_tensors_overlap(dst, x)) {
        return false;
    }

    if (ggml_cuda_tensors_overlap(dst, w)) {
        // The router weights die at the MUL, so the allocator routinely packs the add-chain
        // output over them. They are only n_expert_used*n_tokens floats, so the op snapshots
        // them into pool scratch rather than giving up the fusion.
        if (!ggml_is_contiguous(w)) {
            return false;
        }

        stage_weights = true;
    }

    return true;
}

// try and fuse nodes and return the number of nodes to skip
// extent [first, last byte + 1) of a (possibly strided, non-negative stride) tensor view
static void ggml_cuda_view_extent(const ggml_tensor * t, uintptr_t & beg, uintptr_t & end) {
    size_t span = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        span += (size_t) (t->ne[d] - 1) * t->nb[d];
    }
    beg = (uintptr_t) t->data;
    end = beg + span;
}

// A run of independent F32 -> F32 CPY nodes that share shape and strides (only the data pointers differ), with only
// view nodes in between: the recurrent rollback writes one conv-state snapshot per slot this way. One launch instead
// of one per copy. Returns the number of extra nodes consumed (0: not applicable).
static int ggml_cuda_try_batched_cpy(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    auto matches = [&](const ggml_tensor * n) {
        if (n->op != GGML_OP_CPY || n->src[0]->type != GGML_TYPE_F32 || n->src[1]->type != GGML_TYPE_F32 ||
                (n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_nelements(n->src[0]) > INT_MAX) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (n->src[0]->ne[d] != first->src[0]->ne[d] || n->src[0]->nb[d] != first->src[0]->nb[d] ||
                    n->src[1]->ne[d] != first->src[1]->ne[d] || n->src[1]->nb[d] != first->src[1]->nb[d]) {
                return false;
            }
        }
        return true;
    };
    if (!matches(first)) {
        return 0;
    }

    int idx[CUDA_CPY_BATCH_MAX];
    int n = 0;
    int last = i;
    for (int j = i; j < cgraph->n_nodes && n < CUDA_CPY_BATCH_MAX; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (matches(node)) {
            // independent of the copies before it: no earlier destination overlaps this source or destination
            uintptr_t sb, se, db, de;
            ggml_cuda_view_extent(node->src[0], sb, se);
            ggml_cuda_view_extent(node->src[1], db, de);
            bool ok = true;
            for (int k = 0; k < n && ok; ++k) {
                uintptr_t pb, pe;
                ggml_cuda_view_extent(cgraph->nodes[idx[k]]->src[1], pb, pe);
                ok = (pe <= sb || se <= pb) && (pe <= db || de <= pb);
            }
            if (!ok) {
                break;
            }
            idx[n++] = j;
            last = j;
        } else if (!ggml_cuda_is_view_or_noop(node)) {
            break;
        }
    }
    if (n < 2) {
        return 0;
    }

    ggml_cuda_cpy_batch batch;
    for (int k = 0; k < n; ++k) {
        batch.src[k] = (const char *) cgraph->nodes[idx[k]]->src[0]->data;
        batch.dst[k] = (char *) cgraph->nodes[idx[k]]->src[1]->data;
    }
    ggml_cuda_cpy_f32_batched(*cuda_ctx, first->src[0], first->src[1], batch, n);
    return last - i;
}

// Two consecutive independent F32/F16/BF16 mat-vecs on the same activation (the GDN alpha and beta projections, which
// the fused GDN op consumes raw) as one launch (on by default, GGML_CUDA_GDN_FUSION=0 disables it). Returns the
// number of nodes consumed.
static int ggml_cuda_try_mmvf_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * mm0  = cgraph->nodes[i];
    ggml_tensor * out0 = mm0;
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    const auto check_mm = [&](const ggml_tensor * mm) {
        const ggml_tensor * w = mm ? mm->src[0] : nullptr;
        return mm && mm->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
               !ggml_get_src_scale(mm, 0) && !ggml_get_src_scale(mm, 1) && // the pair kernel reads no scale
               w && w->buffer && ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               ggml_cuda_should_use_mmvf(w, mm->src[1]->type, cc, warp_size, mm->src[1]->ne[1], /*mul_mat_id =*/ false);
    };
    if (!check_mm(mm0)) {
        return 0;
    }

    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    // Elide a redundant contiguous CONT on mm0 (e.g. qwen35 gdn_raw_alpha when alpha is already contiguous)
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CONT) {
        ggml_tensor * c0 = cgraph->nodes[j];
        const ggml_tensor * cs = c0->src[0];
        const int i_cs = cs ? ggml_cuda_find_node(cgraph, cs, i + 1, j) : -1;
        const bool cs_ok = (cs == mm0) || (cs && cs->op == GGML_OP_RESHAPE && cs->src[0] == mm0 &&
                           !(cs->flags & GGML_TENSOR_FLAG_OUTPUT) && i_cs >= 0 &&
                           ggml_node_get_use_count(cgraph, i_cs) == 1);
        if (cs_ok && c0->type == GGML_TYPE_F32 && mm0->type == GGML_TYPE_F32 &&
                !(mm0->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i) == 1 &&
                ggml_nelements(c0) == ggml_nelements(mm0) && ggml_is_contiguous(c0) && ggml_is_contiguous(mm0)) {
            out0 = c0;
            ++j;
        }
    }
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }

#ifndef GGML_USE_MUSA
    // GATED_DELTA_NET_REPLAY gate chain: mm0 (alpha) -> [RESHAPE] -> ADD(dt_bias) -> SOFTPLUS -> MUL(a) -> [RESHAPE],
    // followed by mm1 (beta) -> [RESHAPE] -> SIGMOID -> ... -> GATED_DELTA_NET_REPLAY. Pair mm0+mm1 in one launch and
    // fold the four gate activations into gdn_replay_f32.
    static const bool rpl_raw_on = getenv("GGML_CUDA_GDN_REPLAY_FUSION") == nullptr ||
                                   atoi(getenv("GGML_CUDA_GDN_REPLAY_FUSION")) != 0;
    if (rpl_raw_on && out0 == mm0 && ctx.stream_context().concurrent_events.empty() &&
            cgraph->nodes[j]->op == GGML_OP_ADD && !(mm0->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_node_get_use_count(cgraph, i) == 1 && ggml_is_contiguous(mm0) && mm0->type == GGML_TYPE_F32) {
        int i_add = j;
        const ggml_tensor * a_in = cgraph->nodes[i_add]->src[0];
        bool ok = (a_in == mm0) || (a_in && a_in->op == GGML_OP_RESHAPE && a_in->src[0] == mm0 &&
                   !(a_in->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                   ggml_node_get_use_count(cgraph, ggml_cuda_find_node(cgraph, a_in, i + 1, i_add)) == 1);
        int i_sp  = i_add + 1;
        int i_mul = i_add + 2;
        if (ok && i_mul + 2 < cgraph->n_nodes) {
            const ggml_tensor * add_dt = cgraph->nodes[i_add];
            const ggml_tensor * sp     = cgraph->nodes[i_sp];
            const ggml_tensor * mul_a  = cgraph->nodes[i_mul];
            const ggml_tensor * dt_b   = add_dt->src[1];
            const ggml_tensor * ssm_a  = mul_a->src[1];
            ok = sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && sp->src[0] == add_dt &&
                 mul_a->op == GGML_OP_MUL && mul_a->src[0] == sp &&
                 !(add_dt->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sp->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                 !(mul_a->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                 ggml_node_get_use_count(cgraph, i_add) == 1 && ggml_node_get_use_count(cgraph, i_sp) == 1 &&
                 ggml_node_get_use_count(cgraph, i_mul) == 1 &&
                 dt_b && dt_b->op == GGML_OP_NONE && dt_b->type == GGML_TYPE_F32 && ggml_is_contiguous(dt_b) &&
                 ssm_a && ssm_a->op == GGML_OP_NONE && ssm_a->type == GGML_TYPE_F32 && ggml_is_contiguous(ssm_a);
            int j_mm1 = i_mul + 1;
            const ggml_tensor * g_out = mul_a;
            while (ok && j_mm1 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j_mm1])) {
                if (cgraph->nodes[j_mm1]->src[0] == g_out) {
                    if ((cgraph->nodes[j_mm1]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            ggml_node_get_use_count(cgraph, j_mm1) != 1) {
                        ok = false;
                    }
                    g_out = cgraph->nodes[j_mm1];
                }
                ++j_mm1;
            }
            ggml_tensor * mm1_r = (ok && j_mm1 < cgraph->n_nodes) ? cgraph->nodes[j_mm1] : nullptr;
            ok = ok && check_mm(mm1_r) && mm1_r->src[1] == mm0->src[1] && mm1_r->src[0] != mm0 &&
                 !(mm1_r->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, j_mm1) == 1 &&
                 ggml_are_same_shape(mm0, mm1_r) && ggml_is_contiguous(mm1_r) && mm1_r->type == GGML_TYPE_F32;
            int i_sig = j_mm1 + 1;
            const ggml_tensor * b_in = mm1_r;
            while (ok && i_sig < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i_sig])) {
                if (cgraph->nodes[i_sig]->src[0] == b_in) {
                    if ((cgraph->nodes[i_sig]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            ggml_node_get_use_count(cgraph, i_sig) != 1) {
                        ok = false;
                    }
                    b_in = cgraph->nodes[i_sig];
                }
                ++i_sig;
            }
            const ggml_tensor * sig = (ok && i_sig < cgraph->n_nodes) ? cgraph->nodes[i_sig] : nullptr;
            ok = ok && sig && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                 sig->src[0] == b_in && !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                 ggml_node_get_use_count(cgraph, i_sig) == 1;
            const ggml_tensor * b_out = sig;
            int i_gdn = -1;
            for (int q = i_sig + 1; ok && q < cgraph->n_nodes && q <= i_sig + 12; ++q) {
                const ggml_tensor * t = cgraph->nodes[q];
                if (t->op == GGML_OP_RESHAPE && t->src[0] == b_out) {
                    if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, q) != 1) {
                        ok = false;
                    }
                    b_out = t;
                    continue;
                }
                if (t->op == GGML_OP_GATED_DELTA_NET_REPLAY) {
                    i_gdn = q;
                    break;
                }
            }
            const ggml_tensor * gdn = i_gdn >= 0 ? cgraph->nodes[i_gdn] : nullptr;
            if (ok && gdn && gdn->src[3] == g_out && gdn->src[4] == b_out) {
                const int64_t H        = gdn->src[2]->ne[1];
                const int64_t n_tokens = gdn->src[2]->ne[2];
                const int64_t n_seqs   = gdn->src[2]->ne[3];
                ok = mm0->ne[0] == H && mm0->ne[1] == n_tokens * n_seqs && mm0->ne[2] == 1 && mm0->ne[3] == 1 &&
                     ggml_nelements(dt_b) == H && ggml_nelements(ssm_a) == H;
            } else {
                ok = false;
            }
            if (ok) {
                const ggml_cuda_byte_range r0 = ggml_cuda_tensor_range(mm0);
                const ggml_cuda_byte_range r1 = ggml_cuda_tensor_range(mm1_r);
                const ggml_cuda_byte_range rd = ggml_cuda_tensor_range(dt_b);
                const ggml_cuda_byte_range ra = ggml_cuda_tensor_range(ssm_a);
                ok = !ggml_cuda_ranges_overlap(r0, r1) &&
                     !ggml_cuda_ranges_overlap(rd, r0) && !ggml_cuda_ranges_overlap(rd, r1) &&
                     !ggml_cuda_ranges_overlap(ra, r0) && !ggml_cuda_ranges_overlap(ra, r1);
                for (const ggml_tensor * t : { mm0->src[0], mm1_r->src[0], mm0->src[1] }) {
                    const ggml_cuda_byte_range r = ggml_cuda_tensor_range(t);
                    if (ggml_cuda_ranges_overlap(r, r0) || ggml_cuda_ranges_overlap(r, r1)) {
                        ok = false;
                    }
                }
                // mm0 and mm1_r stay live until gdn reads them as raw gates, also while it writes its own output
                for (int q = j_mm1 + 1; ok && q <= i_gdn; ++q) {
                    const ggml_tensor * t = cgraph->nodes[q];
                    if (t == sig || ggml_cuda_is_view_or_noop(t)) {
                        continue;
                    }
                    const ggml_cuda_byte_range rt = ggml_cuda_tensor_range(t);
                    if (ggml_cuda_ranges_overlap(rt, r0) || ggml_cuda_ranges_overlap(rt, r1) ||
                            ggml_cuda_ranges_overlap(rt, rd) || ggml_cuda_ranges_overlap(rt, ra)) {
                        ok = false;
                    }
                }
                if (ok && ggml_cuda_mul_mat_vec_f_pair(ctx, mm0, mm1_r)) {
                    auto & pre = ctx.fwht_q8().precomputed;
                    pre.insert(add_dt);
                    pre.insert(sp);
                    pre.insert(mul_a);
                    pre.insert(sig);
                    ggml_cuda_gdn_replay_set_raw_gates(ctx.device, gdn, {
                        (const float *) mm0->data,
                        (const float *) mm1_r->data,
                        (const float *) dt_b->data,
                        (const float *) ssm_a->data,
                    });
                    ctx.fusion_stats.gdn_raw_gates++;
                    return j_mm1 - i;
                }
            }
        }
    }
#endif // GGML_USE_MUSA

    ggml_tensor * mm1 = cgraph->nodes[j];
    if (!check_mm(mm1)) {
        return 0;
    }
    if (mm1->src[1] != mm0->src[1] || mm1->src[0] == mm0 || mm1->src[1] == mm0 ||
            mm1->src[0] == out0 || mm1->src[1] == out0) {
        return 0;
    }
    // leave a pair whose second product starts another fusion (bias add, GLU) to that fusion
    int k = j + 1;
    while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
        ++k;
    }
    if (k < cgraph->n_nodes && (cgraph->nodes[k]->op == GGML_OP_ADD || cgraph->nodes[k]->op == GGML_OP_GLU)) {
        return 0;
    }
    const ggml_cuda_byte_range r0 = ggml_cuda_tensor_range(out0);
    const ggml_cuda_byte_range r1 = ggml_cuda_tensor_range(mm1);
    for (const ggml_tensor * t : { mm0->src[0], mm1->src[0], mm0->src[1] }) {
        const ggml_cuda_byte_range r = ggml_cuda_tensor_range(t);
        if (ggml_cuda_ranges_overlap(r, r0) || ggml_cuda_ranges_overlap(r, r1)) {
            return 0;
        }
    }
    if (ggml_cuda_ranges_overlap(r0, r1)) {
        return 0;
    }
    for (const auto & [fork_node, event] : ctx.stream_context().concurrent_events) {
        GGML_UNUSED(fork_node);
        if (event.stream_mapping.find(mm0) != event.stream_mapping.end() ||
                event.stream_mapping.find(out0) != event.stream_mapping.end() ||
                event.stream_mapping.find(mm1) != event.stream_mapping.end()) {
            return 0;
        }
    }
    ggml_tensor dst0 = *mm0;
    dst0.data        = out0->data;
    if (!ggml_cuda_mul_mat_vec_f_pair(ctx, &dst0, mm1)) {
        return 0;
    }
    return j - i;
}

// Whether the Hadamard transform at node i_mm feeds a PTQ1_0 mat-mul (directly or through a reshape of it) within the
// next few nodes. ggml_cuda_try_fwht_q8 fuses those transforms with their q8_1 quantization by default, so the
// norm + transform fusions leave them to it.
static bool ggml_cuda_hadamard_feeds_ptq1(const ggml_cgraph * cgraph, int i_mm) {
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    const ggml_tensor * alias = mm;
    for (int k = i_mm + 1; k < cgraph->n_nodes && k <= i_mm + 8; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_RESHAPE && t->src[0] == mm) {
            alias = t;
            continue;
        }
        if (t->op == GGML_OP_MUL_MAT && (t->src[1] == mm || t->src[1] == alias) && t->src[0] &&
                t->src[0]->type == GGML_TYPE_PTQ1_0) {
            return true;
        }
    }
    return false;
}

// The norm + transform fusions below can also quantize the transformed rows when every use of the transform output
// (node i_mm, width n) is a PQ2_0 mat-vec on the mmvq path over the full row, with a q8_1 layout the fused kernel
// writes: AOS (1 column) or PQ2 (the multi-column path). The mat-vecs then find the rows through ctx.fwht_q8() and
// skip their quantize launch. GGML_CUDA_NORM_FWHT_Q8=0 disables it.
struct ggml_cuda_norm_fwht_q8_plan {
    ggml_cuda_fwht_q8_uses uses;
    ggml_cuda_q8_1_layout  layout = GGML_CUDA_Q8_1_AOS;
    void *                 data   = nullptr;
};

static bool ggml_cuda_norm_fwht_q8_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i_mm,
                                           const int64_t n, const ggml_tensor * const * srcs, const int n_srcs,
                                           const bool force_pool, ggml_cuda_norm_fwht_q8_plan & plan) {
    static const bool disabled = getenv("GGML_CUDA_NORM_FWHT_Q8") != nullptr && atoi(getenv("GGML_CUDA_NORM_FWHT_Q8")) == 0;
    if (disabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    ggml_cuda_fwht_q8_uses & u = plan.uses;
    if (!ggml_cuda_fwht_q8_find_uses(cgraph, i_mm, cc, true, u) ||
            (u.wtype != GGML_TYPE_PQ2_0 && u.wtype != GGML_TYPE_PTQ1_0) || u.K != n ||
            u.K * u.ncols != ggml_nelements(mm) || GGML_PAD(u.K, MATRIX_ROW_PADDING) != u.K) {
        return false;
    }
    plan.layout = ggml_cuda_q8_1_layout_host(u.wtype, (int) u.ncols, false);
    if (plan.layout != GGML_CUDA_Q8_1_AOS && plan.layout != GGML_CUDA_Q8_1_PQ2 && plan.layout != GGML_CUDA_Q8_1_PT &&
            plan.layout != GGML_CUDA_Q8_1_PT8) {
        return false;
    }
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data) {
            return false;
        }
        const char * a0 = (const char *) a->data;
        const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data;
        const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    bool use_pool = force_pool;
    static const bool multicta_enabled = getenv("GGML_CUDA_NORM_FWHT_MULTICTA") == nullptr ||
                                         atoi(getenv("GGML_CUDA_NORM_FWHT_MULTICTA")) != 0;
    const bool check_src_overlap = ggml_nelements(mm) > n || (n > 1024 && multicta_enabled);
    for (int k = 0; k < n_srcs && check_src_overlap && !use_pool; ++k) {
        if (overlaps(mm, srcs[k])) {
            use_pool = true;
        }
    }
    for (int j = i_mm + 1; j < cgraph->n_nodes && !use_pool; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_MUL_MAT) {
            continue;
        }
        bool uses_x = false;
        for (int a = 0; a < u.n_aliases; ++a) {
            uses_x = uses_x || t->src[1] == u.aliases[a];
        }
        for (int j2 = j + 1; uses_x && j2 < std::min(j + 4, cgraph->n_nodes); ++j2) {
            const ggml_tensor * g = cgraph->nodes[j2];
            if ((g->op == GGML_OP_GLU || g->op == GGML_OP_ADD) && (g->src[0] == t || g->src[1] == t) && overlaps(g, mm)) {
                use_pool = true;
            }
        }
    }
    const size_t q8_bytes = (size_t) (ggml_cuda_q8_1_layout_cols(plan.layout, u.ncols) * u.K) * sizeof(block_q8_1) / QK8_1;
    if (use_pool) {
        auto blk = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes);
        plan.data = blk->get();
        ctx.fwht_q8().held.push_back(std::move(blk));
    } else if (q8_bytes <= ggml_nbytes(mm)) {
        plan.data = mm->data;
    } else {
        return false;
    }
    return true;
}

static void ggml_cuda_norm_fwht_q8_register(ggml_backend_cuda_context & ctx,
                                            const ggml_cuda_norm_fwht_q8_plan & plan) {
    ggml_cuda_fwht_q8 e;
    e.layout = plan.layout;
    e.ne0    = plan.uses.K;
    e.ncols  = plan.uses.ncols;
    e.data   = plan.data;
    for (int a = 0; a < plan.uses.n_aliases; ++a) {
        ctx.fwht_q8().set(plan.uses.aliases[a], e);
    }
}

#if !defined(GGML_USE_HIP)
// GDN post-attention gated norm + signed Hadamard rotation + Q8_1 quantization:
// RMS_NORM([128, H, n_t, 1]) -> MUL(ssm_norm[128]) -> SWIGLU_SPLIT(z, normed) -> RESHAPE -> MUL(signs) -> RESHAPE -> MUL_MAT(Hadamard 512)
static int ggml_cuda_try_rms_norm_swiglu_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_NORM_SWIGLU_FWHT_FUSION") != nullptr &&
                                 atoi(getenv("GGML_CUDA_NORM_SWIGLU_FWHT_FUSION")) == 0;
    static const bool vec_rms = getenv("GGML_CUDA_RMS_NORM_VECTOR") == nullptr ||
                                atoi(getenv("GGML_CUDA_RMS_NORM_VECTOR")) != 0;
    if (disabled || !vec_rms || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return 0;
    }
    const ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            rms->ne[0] != 128 || rms->ne[1] < 4 || rms->ne[1] % 4 != 0 || ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    const ggml_tensor * x = rms->src[0];
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, rms) ||
            !ggml_cuda_is_aligned(x, 16) || !ggml_cuda_is_aligned(rms, 16)) {
        return 0;
    }

    int real_idx[5] = { -1, -1, -1, -1, -1 };
    int n_real = 0;
    for (int j = i + 1; j < cgraph->n_nodes && n_real < 5; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return 0;
            }
            continue;
        }
        real_idx[n_real++] = j;
    }
    if (n_real < 4) {
        return 0;
    }
    const ggml_tensor * mul_w = cgraph->nodes[real_idx[0]];
    const ggml_tensor * glu   = cgraph->nodes[real_idx[1]];
    if (mul_w->op != GGML_OP_MUL || glu->op != GGML_OP_GLU ||
            (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, real_idx[0]) != 1 || ggml_node_get_use_count(cgraph, real_idx[1]) != 1) {
        return 0;
    }
    if (mul_w->src[0] != rms && mul_w->src[1] != rms) {
        return 0;
    }
    const ggml_tensor * norm_w = mul_w->src[0] == rms ? mul_w->src[1] : mul_w->src[0];
    if (!norm_w || norm_w->type != GGML_TYPE_F32 || mul_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != 128 || ggml_nrows(norm_w) != 1 || !ggml_are_same_shape(mul_w, rms) ||
            !ggml_cuda_is_aligned(norm_w, 16) || !ggml_cuda_is_aligned(mul_w, 16)) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->src[1] != mul_w || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            !ggml_are_same_shape(glu, rms)) {
        return 0;
    }
    const ggml_tensor * gate_z = glu->src[0];
    if (!gate_z || gate_z->type != GGML_TYPE_F32 || gate_z->nb[0] != sizeof(float) ||
            gate_z->nb[1] != (size_t) rms->ne[0] * sizeof(float) || gate_z->nb[2] % 16 != 0 ||
            (gate_z->ne[3] != 1 && gate_z->nb[3] != gate_z->nb[2] * gate_z->ne[2]) ||
            !ggml_are_same_shape(gate_z, rms) || !ggml_cuda_is_aligned(gate_z, 16)) {
        return 0;
    }

    const int64_t K     = rms->ne[0] * rms->ne[1];
    const int64_t nrows = rms->ne[2] * rms->ne[3];
    int           perm_nk  = 1;
    int           perm_rep = 1;
    int           idx_ms   = real_idx[2];
    int           idx_mm   = real_idx[3];
    const ggml_tensor * post_glu = glu;

    // Optional build_hadamard_input head-group permutation: RESHAPE([128, nk, rep, nrows]) -> PERMUTE(0, 2, 1, 3) -> CONT
    if (cgraph->nodes[real_idx[2]]->op == GGML_OP_CONT) {
        if (n_real < 5) {
            return 0;
        }
        const ggml_tensor * cont_p = cgraph->nodes[real_idx[2]];
        const ggml_tensor * perm   = cont_p->src[0];
        const ggml_tensor * r4d    = perm ? perm->src[0] : nullptr;
        const ggml_tensor * r_in   = r4d  ? r4d->src[0]  : nullptr;
        const int i_perm = perm ? ggml_cuda_find_node(cgraph, perm, real_idx[1] + 1, real_idx[2]) : -1;
        const int i_r4d  = r4d  ? ggml_cuda_find_node(cgraph, r4d,  real_idx[1] + 1, real_idx[2]) : -1;
        const bool r_in_ok = (r_in == glu) || (r_in && r_in->op == GGML_OP_RESHAPE && r_in->src[0] == glu &&
                             ggml_node_get_use_count(cgraph, ggml_cuda_find_node(cgraph, r_in, real_idx[1] + 1, real_idx[2])) == 1);
        if ((cont_p->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, real_idx[2]) != 1 ||
                cont_p->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont_p) ||
                !perm || perm->op != GGML_OP_PERMUTE || i_perm < 0 || ggml_node_get_use_count(cgraph, i_perm) != 1 ||
                !r4d  || r4d->op  != GGML_OP_RESHAPE || i_r4d  < 0 || ggml_node_get_use_count(cgraph, i_r4d)  != 1 ||
                !r_in_ok || r4d->ne[0] != 128 || r4d->ne[3] != nrows ||
                r4d->ne[1] * r4d->ne[2] != rms->ne[1] || r4d->ne[2] <= 1 ||
                perm->ne[0] != 128 || perm->ne[1] != r4d->ne[2] || perm->ne[2] != r4d->ne[1] || perm->ne[3] != nrows ||
                perm->nb[0] != r4d->nb[0] || perm->nb[1] != r4d->nb[2] || perm->nb[2] != r4d->nb[1] || perm->nb[3] != r4d->nb[3] ||
                !ggml_are_same_shape(cont_p, perm)) {
            return 0;
        }
        perm_nk  = (int) r4d->ne[1];
        perm_rep = (int) r4d->ne[2];
        post_glu = cont_p;
        idx_ms   = real_idx[3];
        idx_mm   = real_idx[4];
    }

    const ggml_tensor * mul_s = cgraph->nodes[idx_ms];
    const ggml_tensor * mm    = cgraph->nodes[idx_mm];
    if (mul_s->op != GGML_OP_MUL || mm->op != GGML_OP_MUL_MAT ||
            (mul_s->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, idx_ms) != 1) {
        return 0;
    }
    const ggml_tensor * ms_in = mul_s->src[0];
    const int i_ms_in = ms_in ? ggml_cuda_find_node(cgraph, ms_in, real_idx[1] + 1, idx_ms) : -1;
    const bool ms_in_ok = (ms_in == post_glu) || (ms_in && ms_in->op == GGML_OP_RESHAPE && ms_in->src[0] == post_glu &&
                          i_ms_in >= 0 && ggml_node_get_use_count(cgraph, i_ms_in) == 1);
    const ggml_tensor * signs = mul_s->src[1];
    const ggml_tensor * rs_mm = mm->src[1];
    const int i_rs_mm = rs_mm ? ggml_cuda_find_node(cgraph, rs_mm, idx_ms + 1, idx_mm) : -1;
    const int64_t fwht_blk = mm->src[0]->ne[0];
    if (!ms_in_ok || mul_s->type != GGML_TYPE_F32 || !signs || signs->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(signs) || signs->ne[0] != K || ggml_nrows(signs) != 1 ||
            mul_s->ne[0] != K || ggml_nrows(mul_s) != nrows ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD || !rs_mm || rs_mm->op != GGML_OP_RESHAPE ||
            rs_mm->src[0] != mul_s || i_rs_mm < 0 || ggml_node_get_use_count(cgraph, i_rs_mm) != 1 ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            (fwht_blk != 512 && fwht_blk != 1024) || mm->ne[0] != fwht_blk || K % fwht_blk != 0 ||
            ggml_nelements(mm) != K * nrows) {
        return 0;
    }

    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data;
        const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    size_t gz_span = sizeof(float) + (size_t) (gate_z->ne[0] - 1) * gate_z->nb[0] +
                     (size_t) (gate_z->ne[1] - 1) * gate_z->nb[1] + (size_t) (nrows - 1) * gate_z->nb[2];
    const bool mm_overlaps_gz = (const char *) mm->data < (const char *) gate_z->data + gz_span &&
                                (const char *) gate_z->data < (const char *) mm->data + ggml_nbytes(mm);
    const bool force_pool = overlaps(mm, x) || overlaps(mm, norm_w) || mm_overlaps_gz || overlaps(mm, signs);
    ggml_cuda_norm_fwht_q8_plan plan;
    const ggml_tensor * q8_srcs[3] = { x, gate_z, signs };
    if (!ggml_cuda_norm_fwht_q8_prepare(ctx, cgraph, idx_mm, K, q8_srcs, 3, force_pool, plan)) {
        return 0;
    }

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (eps < 0.0f) {
        return 0;
    }
    ggml_cuda_op_rms_norm_swiglu_fwht_q8_fused(ctx, x, norm_w, gate_z, signs, plan.data, plan.layout, eps, (int) fwht_blk, perm_nk, perm_rep);
    ggml_cuda_norm_fwht_q8_register(ctx, plan);
    return idx_mm - i;
}

static bool ggml_cuda_attn_gate_fwht_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_ATTN_GATE_FWHT_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

struct ggml_cuda_attn_gate_fwht_info {
    const ggml_tensor * x        = nullptr;
    const ggml_tensor * gate_src = nullptr; // strided gate_view when CONT was skipped, else contiguous gate
    const ggml_tensor * signs    = nullptr;
    const ggml_tensor * mm       = nullptr;
    int                 idx_mm   = -1;
    int64_t             K        = 0;
    int                 fwht_blk = 0;
};

static bool ggml_cuda_attn_gate_fwht_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                           const int i_sig, const int i_cont, ggml_cuda_attn_gate_fwht_info & info) {
    if (!ggml_cuda_attn_gate_fwht_enabled() || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    static const bool norm_fwht_q8 = getenv("GGML_CUDA_NORM_FWHT_Q8") == nullptr ||
                                     atoi(getenv("GGML_CUDA_NORM_FWHT_Q8")) != 0;
    if (!norm_fwht_q8) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) {
        return false;
    }
    const ggml_tensor * sig = cgraph->nodes[i_sig];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->type != GGML_TYPE_F32 ||
            (sig->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_is_contiguous(sig) ||
            sig->ne[2] != 1 || sig->ne[3] != 1 || ggml_node_get_use_count(cgraph, i_sig) != 1) {
        return false;
    }
    const int64_t K     = sig->ne[0];
    const int64_t nrows = sig->ne[1];

    int real_idx[3] = { -1, -1, -1 };
    int n_real = 0;
    for (int j = i_sig + 1; j < cgraph->n_nodes && n_real < 3; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return false;
            }
            continue;
        }
        real_idx[n_real++] = j;
    }
    if (n_real < 3) {
        return false;
    }

    const ggml_tensor * mul_g = cgraph->nodes[real_idx[0]];
    const ggml_tensor * mul_s = cgraph->nodes[real_idx[1]];
    const ggml_tensor * mm    = cgraph->nodes[real_idx[2]];
    if (mul_g->op != GGML_OP_MUL || mul_s->op != GGML_OP_MUL || mm->op != GGML_OP_MUL_MAT ||
            (mul_g->flags & GGML_TENSOR_FLAG_OUTPUT) || (mul_s->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, real_idx[0]) != 1 || ggml_node_get_use_count(cgraph, real_idx[1]) != 1) {
        return false;
    }
    if (mul_g->src[0] != sig && mul_g->src[1] != sig) {
        return false;
    }
    const ggml_tensor * x = mul_g->src[0] == sig ? mul_g->src[1] : mul_g->src[0];
    if (!x || x->type != GGML_TYPE_F32 || mul_g->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(mul_g) || !ggml_are_same_shape(x, sig) || !ggml_are_same_shape(mul_g, sig)) {
        return false;
    }
    const ggml_tensor * ms_in = mul_s->src[0];
    const int i_ms_in = ms_in ? ggml_cuda_find_node(cgraph, ms_in, real_idx[0] + 1, real_idx[1]) : -1;
    const bool ms_in_ok = (ms_in == mul_g) || (ms_in && ms_in->op == GGML_OP_RESHAPE && ms_in->src[0] == mul_g &&
                          i_ms_in >= 0 && ggml_node_get_use_count(cgraph, i_ms_in) == 1);
    const ggml_tensor * signs = mul_s->src[1];
    const ggml_tensor * rs_mm = mm->src[1];
    const int i_rs_mm = rs_mm ? ggml_cuda_find_node(cgraph, rs_mm, real_idx[1] + 1, real_idx[2]) : -1;
    const int64_t fwht_blk = mm->src[0] ? mm->src[0]->ne[0] : 0;
    if (!ms_in_ok || mul_s->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_s) ||
            !signs || signs->type != GGML_TYPE_F32 || !ggml_is_contiguous(signs) ||
            signs->ne[0] != K || ggml_nrows(signs) != 1 ||
            mul_s->ne[0] != K || ggml_nrows(mul_s) != nrows ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD ||
            !rs_mm || rs_mm->op != GGML_OP_RESHAPE || rs_mm->src[0] != mul_s ||
            i_rs_mm < 0 || ggml_node_get_use_count(cgraph, i_rs_mm) != 1 ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            (fwht_blk != 512 && fwht_blk != 1024) || mm->ne[0] != fwht_blk || K % fwht_blk != 0 ||
            ggml_nelements(mm) != K * nrows) {
        return false;
    }

    // Ensure no unrelated views sit in (i_sig, real_idx[2]) before skipping that span.
    for (int k = i_sig + 1; k < real_idx[2]; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t != mul_g && t != mul_s && t != rs_mm && t != ms_in) {
            return false;
        }
    }

    const ggml_tensor * gate_raw  = sig->src[0];
    const ggml_tensor * gate_used = nullptr;
    const bool cont_skipped = i_cont >= 0 || (!ctx.fwht_q8().precomputed.empty() && ctx.fwht_q8().precomputed.count(gate_raw));
    if (cont_skipped) {
        if (!gate_raw || gate_raw->op != GGML_OP_CONT || (gate_raw->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        const ggml_tensor * gv = gate_raw->src[0];
        if (!gv || gv->op != GGML_OP_VIEW || !gv->view_src || (gv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                gv->type != GGML_TYPE_F32 || gv->ne[0] <= 0 || gv->ne[0] * gv->ne[1] != K ||
                gv->ne[2] != nrows || gv->ne[3] != 1 ||
                gv->nb[0] != sizeof(float) || gv->nb[1] % sizeof(float) != 0 || gv->nb[2] % sizeof(float) != 0) {
            return false;
        }
        if (i_cont >= 0) {
            if (cgraph->nodes[i_cont] != gate_raw || ggml_node_get_use_count(cgraph, i_cont) != 1) {
                return false;
            }
            const int i_gv = ggml_cuda_find_node(cgraph, gv, 0, i_cont);
            if (i_gv < 0 || ggml_node_get_use_count(cgraph, i_gv) != 1) {
                return false;
            }
            const ggml_cuda_byte_range r_base = ggml_cuda_tensor_range(gv->view_src);
            for (int k = i_cont + 1; k < i_sig; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                if (ggml_cuda_is_view_or_noop(t)) {
                    continue;
                }
                if (ggml_cuda_ranges_overlap(ggml_cuda_tensor_range(t), r_base)) {
                    return false;
                }
            }
        }
        gate_used = gv;
    } else {
        if (!gate_raw || gate_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_raw) ||
                !ggml_are_same_shape(gate_raw, sig)) {
            return false;
        }
        gate_used = gate_raw;
    }

    ggml_cuda_fwht_q8_uses u;
    if (!ggml_cuda_fwht_q8_find_uses(cgraph, real_idx[2], cc, true, u) ||
            (u.wtype != GGML_TYPE_PQ2_0 && u.wtype != GGML_TYPE_PTQ1_0) || u.K != K ||
            u.K * u.ncols != ggml_nelements(mm) || GGML_PAD(u.K, MATRIX_ROW_PADDING) != u.K) {
        return false;
    }
    const ggml_cuda_q8_1_layout layout = ggml_cuda_q8_1_layout_host(u.wtype, (int) u.ncols, false);
    if (layout != GGML_CUDA_Q8_1_AOS && layout != GGML_CUDA_Q8_1_PQ2 && layout != GGML_CUDA_Q8_1_PT && layout != GGML_CUDA_Q8_1_PT8) {
        return false;
    }

    info.x        = x;
    info.gate_src = gate_used;
    info.signs    = signs;
    info.mm       = mm;
    info.idx_mm   = real_idx[2];
    info.K        = K;
    info.fwht_blk = (int) fwht_blk;
    return true;
}

static int ggml_cuda_try_sigmoid_mul_fwht_q8(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_cuda_attn_gate_fwht_info info;
    if (!ggml_cuda_attn_gate_fwht_match(ctx, cgraph, i, -1, info)) {
        return 0;
    }
    const ggml_tensor * gate_base = info.gate_src->view_src ? info.gate_src->view_src : info.gate_src;
    const ggml_cuda_byte_range r_mm = ggml_cuda_tensor_range(info.mm);
    const bool force_pool = ggml_cuda_ranges_overlap(r_mm, ggml_cuda_tensor_range(info.x)) ||
                            ggml_cuda_ranges_overlap(r_mm, ggml_cuda_tensor_range(gate_base)) ||
                            ggml_cuda_ranges_overlap(r_mm, ggml_cuda_tensor_range(info.signs));
    ggml_cuda_norm_fwht_q8_plan plan;
    const ggml_tensor * q8_srcs[3] = { info.x, gate_base, info.signs };
    if (!ggml_cuda_norm_fwht_q8_prepare(ctx, cgraph, info.idx_mm, info.K, q8_srcs, 3, force_pool, plan)) {
        return 0;
    }
    ggml_cuda_op_sigmoid_mul_fwht_q8_fused(ctx, info.x, info.gate_src, info.signs, plan.data, plan.layout, info.fwht_blk);
    ggml_cuda_norm_fwht_q8_register(ctx, plan);
    return info.idx_mm - i;
}
#endif // !defined(GGML_USE_HIP)

bool ggml_cuda_try_attn_gate_cont_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int node_idx) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, cgraph, node_idx);
    return false;
#else
    static const bool fusion_disabled = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr &&
                                        atoi(getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    if (!ggml_cuda_attn_gate_fwht_enabled() || fusion_disabled) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[node_idx];
    if (cont->op != GGML_OP_CONT || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !cont->src[0] || cont->src[0]->op != GGML_OP_VIEW || !cont->src[0]->view_src ||
            ggml_node_get_use_count(cgraph, node_idx) != 1) {
        return false;
    }
    int i_sig = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j <= node_idx + 40; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->src[0] == cont || t->src[1] == cont) {
            i_sig = j;
            break;
        }
    }
    if (i_sig < 0) {
        return false;
    }
    ggml_cuda_attn_gate_fwht_info info;
    if (!ggml_cuda_attn_gate_fwht_match(ctx, cgraph, i_sig, node_idx, info)) {
        return false;
    }
    ctx.fwht_q8().precomputed.insert(cont);
    return true;
#endif
}

std::map<const ggml_tensor *, ggml_cuda_tail_verify_entry> & ggml_cuda_tail_verify_pending() {
    static std::map<const ggml_tensor *, ggml_cuda_tail_verify_entry> m;
    return m;
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }
    static const bool dual_rms_q8_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_DUAL_RMS_Q8");
        return !env || std::atoi(env) != 0;
    }();

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // Only fuse a scaled matmul when the kernel also applies the weight scale.
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    // Gemma 4 MoE layer tail: [RMS_NORM, MUL] [RMS_NORM, MUL, ADD] [RMS_NORM, MUL, ADD] MUL(layer scalar) -> one launch.
    // With GGML_CUDA_TAIL_FUSION=2 the next layer's attn_norm [RMS_NORM, MUL] joins the same launch; =3 also writes its q8_1 rows for the mat-vecs.
    // GGML_CUDA_TAIL_FUSION=1/2 enables; GGML_CUDA_TAIL_VERIFY=1 additionally checks it bit-for-bit against the unfused nodes.
    if (node->op == GGML_OP_RMS_NORM && i + 8 < cgraph->n_nodes) {
        static const int  tail_level  = getenv("GGML_CUDA_TAIL_FUSION") != nullptr ? atoi(getenv("GGML_CUDA_TAIL_FUSION")) : 0;
        static const bool tail_verify = getenv("GGML_CUDA_TAIL_VERIFY") != nullptr && atoi(getenv("GGML_CUDA_TAIL_VERIFY")) != 0;
        if (tail_level > 0) {
            ggml_tensor * const * n = cgraph->nodes + i;
            static const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD,
                                           GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL };
            bool ok = true;
            for (int q = 0; q < 9 && ok; ++q) ok = n[q]->op == ops[q] && n[q]->type == GGML_TYPE_F32;
            auto has = [](const ggml_tensor * t, const ggml_tensor * s) { return t->src[0] == s || t->src[1] == s; };
            auto other = [](const ggml_tensor * t, const ggml_tensor * s) { return t->src[0] == s ? t->src[1] : t->src[0]; };
            if (ok) {
                ok = has(n[1], n[0]) && has(n[3], n[2]) && has(n[4], n[1]) && has(n[4], n[3]) && n[5]->src[0] == n[4] &&
                     has(n[6], n[5]) && has(n[7], n[6]) && has(n[8], n[7]);
            }
            if (ok) {
                const int64_t nc = n[0]->src[0]->ne[0];
                const ggml_tensor * ws[3] = { other(n[1], n[0]), other(n[3], n[2]), other(n[6], n[5]) };
                const ggml_tensor * rs = other(n[7], n[6]);
                const ggml_tensor * ls = other(n[8], n[7]);
                float e0, e2, e5;
                memcpy(&e0, n[0]->op_params, 4); memcpy(&e2, n[2]->op_params, 4); memcpy(&e5, n[5]->op_params, 4);
                ok = nc <= 3*1024 && nc % 1 == 0 && e0 == e2 && e0 == e5 &&
                     n[0]->src[0]->ne[2] == 1 && n[0]->src[0]->ne[3] == 1 && n[2]->src[0]->ne[0] == nc &&
                     n[2]->src[0]->ne[1] == n[0]->src[0]->ne[1] && n[2]->src[0]->ne[2] == 1 && n[2]->src[0]->ne[3] == 1 &&
                     n[0]->src[0]->type == GGML_TYPE_F32 && n[2]->src[0]->type == GGML_TYPE_F32 &&
                     n[0]->src[0]->nb[0] == 4 && n[2]->src[0]->nb[0] == 4 &&
                     ggml_are_same_shape(n[4], n[0]) && ggml_are_same_shape(n[8], n[0]) && ggml_are_same_shape(rs, n[0]) &&
                     rs->type == GGML_TYPE_F32 && rs->nb[0] == 4 && ggml_is_contiguous(n[8]) &&
                     ls->type == GGML_TYPE_F32 && ggml_nelements(ls) == 1;
                for (int q = 0; q < 3 && ok; ++q) {
                    ok = ws[q]->type == GGML_TYPE_F32 && ggml_is_contiguous(ws[q]) && ws[q]->ne[0] == nc && ggml_nrows(ws[q]) == 1;
                }
                // the next layer's attn_norm: RMS_NORM(l_out) * weight, not followed by a sign MUL (that is the
                // norm+Hadamard fusion, which keeps its own path)
                int n_fused = 9;
                if (ok && tail_level >= 2 && i + 10 < cgraph->n_nodes && n[9]->op == ops[9] && n[10]->op == ops[10] &&
                        n[9]->src[0] == n[8] && has(n[10], n[9]) && n[9]->type == GGML_TYPE_F32 && n[10]->type == GGML_TYPE_F32 &&
                        strncmp(n[10]->name, "attn_norm", 9) == 0 && ggml_are_same_shape(n[10], n[8]) && ggml_is_contiguous(n[10])) {
                    const ggml_tensor * w4 = other(n[10], n[9]);
                    float e9;
                    memcpy(&e9, n[9]->op_params, 4);
                    bool ext = e9 == e0 && w4->type == GGML_TYPE_F32 && ggml_is_contiguous(w4) && w4->ne[0] == nc && ggml_nrows(w4) == 1;
                    for (int k = i + 11; ext && k < cgraph->n_nodes && k <= i + 26; ++k) {
                        ext = !(cgraph->nodes[k]->op == GGML_OP_MUL && has(cgraph->nodes[k], n[10]));
                    }
                    if (ext) n_fused = 11;
                }
                int outs[] = { i + 8, i + 10 };
                if (n_fused == 11 && !(ggml_can_fuse_subgraph(cgraph, i, 11, ops, outs, 2) &&
                                       ggml_cuda_check_fusion_memory_ranges(cgraph, i, 11, outs, 2, nullptr, true))) {
                    n_fused = 9;
                }
                if (n_fused == 9) {
                    ok = ggml_can_fuse_subgraph(cgraph, i, 9, ops, outs, 1) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, outs, 1, nullptr, true);
                }
                // the fused kernel reproduces either reduction order of the unfused norms, not a mix of them
                if (ok && n_fused == 11 && !ggml_cuda_tail_fused_exact(n, 11)) {
                    n_fused = 9;
                    ok = ggml_can_fuse_subgraph(cgraph, i, 9, ops, outs, 1) && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, outs, 1, nullptr, true);
                }
                ok = ok && ggml_cuda_tail_fused_exact(n, n_fused);
                // level 3: also write the q8_1 rows of the normalized activation that the mat-vecs of the next
                // attention block would quantize (all consumers are plain MUL_MATs with the AOS layout)
                bool with_q8 = false;
                int64_t ne0_pad = 0;
                if (ok && n_fused == 11 && tail_level >= 3) {
                    const int64_t nrows = n[0]->src[0]->ne[1];
                    ne0_pad = GGML_PAD(nc, MATRIX_ROW_PADDING);
                    int uses_found = 0;
                    with_q8 = nc % QK8_1 == 0 && ne0_pad <= 3*1024 && nrows <= 8 && n[10]->ne[2] == 1 && n[10]->ne[3] == 1;
                    for (int k = i + 11; with_q8 && k < cgraph->n_nodes && k <= i + 40; ++k) {
                        const ggml_tensor * t = cgraph->nodes[k];
                        for (int q = 0; with_q8 && q < GGML_MAX_SRC; ++q) {
                            if (t->src[q] != n[10]) continue;
                            ++uses_found;
                            with_q8 = t->op == GGML_OP_MUL_MAT && q == 1 && t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 &&
                                      ggml_cuda_q8_1_layout_host(t->src[0]->type, (int) nrows, false) == GGML_CUDA_Q8_1_AOS;
                        }
                    }
                    with_q8 = with_q8 && uses_found > 0 && uses_found == ggml_node_get_use_count(cgraph, i + 10);
                }
                if (ok) {
                    if (tail_verify) {
                        static float * scratch = nullptr; static int tag = 0;
                        const size_t cap = (size_t) 32*1024*1024;
                        if (!scratch) { CUDA_CHECK(cudaMalloc(&scratch, 4*cap)); }
                        const size_t need = ggml_nelements(n[8])*sizeof(float);
                        if (need <= cap && tag < 1000000) {
                            float * scratch2 = (float *) ((char *) scratch + cap);
                            char * q8_fused = (char *) scratch + 2*cap;
                            char * q8_ref   = (char *) scratch + 3*cap;
                            ggml_cuda_op_tail_fused(*cuda_ctx, n, n_fused, scratch, scratch2, with_q8 ? (block_q8_1 *) q8_fused : nullptr, (int) ne0_pad);
                            ggml_cuda_tail_verify_pending()[n[8]] = { scratch, tag };
                            if (n_fused == 11) {
                                ggml_cuda_tail_verify_entry e = { scratch2, 1000000 + tag };
                                if (with_q8) {
                                    e.q8_fused = q8_fused; e.q8_ref = q8_ref; e.norm_out = n[10]; e.ne0_pad = ne0_pad; e.nrows = n[0]->src[0]->ne[1];
                                }
                                ggml_cuda_tail_verify_pending()[n[10]] = e;
                            }
                            static int n_with_norm = 0, n_with_q8 = 0;
                            n_with_norm += n_fused == 11;
                            n_with_q8 += with_q8;
                            ++tag;
                            if ((tag & (tag - 1)) == 0) fprintf(stderr, "TAILVERIFY groups verified: %d, of which with the next attn_norm: %d, with q8_1: %d\n", tag, n_with_norm, n_with_q8);
                        }
                        return 0;
                    }
                    if (with_q8) {
                        const size_t q8_bytes = (size_t) (n[0]->src[0]->ne[1] * ne0_pad) * sizeof(block_q8_1) / QK8_1;
                        auto blk = std::make_unique<ggml_cuda_pool_alloc<char>>(cuda_ctx->pool(), q8_bytes);
                        char * q8 = blk->get();
                        cuda_ctx->fwht_q8().held.push_back(std::move(blk));
                        ggml_cuda_op_tail_fused(*cuda_ctx, n, n_fused, nullptr, nullptr, (block_q8_1 *) q8, (int) ne0_pad);
                        ggml_cuda_fwht_q8 e;
                        e.layout = GGML_CUDA_Q8_1_AOS;
                        e.ne0    = ne0_pad;
                        e.ncols  = n[0]->src[0]->ne[1];
                        e.data   = q8;
                        cuda_ctx->fwht_q8().set(n[10], e);
                    } else {
                        ggml_cuda_op_tail_fused(*cuda_ctx, n, n_fused, nullptr, nullptr, nullptr, 0);
                    }
                    return n_fused - 1;
                }
            }
        }
    }

    if (node->op == GGML_OP_CPY) {
        static const bool batched_cpy = [] {
            const char * env = getenv("GGML_CUDA_BATCHED_CPY");
            return !env || std::atoi(env) != 0;
        }();
        if (batched_cpy) {
            if (const int n = ggml_cuda_try_batched_cpy(cuda_ctx, cgraph, i)) {
                return n;
            }
        }
    }

    // GB10 prefill: apply SWIGLU while quantizing the activation consumed by the
    // following low-bit down projection. This avoids materializing and rereading
    // the GLU output and removes one launch per transformer block.
    if (node->op == GGML_OP_GLU && i + 1 < cgraph->n_nodes) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT };
        const int out_nodes[] = { i + 1 };
        if (cc == GGML_CUDA_CC_DGX_SPARK && mm->op == GGML_OP_MUL_MAT && mm->src[1] == node &&
                node->src[0] && node->src[1] && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1]->type == GGML_TYPE_F32 && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                ggml_get_op_params_i32(node, 1) == 0 && ggml_are_same_shape(node->src[0], node->src[1]) &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
                mm->src[1]->ne[1] >= 32 &&
                ggml_cuda_should_use_mmq(mm->src[0]->type, cc, mm->src[1]->ne[1], 0) &&
                ggml_can_fuse_subgraph(cgraph, i, 2, ops, out_nodes, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            ggml_cuda_mul_mat_q(*cuda_ctx, mm->src[0], node->src[1], nullptr, mm, node->src[0]);
            return 1;
        }
    }

    // Post-attention normalization feeds adjacent gate and up projections.
    // Quantize the normalized residual once and reuse it for both MMQs.
    if (node->op == GGML_OP_ADD && i + 4 < cgraph->n_nodes) {
        ggml_tensor * rms_norm = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        ggml_tensor * mm_a = cgraph->nodes[i + 3];
        ggml_tensor * mm_b = cgraph->nodes[i + 4];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        const int out_nodes[] = { i, i + 3, i + 4 };
        if (dual_rms_q8_enabled && cc == GGML_CUDA_CC_DGX_SPARK && rms_norm->op == GGML_OP_RMS_NORM &&
                mul->op == GGML_OP_MUL && mm_a->op == GGML_OP_MUL_MAT && mm_b->op == GGML_OP_MUL_MAT &&
                mm_a->src[1] == mul && mm_b->src[1] == mul &&
                (mul->src[0] == rms_norm || mul->src[1] == rms_norm) && rms_norm->src[0] == node &&
                node->src[0] && node->src[1] && node->type == GGML_TYPE_F32 &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32 &&
                rms_norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node->src[0], node->src[1]) && ggml_are_same_shape(node, rms_norm) &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
                ggml_is_contiguous(node) && ggml_is_contiguous(rms_norm) && ggml_is_contiguous(mul) &&
                mul->ne[1] >= 32 && mm_a->src[0]->type == mm_b->src[0]->type &&
                (mm_a->src[0]->type == GGML_TYPE_Q1_0 ||
                 mm_a->src[0]->type == GGML_TYPE_Q2_0 ||
                 mm_a->src[0]->type == GGML_TYPE_PQ2_0) &&
                ggml_cuda_should_use_mmq(mm_a->src[0]->type, cc, mul->ne[1], 0) &&
                ggml_cuda_should_use_mmq(mm_b->src[0]->type, cc, mul->ne[1], 0) &&
                ggml_can_fuse_subgraph(cgraph, i, 5, ops, out_nodes, 3) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 3)) {
            const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
            if (weight && weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
                    weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1) {
                ggml_cuda_pool_alloc<float> row_scale(cuda_ctx->pool(), ggml_nrows(node));
                ggml_cuda_op_add_rms_norm_scale_fused(*cuda_ctx, node, rms_norm, row_scale.get());
                ggml_cuda_mul_mat_q_fused_two(*cuda_ctx, mm_a->src[0], mm_b->src[0], node,
                                               mm_a, mm_b, weight, row_scale.get());
                return 4;
            }
        }
    }

    // Residual ADD -> RMS_NORM -> MUL(weight) -> MUL(Hadamard signs) -> RESHAPE -> MUL_MAT(Hadamard hint):
    // the input of every Bonsai 2 FFN. One launch instead of three (add, norm, signed transform), bit-identical
    // to them. The residual sum and the rotated activation are the only outputs; the normalized row is not
    // needed anywhere else (ggml_can_fuse_subgraph checks). GGML_CUDA_NORM_FWHT_FUSION=0 disables it.
    if (node->op == GGML_OP_ADD && i + 5 < cgraph->n_nodes) {
        static const bool arf_disabled = getenv("GGML_CUDA_NORM_FWHT_FUSION") != nullptr &&
                                         atoi(getenv("GGML_CUDA_NORM_FWHT_FUSION")) == 0;
        ggml_tensor * rms_norm = cgraph->nodes[i + 1];
        ggml_tensor * mul_w    = cgraph->nodes[i + 2];
        ggml_tensor * mul_s    = cgraph->nodes[i + 3];
        ggml_tensor * reshape  = cgraph->nodes[i + 4];
        ggml_tensor * mm       = cgraph->nodes[i + 5];
        const ggml_op ops[]       = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
        const int     out_nodes[] = { i, i + 5 };
        if (!arf_disabled && GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
                rms_norm->op == GGML_OP_RMS_NORM && mul_w->op == GGML_OP_MUL && mul_s->op == GGML_OP_MUL &&
                reshape->op == GGML_OP_RESHAPE && mm->op == GGML_OP_MUL_MAT &&
                rms_norm->src[0] == node && (mul_w->src[0] == rms_norm || mul_w->src[1] == rms_norm) &&
                mul_s->src[0] == mul_w && reshape->src[0] == mul_s && mm->src[1] == reshape &&
                ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            const ggml_tensor * a      = node->src[0];
            const ggml_tensor * b      = node->src[1];
            const ggml_tensor * weight = mul_w->src[0] == rms_norm ? mul_w->src[1] : mul_w->src[0];
            const ggml_tensor * signs  = mul_s->src[1];
            const int64_t ncols = node->ne[0];
            if (a && b && weight && signs &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    rms_norm->type == GGML_TYPE_F32 && mul_w->type == GGML_TYPE_F32 && mul_s->type == GGML_TYPE_F32 &&
                    weight->type == GGML_TYPE_F32 && signs->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(a, b) && ggml_are_same_shape(a, node) && ggml_are_same_shape(node, rms_norm) &&
                    ggml_are_same_shape(rms_norm, mul_w) && ggml_are_same_shape(mul_w, mul_s) &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(node) &&
                    ggml_is_contiguous(weight) && ggml_is_contiguous(signs) && ggml_is_contiguous(mm) &&
                    weight->ne[0] == ncols && ggml_nrows(weight) == 1 &&
                    signs->ne[0] == ncols && ggml_nrows(signs) == 1 &&
                    mm->ne[0] == mm->src[0]->ne[0] && ggml_nelements(mm) == ggml_nelements(node) &&
                    ggml_cuda_add_rms_norm_fwht_supported((int) ncols, (int) mm->src[0]->ne[0]) &&
                    weight->data != node->data && signs->data != node->data &&
                    weight->data != mm->data && signs->data != mm->data &&
                    ggml_can_fuse_subgraph(cgraph, i, 6, ops, out_nodes, 2) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, out_nodes, 2, nullptr, true)) {
                ggml_cuda_norm_fwht_q8_plan plan;
                const ggml_tensor * q8_srcs[2] = { a, b };
                if (ggml_cuda_norm_fwht_q8_prepare(*cuda_ctx, cgraph, i + 5, ncols, q8_srcs, 2, false, plan)) {
                    ggml_cuda_op_add_rms_norm_fwht_fused(*cuda_ctx, node, rms_norm, weight, signs, nullptr, mm, plan.data, plan.layout);
                    ggml_cuda_norm_fwht_q8_register(*cuda_ctx, plan);
                    return 5;
                }
                if (!ggml_cuda_hadamard_feeds_ptq1(cgraph, i + 5)) {
                    ggml_cuda_op_add_rms_norm_fwht_fused(*cuda_ctx, node, rms_norm, weight, signs, nullptr, mm);
                    return 5;
                }
            }
        }
    }

#if !defined(GGML_USE_HIP)
    if (node->op == GGML_OP_RMS_NORM) {
        if (const int n = ggml_cuda_try_rms_norm_swiglu_fwht_q8(*cuda_ctx, cgraph, i)) {
            cuda_ctx->fusion_stats.norm_swiglu_fwht_q8++;
            return n;
        }
    }
#endif

    // [Residual ADD ->] RMS_NORM -> MUL(weight) ... MUL(Hadamard signs) -> RESHAPE -> MUL_MAT(Hadamard hint), with
    // unrelated nodes in between: the attention input at the start of every Bonsai 2 layer (layer 0 without ADD,
    // layers 1..63 starting at post_ffn ADD), where the recurrent conv-state reads sit between the norm and the
    // transform, and the normalized row also feeds ssm_alpha/ssm_beta.
    if ((node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_ADD) && i + 5 < cgraph->n_nodes &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        static const bool rf_disabled = getenv("GGML_CUDA_NORM_FWHT_FUSION") != nullptr &&
                                        atoi(getenv("GGML_CUDA_NORM_FWHT_FUSION")) == 0;
        const bool          has_add   = node->op == GGML_OP_ADD;
        const int           i_rms     = has_add ? i + 1 : i;
        const int           i_mul_w   = i_rms + 1;
        ggml_tensor *       node_add  = has_add ? node : nullptr;
        ggml_tensor *       node_rms  = cgraph->nodes[i_rms];
        ggml_tensor *       mul_w     = cgraph->nodes[i_mul_w];
        const ggml_tensor * a         = has_add ? node_add->src[0] : node_rms->src[0];
        const ggml_tensor * b         = has_add ? node_add->src[1] : nullptr;
        const int64_t       ncols     = node->ne[0];
        const int           cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        auto overlaps = [](const ggml_tensor * t0, const ggml_tensor * t1) {
            if (!t0 || !t1 || !t0->data || !t1->data) {
                return false;
            }
            const char * a0 = (const char *) t0->data;
            const char * b0 = (const char *) t1->data;
            return a0 < b0 + ggml_nbytes(t1) && b0 < a0 + ggml_nbytes(t0);
        };
        const bool add_ok = !has_add || (node_rms->src[0] == node_add && a && b &&
            a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && node_add->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(a, b) && ggml_are_same_shape(a, node_add) &&
            ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(node_add) &&
            (node_add->data == a->data || !overlaps(node_add, a)) &&
            (node_add->data == b->data || !overlaps(node_add, b)));
        if (!rf_disabled && GGML_CUDA_CC_IS_NVIDIA(cc) && add_ok &&
                node_rms->op == GGML_OP_RMS_NORM && !(node_rms->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                mul_w->op == GGML_OP_MUL && (mul_w->src[0] == node_rms || mul_w->src[1] == node_rms) &&
                a && a->type == GGML_TYPE_F32 && node_rms->type == GGML_TYPE_F32 && mul_w->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(a) && ggml_is_contiguous(node_rms) && ggml_is_contiguous(mul_w) &&
                ggml_are_same_shape(a, node_rms) && ggml_are_same_shape(node_rms, mul_w) &&
                ggml_cuda_add_rms_norm_fwht_supported((int) ncols, 512) &&
                ggml_node_get_use_count(cgraph, i_rms) == 1 &&
                (!has_add || (!overlaps(mul_w, node_add) &&
                 (mul_w->data == a->data || !overlaps(mul_w, a)) &&
                 (mul_w->data == b->data || !overlaps(mul_w, b))))) {
            const ggml_tensor * weight = mul_w->src[0] == node_rms ? mul_w->src[1] : mul_w->src[0];
            int j = -1;
            for (int k = i_mul_w + 1; k + 2 < cgraph->n_nodes && k <= i_mul_w + 20; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                if (t->op == GGML_OP_MUL && t->src[0] == mul_w) {
                    j = k;
                    break;
                }
            }
            ggml_tensor * mul_s   = j >= 0 ? cgraph->nodes[j]     : nullptr;
            ggml_tensor * reshape = j >= 0 ? cgraph->nodes[j + 1] : nullptr;
            ggml_tensor * mm      = j >= 0 ? cgraph->nodes[j + 2] : nullptr;
            const ggml_tensor * signs = mul_s ? mul_s->src[1] : nullptr;
            bool ok = mul_s && weight && signs && weight->op == GGML_OP_NONE && signs->op == GGML_OP_NONE &&
                reshape->op == GGML_OP_RESHAPE && reshape->src[0] == mul_s &&
                mm->op == GGML_OP_MUL_MAT && mm->src[1] == reshape &&
                ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                mul_s->type == GGML_TYPE_F32 && ggml_are_same_shape(mul_s, mul_w) &&
                weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) && weight->ne[0] == ncols && ggml_nrows(weight) == 1 &&
                signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs) && signs->ne[0] == ncols && ggml_nrows(signs) == 1 &&
                mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && mm->ne[0] == mm->src[0]->ne[0] &&
                ggml_cuda_add_rms_norm_fwht_supported((int) ncols, (int) mm->src[0]->ne[0]) &&
                ggml_nelements(mm) == ggml_nelements(node_rms) && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(mul_s->flags & GGML_TENSOR_FLAG_OUTPUT) && !(reshape->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_node_get_use_count(cgraph, j) == 1 && ggml_node_get_use_count(cgraph, j + 1) == 1 &&
                !overlaps(mul_w, weight) && !overlaps(mul_w, signs) &&
                (!has_add || (!overlaps(node_add, weight) && !overlaps(node_add, signs)));
            bool mm_aliases_early = overlaps(mm, a) || (has_add && (overlaps(mm, b) || overlaps(mm, node_add))) ||
                                    overlaps(mm, mul_w) || overlaps(mm, weight) || overlaps(mm, signs);
            for (int k = i_mul_w + 1; ok && k < j && !mm_aliases_early; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                if (overlaps(mm, t)) {
                    mm_aliases_early = true;
                }
                for (int s = 0; !mm_aliases_early && s < GGML_MAX_SRC; ++s) {
                    if (t->src[s] == mul_w || t->src[s] == node_rms || t->src[s] == node_add) {
                        continue;
                    }
                    if (overlaps(mm, t->src[s])) {
                        mm_aliases_early = true;
                    }
                }
            }
            if (ok) {
                const bool need_normed = (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                         ggml_node_get_use_count(cgraph, i_mul_w) > 1;
                ggml_tensor * normed_out = need_normed ? mul_w : nullptr;
                ggml_cuda_norm_fwht_q8_plan plan;
                const ggml_tensor * q8_srcs[2] = { a, b };
                bool launched = false;
                if (ggml_cuda_norm_fwht_q8_prepare(*cuda_ctx, cgraph, j + 2, ncols, q8_srcs, has_add ? 2 : 1,
                                                   mm_aliases_early, plan)) {
                    ggml_cuda_op_add_rms_norm_fwht_fused(*cuda_ctx, node_add, node_rms, weight, signs, normed_out, mm, plan.data, plan.layout);
                    ggml_cuda_norm_fwht_q8_register(*cuda_ctx, plan);
                    launched = true;
                } else if (!mm_aliases_early && !ggml_cuda_hadamard_feeds_ptq1(cgraph, j + 2)) {
                    ggml_cuda_op_add_rms_norm_fwht_fused(*cuda_ctx, node_add, node_rms, weight, signs, normed_out, mm);
                    launched = true;
                }
                if (launched) {
                    auto & pre = cuda_ctx->fwht_q8().precomputed;
                    pre.insert(mul_s);
                    pre.insert(reshape);
                    pre.insert(mm);
                    return has_add ? 2 : 1;
                }
            }
        }
    }

    // Preserve the residual sum for later graph consumers while normalizing it
    // in the same launch. This removes a full read of the residual tensor.
    //
    // add_rms_norm_f32 uses no architecture-specific instructions, so this runs
    // on every NVIDIA device rather than GB10 only. It is elementwise within a
    // row -- each thread reads a[col] and b[col] before writing sum[col], and
    // block_reduce synchronizes the block before dst[col] is written -- so the
    // in-place residual add and the norm output reusing an input buffer are
    // both safe, hence allow_exact_alias below.
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        ggml_tensor * rms_norm = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const ggml_op ops[] = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int out_nodes[] = { i, i + 2 };
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && rms_norm->op == GGML_OP_RMS_NORM &&
                mul->op == GGML_OP_MUL && (mul->src[0] == rms_norm || mul->src[1] == rms_norm) &&
                rms_norm->src[0] == node && node->src[0] && node->src[1] &&
                node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1]->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node->src[0], node->src[1]) &&
                ggml_are_same_shape(node, rms_norm) && ggml_is_contiguous(node->src[0]) &&
                ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                ggml_is_contiguous(rms_norm) && ggml_is_contiguous(mul) &&
                ggml_can_fuse_subgraph(cgraph, i, 3, ops, out_nodes, 2) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 2, nullptr, true)) {
            const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
            if (weight && weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
                    weight->ne[0] == node->ne[0] && ggml_nrows(weight) == 1 &&
                    weight->data != node->data && weight->data != rms_norm->data &&
                    weight->data != mul->data) {
                ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, rms_norm, mul);
                return 2;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            cuda_ctx->fusion_stats.mul_mat_glu++;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // The fork's exact MoE weighted reduce (#107) is tried first: it keeps the serial expert-add order, so outputs
    // match the unfused graph bit for bit. Shapes it does not take fall through to upstream's reduction below.
    // MoE router weighting + expert reduction  [kill switch: GGML_CUDA_MOE_REDUCE_DISABLE=1]
    static bool disable_moe_reduce = getenv("GGML_CUDA_MOE_REDUCE_DISABLE") != nullptr &&
                                     std::atoi(getenv("GGML_CUDA_MOE_REDUCE_DISABLE"));

    if (!disable_moe_reduce && node->op == GGML_OP_MUL && node->ne[3] == 1 &&
        node->ne[1] >= 2 && node->ne[1] <= GGML_CUDA_MOE_REDUCE_MAX_EXPERTS) {

        const int n_exp   = (int) node->ne[1];
        const int n_nodes = 2*n_exp;  // MUL + n_exp views + (n_exp - 1) adds

        std::vector<ggml_op> ops;
        ops.reserve(n_nodes);
        ops.push_back(GGML_OP_MUL);
        ops.insert(ops.end(), n_exp,     GGML_OP_VIEW);
        ops.insert(ops.end(), n_exp - 1, GGML_OP_ADD);

        const int out_node = i + n_nodes - 1;

        bool stage_weights = false;

        if (ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops.data(), &out_node, 1) &&
            ggml_cuda_should_fuse_moe_weighted_reduce(cgraph, i, n_exp, stage_weights)) {

            static bool debug_moe_reduce = getenv("GGML_CUDA_MOE_REDUCE_DEBUG") != nullptr;
            if (debug_moe_reduce) {
                GGML_LOG_INFO("%s: fused moe weighted reduce: n_expert_used=%d ne0=%d n_tokens=%d staged=%d\n",
                              __func__, n_exp, (int) node->ne[0], (int) node->ne[2], (int) stage_weights);
            }

            ggml_cuda_op_moe_weighted_reduce(*cuda_ctx, node->src[0], node->src[1], cgraph->nodes[out_node],
                                             n_exp, stage_weights);
            return n_nodes - 1;
        }
    }

    // GGML_CUDA_MOE_EP_FUSION=1: fold the per-expert scale gather (REPEAT + GET_ROWS of down_exps_s by the selected ids)
    // into the weighted reduction kernel
    if (node->op == GGML_OP_REPEAT && ggml_cuda_moe_ep_fusion_enabled()) {
        ggml_cuda_moe_weighted_reduction_match match;
        const ggml_tensor * table = nullptr;
        const ggml_tensor * ids   = nullptr;
        if (ggml_cuda_match_moe_scale_gather(cgraph, i, match, table, ids)) {
            const int count      = match.node_count + 2;
            const int output_idx = i + count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output_idx, 1)) {
                // GGML_CUDA_MOE_EP_VERIFY=1: run the fused kernel into scratch, run the unfused nodes, compare bit-for-bit at the output
                if (ggml_cuda_moe_ep_verify_mode() != 0) {
                    static float * scratch = nullptr; static int tag = 0;
                    if (!scratch) { CUDA_CHECK(cudaMalloc(&scratch, (size_t) 32*1024*1024)); }
                    const size_t need = ggml_nelements(match.dst)*sizeof(float);
                    if (need <= (size_t) 32*1024*1024 && tag < 1000000) {
                        ggml_tensor tmp = *match.dst;
                        tmp.data = scratch;
                        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, nullptr, match.weights, &tmp, table, ids);
                        ggml_cuda_tail_verify_pending()[match.dst] = { scratch, tag++ };
                    }
                    return 0;
                }
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, nullptr, match.weights, match.dst, table, ids);
                return count - 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL && !(ggml_cuda_moe_ep_verify_mode() == 2 && ggml_cuda_moe_ep_fusion_enabled())) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            // the range check skips sources whose op is GGML_OP_NONE (graph inputs), so an input that the
            // allocator placed under dst is checked here: the kernel reads it while writing dst
            const bool inputs_alias_dst = ggml_cuda_tensors_overlap(match.dst, match.experts) ||
                ggml_cuda_tensors_overlap(match.dst, match.weights) ||
                (match.expert_scale && ggml_cuda_tensors_overlap(match.dst, match.expert_scale));
            if (!inputs_alias_dst && ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                if (!ggml_cuda_tail_verify_pending().empty()) {
                    auto it = ggml_cuda_tail_verify_pending().find(match.dst);
                    if (it != ggml_cuda_tail_verify_pending().end()) {
                        ggml_cuda_op_tail_verify_cmp(*cuda_ctx, match.dst, it->second.scratch, it->second.tag);
                        static int nl = 0;
                        const int n = ++nl;
                        if ((n & (n - 1)) == 0) fprintf(stderr, "TAILVERIFY compare launches captured/issued: %d\n", n);
                    }
                }
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

#ifndef GGML_USE_MUSA
    // skipping the cache writes would skip a fork or join of the concurrent streams
    if (node->op == GGML_OP_GATED_DELTA_NET_REPLAY && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_cuda_gdn_replay_fused fused;
        const int nodes_to_skip = ggml_cuda_try_gdn_replay_fusion(cgraph, i, fused);
        if (nodes_to_skip > 0) {
            ggml_cuda_op_gated_delta_net_replay(*cuda_ctx, node, &fused);
            cuda_ctx->fusion_stats.gdn_replay_cache++;
            return nodes_to_skip;
        }
    }
#endif

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(16);   // gcc 13 -Werror=stringop-overflow trips on the insert() calls below otherwise

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    // Hadamard sign flip + reshape + FWHT-hint matmul: multiply the sign
    // vector during the transform's load instead of a separate full pass
    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 2 })) {
        const ggml_tensor * mul     = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor *       mm      = cgraph->nodes[i + 2];

        const ggml_tensor * x     = mul->src[0];
        const ggml_tensor * signs = mul->src[1];

        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->type == GGML_TYPE_F32 &&
            (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            // ggml_mul keeps src0's type, so an F16 x gives an F16 mul
            mul->type == x->type &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) &&
            // the signs may repeat along a wider row (turbo heads are a multiple of 128 wide)
            x->ne[0] % signs->ne[0] == 0 && signs->ne[0] % mm->src[0]->ne[0] == 0;

        // TurboQuant rotates each 128-wide head with two sign vectors from the same table.
        if (pattern_ok && x->type == GGML_TYPE_F32 && signs->ne[0] == 128 && mm->ne[0] == 128 &&
                signs->op == GGML_OP_VIEW && ggml_cuda_op_mul_mat_use_fwht(mm) &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
                                                   GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_MUL }, { i + 4, i + 5 })) {
            const ggml_tensor * shaped = cgraph->nodes[i + 3];
            const ggml_tensor * post   = cgraph->nodes[i + 4];
            ggml_tensor *       out    = cgraph->nodes[i + 5];

            if (shaped->src[0] == mm && post->src[0] == signs->src[0] && out->src[0] == shaped && out->src[1] == post &&
                    post->type == GGML_TYPE_F32 && ggml_are_same_shape(post, signs) && ggml_is_contiguous(post) &&
                    out->type == GGML_TYPE_F32 && ggml_are_same_shape(out, x) && ggml_is_contiguous(out) &&
                    !ggml_cuda_tensors_overlap(out, signs) && !ggml_cuda_tensors_overlap(out, post) &&
                    (out->data == x->data || !ggml_cuda_tensors_overlap(out, x)) &&
                    ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, out, post)) {
                return 5;
            }
        }

        if (pattern_ok && ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, mm)) {
            return 2;
        }
    }

#if !defined(GGML_USE_HIP)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        if (const int n = ggml_cuda_try_sigmoid_mul_fwht_q8(*cuda_ctx, cgraph, i)) {
            cuda_ctx->fusion_stats.sigmoid_mul_fwht_q8++;
            return n;
        }
    }
#endif

    // Elementwise chain ("midi-kernel"), see ggml_cuda_fuse_elem_chain(). It runs before the
    // tuned fusions below (multi-ADD/MUL, unary+MUL, RELU+SQR) and covers a superset of their
    // patterns; a pure same-layout ADD or MUL run is the one case it hands back to them, since
    // their kernels are a little faster for it (numbers in ggml_cuda_fuse_elem_chain()).
    {
        const int n_fused = ggml_cuda_fuse_elem_chain(*cuda_ctx, cgraph, i);
        if (n_fused >= 0) {
            return n_fused;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                cuda_ctx->fusion_stats.fused_add++;
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                cuda_ctx->fusion_stats.fused_mul++;
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up_n);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate_n);
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, up_bias_tensor, gate_bias_tensor)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up_n);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate_n);
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate);
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate);
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_iqk_mul_mat_vec_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_iqk_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_table    = ggml_mul_mat_id_get_expert_table(up);
                fusion_data.gate_table = ggml_mul_mat_id_get_expert_table(gate);
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm && !ggml_cuda_mm_weight_scale_fusable(node)) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (scaled_mm) {
            if (!ggml_cuda_can_fuse_subgraph_expert_tables(cgraph, i, { op, bias_op }, { i + 1 }) ||
                    !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_are_same_shape(node, cgraph->nodes[i + 1])) {
                continue;
            }
        } else if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? mm_node->src[2] : nullptr;

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias  = bias_tensor;
        fusion_data.x_scale = ggml_get_src_scale(mm_node, 0);
        // quasar: MMVQ/MMVF read the expert table from the fusion args when they get them (expert residency)
        fusion_data.x_table = ggml_mul_mat_id_get_expert_table(mm_node);

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            cuda_ctx->fusion_stats.mul_mat_bias++;
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, bias_tensor)) {
            cuda_ctx->fusion_stats.mul_mat_bias++;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    const int ep_out2 = i + 2;
    if ((ggml_cuda_moe_ep_bits() & 2) && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
            cgraph->nodes[i + 1]->src[0] == node && cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
            (cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1] || cgraph->nodes[i + 2]->src[1] == cgraph->nodes[i + 1]) &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL }, { i + 2 }) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &ep_out2, 1)) {
        if (ggml_cuda_moe_ep_verify_mode() != 0) {
            static float * scratch = nullptr; static int tag = 0;
            if (!scratch) { CUDA_CHECK(cudaMalloc(&scratch, (size_t) 32*1024*1024)); }
            ggml_tensor * mul_n = cgraph->nodes[i + 2];
            if (ggml_nelements(mul_n)*sizeof(float) <= (size_t) 32*1024*1024 && tag < 1000000 &&
                    ggml_cuda_op_rms_norm_scale_mul_fused(*cuda_ctx, node, cgraph->nodes[i + 1], mul_n, scratch)) {
                ggml_cuda_tail_verify_pending()[mul_n] = { scratch, tag++ };
            }
        } else if (ggml_cuda_op_rms_norm_scale_mul_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_gdn_fusion_enabled() &&
            GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        if (const int n = ggml_cuda_try_mmvf_pair(*cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
    }

    // Keep inputs alive across fused GDN conv chains, multi-CTA norm+FWHT, and elided Full-Attention gate CONT.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * n0 = cgraph->nodes[i];
        if (ggml_cuda_gdn_fusion_enabled() && n0->op == GGML_OP_CONCAT && n0->src[1] && n0->ne[2] == 1 && n0->ne[3] == 1) {
            for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 16); ++j) {
                ggml_tensor * tj = cgraph->nodes[j];
                if (tj->op == GGML_OP_L2_NORM && tj->src[0] && tj->src[0]->op == GGML_OP_VIEW &&
                        tj->src[0]->view_src && tj->src[0]->view_src->op == GGML_OP_UNARY) {
                    params->add_alloc_dep(params->user_data, n0->src[1], tj);
                    if (n0->src[1]->view_src) {
                        params->add_alloc_dep(params->user_data, n0->src[1]->view_src, tj);
                    }
                    break;
                }
            }
        }
        if (n0->op == GGML_OP_ADD && n0->ne[0] > 1024 && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 1]->src[0] == n0 &&
                cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
            if (n0->src[0]) {
                params->add_alloc_dep(params->user_data, n0->src[0], cgraph->nodes[i + 2]);
            }
            if (n0->src[1]) {
                params->add_alloc_dep(params->user_data, n0->src[1], cgraph->nodes[i + 2]);
            }
        }
#if !defined(GGML_USE_HIP)
        if (ggml_cuda_attn_gate_fwht_enabled() && n0->op == GGML_OP_CONT &&
                n0->src[0] && n0->src[0]->op == GGML_OP_VIEW && n0->src[0]->view_src) {
            for (int j = i + 1; j < std::min(cgraph->n_nodes, i + 40); ++j) {
                ggml_tensor * sig = cgraph->nodes[j];
                if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != n0) {
                    continue;
                }
                for (int k = j + 1; k < std::min(cgraph->n_nodes, j + 8); ++k) {
                    ggml_tensor * mm = cgraph->nodes[k];
                    if (mm->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                        params->add_alloc_dep(params->user_data, n0->src[0], mm);
                        params->add_alloc_dep(params->user_data, n0->src[0]->view_src, mm);
                        break;
                    }
                }
                break;
            }
        }
#endif
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                if (ggml_cuda_moe_ep_fusion_enabled() && match.expert_scale->op == GGML_OP_GET_ROWS && match.expert_scale->src[1]) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale->src[1]), match.dst);
                }
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
