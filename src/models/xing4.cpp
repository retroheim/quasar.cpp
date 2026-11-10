#include "models.h"

#include <cmath>

// Xing4.0 (xing4_0): DeepSeek-style MLA attention and MoE with a shared expert, wrapped in
// mHC streams (hc_mult 4). Ported from ik_llama.cpp PR #2832 (Xing4.0 support, bl4cky and
// contributors) with PR #2847 and #2866 (Iwan Kawrakow) and the hc_pre clamp of PR #2863.
// The graph maps the ik hc_pre / hc_post ops onto the dsv4 hc ops of this tree. Tensor and key
// names are the ones of ik_llama.cpp, so its GGUF files load as they are. The MTP layer is not
// loaded (TENSOR_SKIP).

// ik passes eps 0 to hc_pre: the GGUF key hyper_connection.epsilon is read but not used
static constexpr float XING4_HC_EPS   = 0.0f;
// ik clamps the combination logits before the softmax
static constexpr float XING4_HC_CLAMP = 30.0f;

void llama_model_xing4::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm,  false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func,   false);
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX;
    }
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,                  hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,    hparams.dsv4_hc_sinkhorn_iters, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,                hparams.dsv4_hc_eps,            false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE,              hparams.hc_magnitude,           false);
    if (hparams.dsv4_hc_sinkhorn_iters == 0) { hparams.dsv4_hc_sinkhorn_iters = 20;    }
    if (hparams.dsv4_hc_eps            == 0) { hparams.dsv4_hc_eps            = 1e-6f; }
    if (hparams.hc_magnitude           == 0) { hparams.hc_magnitude           = 2.0f;  }

    // the fused dsv4 hc kernels are written for 4 streams
    if (hparams.dsv4_hc_mult != 4) {
        throw std::runtime_error("xing4: only hyper_connection.count = 4 is supported");
    }

    // like ik, take the NextN layer count from the file: the last layer is a NextN layer when it has no mHC tensors
    if (!ml.files.empty()) {
        const bool last_has_hc = ml.get_weight(tn(LLM_TENSOR_HC_ATTN_FN, "weight", hparams.n_layer_all - 1).str().c_str()) != nullptr;
        hparams.n_layer_nextn = last_has_hc ? 0 : std::max<uint32_t>(hparams.n_layer_nextn, 1);
        GGML_ASSERT(hparams.n_layer_nextn < hparams.n_layer_all);
    }

    // MLA caches the compressed latent plus the rope part, one head, whatever the file says
    const uint32_t n_rot = hparams.n_rot();
    hparams.n_embd_head_k_full = hparams.n_embd_head_k_swa = hparams.n_lora_kv + n_rot;
    hparams.n_embd_head_v_full = hparams.n_embd_head_v_swa = hparams.n_lora_kv;
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 1);

    GGML_ASSERT(hparams.is_mla());
    GGML_ASSERT(hparams.n_embd_head_k_mla() > n_rot);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_xing4::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla   = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;

    const int64_t q_lora_rank  = hparams.n_lora_q;
    const int64_t kv_lora_rank = hparams.n_lora_kv;

    const int64_t hc         = hparams.dsv4_hc_mult;
    const int64_t hc_mix_dim = (2 + hc)*hc;
    const int64_t n_ff_exp   = hparams.n_ff_exp();

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer_all; ++i) {
        auto & layer = layers[i];

        // the NextN layer has no graph yet, so none of its tensors are loaded
        const int flags = i >= n_layer ? TENSOR_NOT_REQUIRED | TENSOR_SKIP : 0;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, flags);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, flags);

        if (i < n_layer) {
            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc*n_embd, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc*n_embd, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            // the fused hc ops read the scale and the base as F32
            for (const ggml_tensor * t : { layer.hc_attn_base, layer.hc_attn_scale, layer.hc_ffn_base, layer.hc_ffn_scale }) {
                if (t->type != GGML_TYPE_F32) {
                    throw std::runtime_error(std::string("xing4: ") + t->name + " must be F32");
                }
            }
        }

        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,        "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,   "weight", i), {q_lora_rank}, flags);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,        "weight", i), {q_lora_rank, n_head * n_embd_head_k_mla}, flags);
        layer.wkv_a_mqa     = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,   "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, flags);
        layer.wk_b          = create_tensor(tn(LLM_TENSOR_ATTN_K_B,        "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head}, flags);
        layer.wv_b          = create_tensor(tn(LLM_TENSOR_ATTN_V_B,        "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head}, flags);
        layer.wo            = create_tensor(tn(LLM_TENSOR_ATTN_OUT,        "weight", i), {n_head * n_embd_head_v_mla, n_embd}, flags);

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, flags);
        } else {
            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0");
            }

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED | flags);

            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, flags);
            create_tensor_gate_up_exps(layer, i, n_embd, n_ff_exp, n_expert, flags);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {        n_ff_exp * n_expert_shared, n_embd}, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        }

        if (i >= n_layer) {
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, flags);
            layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", i), {n_embd, n_vocab}, flags);
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), {n_embd, n_vocab}, flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_xing4::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("xing4: the NextN (MTP) layer is not supported");
    }
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_xing4::graph::build_hc_sinkhorn(
        ggml_tensor * comb,
        int           il) const {
    GGML_UNUSED(il);

    // comb is [c, r, n_tokens]: softmax over c, then column (over r) and row (over c) normalization
    // eps is 0 here, so the eps adds of the dsv4 graph are left out
    static_assert(XING4_HC_EPS == 0.0f, "build_hc_sinkhorn assumes eps 0");

    comb = ggml_soft_max(ctx0, comb);

    auto norm_cols = [&]() {
        ggml_tensor * comb_t   = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        ggml_tensor * col_sum  = ggml_permute(ctx0, ggml_sum_rows(ctx0, comb_t), 1, 0, 2, 3);
        comb = ggml_div(ctx0, comb, col_sum);
    };

    auto norm_rows = [&]() {
        comb = ggml_div(ctx0, comb, ggml_sum_rows(ctx0, comb));
    };

    norm_cols();
    for (uint32_t i = 1; i < hparams.dsv4_hc_sinkhorn_iters; ++i) {
        norm_rows();
        norm_cols();
    }

    return comb;
}

ggml_tensor * llama_model_xing4::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        ggml_tensor ** post,
        ggml_tensor ** comb,
        int il) const {
    const int64_t hc         = hparams.dsv4_hc_mult;
    const int64_t hc_dim     = hc*n_embd;
    const int64_t hc_mix_dim = (2 + hc)*hc;
    const int64_t nt         = x->ne[2];

    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);
    GGML_ASSERT(hc_fn->ne[0] == hc_dim && hc_fn->ne[1] == hc_mix_dim);

    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }

    ggml_tensor * flat  = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, ggml_rms_norm(ctx0, flat, norm_rms_eps));
    cb(mixes, "hc_mixes", il);

    auto scale_at = [&](int64_t i) {
        return ggml_view_1d(ctx0, hc_scale, 1, i*sizeof(float));
    };
    auto base_at = [&](int64_t n, int64_t i) {
        return ggml_view_1d(ctx0, hc_base, n, i*sizeof(float));
    };
    auto mix_at = [&](int64_t n, int64_t i) {
        return ggml_view_2d(ctx0, mixes, n, nt, mixes->nb[1], i*sizeof(float));
    };

    // pre = sigmoid(mixes[0:hc]*scale[0] + base[0:hc]), eps is 0
    ggml_tensor * pre = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, mix_at(hc, 0), scale_at(0)), base_at(hc, 0)));
    cb(pre, "hc_pre", il);

    // post = magnitude*sigmoid(mixes[hc:2hc]*scale[1] + base[hc:2hc])
    ggml_tensor * po = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul(ctx0, mix_at(hc, hc), scale_at(1)), base_at(hc, hc)));
    *post = ggml_scale(ctx0, po, hparams.hc_magnitude);
    cb(*post, "hc_post", il);

    // comb logits mixes[2hc:]*scale[2] + base[2hc:], clamped. The row r of the matrix is contiguous.
    ggml_tensor * lg = ggml_add(ctx0, ggml_mul(ctx0, mix_at(hc*hc, 2*hc), scale_at(2)), base_at(hc*hc, 2*hc));
    lg = ggml_clamp(ctx0, lg, -XING4_HC_CLAMP, XING4_HC_CLAMP);

    if (cparams.fused_dsv4_hc_comb) {
        // the fused op applies scale and base itself: feed it the clamped logits with unit scale and no base
        ggml_tensor * mixes_c = ggml_concat(ctx0, mix_at(2*hc, 0), lg, 0);
        ggml_tensor * unit    = ggml_fill(ctx0, hc_scale, 1.0f);
        ggml_tensor * zero    = ggml_fill(ctx0, hc_base,  0.0f);
        GGML_ASSERT(mixes_c->ne[0] == hc_mix_dim);

        *comb = ggml_dsv4_hc_comb(ctx0, mixes_c, unit, zero, XING4_HC_EPS, (int32_t) hparams.dsv4_hc_sinkhorn_iters);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_COMB, *comb, il});
    } else {
        *comb = build_hc_sinkhorn(ggml_reshape_3d(ctx0, lg, hc, hc, nt), il);
    }
    cb(*comb, "hc_comb", il);

    // sum_h x[:, h]*pre[h]
    if (cparams.fused_dsv4_hc_pre) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, pre);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih*x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, pre, 1, nt, pre->nb[1], ih*pre->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }
    return result;
}

ggml_tensor * llama_model_xing4::graph::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        ggml_tensor * comb,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];

    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hc);

    // build_hc_pre makes comb as [c, r], the post op wants [dst, src] = [r, c]
    comb = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));

    if (cparams.fused_dsv4_hc_post) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, comb);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        cb(result, "hc_post_out", il);
        return result;
    }

    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], dst*post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);

        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], src*residual->nb[1]);
            ggml_tensor * comb_ds = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2], dst*comb->nb[0] + src*comb->nb[1]);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_ds));
        }

        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }
    cb(out, "hc_post_out", il);
    return out;
}

// MLA attention with the absorbed K up-projection, as the is_mla branch of deepseek2.cpp
ggml_tensor * llama_model_xing4::graph::build_attention(
        const llama_layer & layer,
        llm_graph_input_attn_k * inp_attn,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        float kq_scale,
        int il) const {
    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    // the rope factor that cancels the mscale of the yarn rope, so that only kq_scale carries it (as ik)
    const float attn_factor_rope = 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale));

    ggml_tensor * q = ggml_mul_mat(ctx0, layer.wq_a, cur);
    cb(q, "q", il);
    q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(q, "q", il);
    q = ggml_mul_mat(ctx0, layer.wq_b, q);
    cb(q, "q", il);

    // {n_embd_head_k, n_head, n_tokens}
    q = ggml_reshape_3d(ctx0, q, n_embd_head_k, n_head, n_tokens);

    ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, layer.wkv_a_mqa, cur);
    cb(kv_cmpr_pe, "kv_cmpr_pe", il);

    // split into {kv_lora_rank, n_tokens}
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    cb(kv_cmpr, "kv_cmpr", il);

    // and {n_embd_head_qk_rope, 1, n_tokens}
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
    cb(k_pe, "k_pe", il);

    k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor_rope, beta_fast, beta_slow);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    // {n_embd_head_qk_nope, n_head, n_tokens}
    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens, q->nb[1], q->nb[2], 0);
    cb(q_nope, "q_nope", il);

    // {n_embd_head_qk_rope, n_head, n_tokens}
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
            q->nb[1], q->nb[2], ggml_row_size(q->type, n_embd_head_qk_nope));
    cb(q_pe, "q_pe", il);

    q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor_rope, beta_fast, beta_slow);
    cb(q_pe, "q_pe", il);

    // {n_embd_head_qk_nope, n_tokens, n_head}
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    cb(q_nope, "q_nope_perm", il);

    // {kv_lora_rank, n_tokens, n_head}
    ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
    cb(q_nope_absorbed, "q_nope_absorbed", il);

    // {kv_lora_rank, n_head, n_tokens}
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
    cb(q_nope_absorbed, "q_nope_absorbed_perm", il);

    // {kv_lora_rank + n_embd_head_qk_rope, n_head, n_tokens}, rope goes last as in deepseek2.cpp
    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
    cb(Qcur, "Qcur", il);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    cb(kv_cmpr, "kv_cmpr_reshape", il);

    // {kv_lora_rank + n_embd_head_qk_rope, 1, n_tokens}
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    cb(Kcur, "Kcur", il);

    // {kv_lora_rank, 1, n_tokens}
    ggml_tensor * Vcur = kv_cmpr;
    cb(Vcur, "Vcur", il);

    return build_attn(inp_attn,
            layer.wo, nullptr, layer.wo_s,
            Qcur, Kcur, Vcur, nullptr, nullptr, layer.wv_b, kq_scale, il);
}

llama_model_xing4::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    // same mscale as deepseek2.cpp, without the yarn log multiplier (ik does not read it for xing4)
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();
    GGML_ASSERT(ext_factor >= 0.0f);
    const float attn_factor_org = attn_factor * (1.0f + 0.1f * logf(1.0f / freq_scale));
    const float mscale   = attn_factor_org * (1.0f + 0.1f * hparams.rope_yarn_log_mul * logf(1.0f / freq_scale));
    const float kq_scale = mscale * mscale / sqrtf(float(n_embd_head_k));

    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    cb(inp, "inp_embd", -1);

    // every token starts with hc copies of its embedding
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_k();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        cur = build_hc_pre(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post, &comb, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(layer, inp_attn, cur, inp_pos, kq_scale, il);
        cb(cur, "attn_out", il);

        // the FFN of the last layer only runs on the output rows
        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur      = ggml_get_rows(ctx0, cur, inp_out_ids);
            residual = ggml_reshape_3d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, residual, n_embd*hc, n_tokens), inp_out_ids),
                    n_embd, hc, n_outputs);
            post     = ggml_get_rows(ctx0, post, inp_out_ids);
            comb     = ggml_reshape_3d(ctx0,
                    ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, comb, hc*hc, n_tokens), inp_out_ids),
                    hc, hc, n_outputs);
        }

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        cur = build_hc_pre(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr,
                    layer.ffn_gate_up_exps);
            cb(moe_out, "ffn_moe_out", il);

            ggml_tensor * ffn_shexp = build_ffn(cur,
                    layer.ffn_up_shexp,   nullptr, nullptr,
                    layer.ffn_gate_shexp, nullptr, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        }

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "l_out", il);
    }

    // mean of the hc streams
    cur = ggml_view_2d(ctx0, inpL, n_embd, inpL->ne[2], inpL->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        cur = ggml_add(ctx0, cur, ggml_view_2d(ctx0, inpL, n_embd, inpL->ne[2], inpL->nb[2], s*inpL->nb[1]));
    }
    cur = ggml_scale(ctx0, cur, 1.0f/hc);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
