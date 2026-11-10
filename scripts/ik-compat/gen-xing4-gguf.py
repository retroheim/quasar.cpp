#!/usr/bin/env python3
# Synthetic random-weight "xing4_0" GGUF with the tensor and key names of ik_llama.cpp PR 2832.
# There is no real Xing4.0 checkpoint here, so this is the only fixture: it checks that the graph
# structure agrees with ik_llama.cpp (perplexity per chunk) and between backends, not the quality.
#   python3 gen-xing4-gguf.py <gguf-py dir> out.gguf <seed>
# Environment: STDEV (matrices, 0.05), FNSTD (hc_fn, 0.05), HCSCALE (hc_scale, 0.5), HCBASE (hc_base std, 0.5),
#   COMBBASE (std of the comb part of hc_base, default HCBASE: 40 makes the comb logits exceed the clamp only),
#   OUTSTD (output.weight, 0.3: logits far apart, perplexity 1e4 and up; 0.08 gives logits of order 1),
#   MTP=1 appends a NextN layer (no mHC tensors), NEXTN_KEY=1 also writes nextn_predict_layers,
#   GATING=none|softmax|sigmoid (none leaves the key out, 'softmax' is the default of the loader),
#   MAGNITUDE (2.0), ITERS (8), NLAYER (4 main layers, the first one dense), TIED=1 leaves out output.weight,
#   YARN=1 writes YaRN rope scaling (factor 4, original context 64), YARN_LOGMUL=<x> adds the log multiplier key,
#   LEGACY_KV=0 writes key_length/value_length/head_count_kv as the MLA cache wants them (576/512/1),
#   default is what the HF converter of ik writes (192/128/n_head).
import os
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])  # gguf-py
import gguf

out, seed = sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(seed)

env = os.environ.get
stdev, fnstd, hcscale, hcbase = float(env("STDEV", "0.05")), float(env("FNSTD", "0.05")), float(env("HCSCALE", "0.5")), float(env("HCBASE", "0.5"))
n_main = int(env("NLAYER", "4"))
n_mtp = 1 if env("MTP") == "1" else 0
n_layer = n_main + n_mtp
n_dense = 1
hc, iters, magnitude = 4, int(env("ITERS", "8")), float(env("MAGNITUDE", "2.0"))
n_embd, n_head, q_lora, kv_lora, rope, nope, v_head = 128, 2, 96, 512, 64, 128, 128
k_mla = nope + rope
n_ff, n_expert, n_used, n_ff_exp, n_shared = 192, 8, 2, 64, 1
hc_dim, hc_mix = hc * n_embd, hc * (hc + 2)

# vocab: unk, bos, eos, 256 bytes, a few pieces
tokens = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
types = [2, 3, 3] + [6] * 256
pieces = ["▁"] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["▁" + chr(c) for c in range(ord("a"), ord("z") + 1)]
pieces += ["▁the", "▁of", "▁and", "▁to", "ing", "ion", "er", "th", "he", "in"]
tokens += pieces
types += [1] * len(pieces)
scores = [0.0] * 3 + [0.0] * 256 + [-float(i) for i in range(len(pieces))]
n_vocab = len(tokens)

a = "xing4_0"
w = gguf.GGUFWriter(out, a)
w.add_name("synthetic-xing4")
w.add_uint32(f"{a}.context_length", 256)
w.add_uint32(f"{a}.embedding_length", n_embd)
w.add_uint32(f"{a}.block_count", n_layer)
w.add_uint32(f"{a}.feed_forward_length", n_ff)
w.add_uint32(f"{a}.attention.head_count", n_head)
if env("LEGACY_KV") == "0":
    w.add_uint32(f"{a}.attention.head_count_kv", 1)
    w.add_uint32(f"{a}.attention.key_length", kv_lora + rope)
    w.add_uint32(f"{a}.attention.value_length", kv_lora)
else:
    w.add_uint32(f"{a}.attention.head_count_kv", n_head)
    w.add_uint32(f"{a}.attention.key_length", k_mla)
    w.add_uint32(f"{a}.attention.value_length", v_head)
w.add_uint32(f"{a}.attention.key_length_mla", k_mla)
w.add_uint32(f"{a}.attention.value_length_mla", v_head)
w.add_uint32(f"{a}.attention.q_lora_rank", q_lora)
w.add_uint32(f"{a}.attention.kv_lora_rank", kv_lora)
w.add_float32(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)
w.add_uint32(f"{a}.rope.dimension_count", rope)
w.add_float32(f"{a}.rope.freq_base", 10000.0)
if env("YARN") == "1":
    w.add_rope_scaling_type(gguf.RopeScalingType.YARN)
    w.add_rope_scaling_factor(4.0)
    w.add_rope_scaling_orig_ctx_len(64)
    if env("YARN_LOGMUL"):
        w.add_rope_scaling_yarn_log_mul(float(env("YARN_LOGMUL")))
w.add_uint32(f"{a}.leading_dense_block_count", n_dense)
w.add_uint32(f"{a}.expert_count", n_expert)
w.add_uint32(f"{a}.expert_used_count", n_used)
w.add_uint32(f"{a}.expert_feed_forward_length", n_ff_exp)
w.add_uint32(f"{a}.expert_shared_count", n_shared)
w.add_float32(f"{a}.expert_weights_scale", 1.5)
w.add_bool(f"{a}.expert_weights_norm", True)
gating = env("GATING", "none")
if gating != "none":
    w.add_uint32(f"{a}.expert_gating_func", {"softmax": 1, "sigmoid": 2}[gating])
w.add_uint32(f"{a}.hyper_connection.count", hc)
w.add_uint32(f"{a}.hyper_connection.sinkhorn_iterations", iters)
w.add_float32(f"{a}.hyper_connection.epsilon", 1e-6)
w.add_float32(f"{a}.hyper_connection.magnitude", magnitude)
if n_mtp and env("NEXTN_KEY") == "1":
    w.add_uint32(f"{a}.nextn_predict_layers", n_mtp)

w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores(scores)
w.add_token_types(types)
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
w.add_add_space_prefix(True)


def mat(*shape, std=None):
    return rng.normal(0.0, stdev if std is None else std, size=shape).astype(np.float32)


def norm(n):
    return (1.0 + rng.normal(0.0, 0.1, size=n)).astype(np.float32)


# gguf shapes are given in numpy order (reversed ne)
w.add_tensor("token_embd.weight", mat(n_vocab, n_embd, std=0.3))
w.add_tensor("output_norm.weight", norm(n_embd))
if not env("TIED"):
    w.add_tensor("output.weight", mat(n_vocab, n_embd, std=float(env("OUTSTD", "0.3"))))
for i in range(n_layer):
    p = f"blk.{i}."
    mtp = i >= n_main
    w.add_tensor(p + "attn_norm.weight", norm(n_embd))
    w.add_tensor(p + "ffn_norm.weight", norm(n_embd))
    if not mtp:
        for site in ("attn", "ffn"):
            w.add_tensor(p + f"hc_{site}_fn.weight", mat(hc_mix, hc_dim, std=fnstd))
            base = rng.normal(0.0, hcbase, size=hc_mix).astype(np.float32)
            base[2 * hc:] = rng.normal(0.0, float(env("COMBBASE", hcbase)), size=hc_mix - 2 * hc).astype(np.float32)
            w.add_tensor(p + f"hc_{site}_base.weight", base)
            w.add_tensor(p + f"hc_{site}_scale.weight", (hcscale * (1.0 + rng.normal(0.0, 0.2, size=3))).astype(np.float32))
    w.add_tensor(p + "attn_q_a.weight", mat(q_lora, n_embd))
    w.add_tensor(p + "attn_q_a_norm.weight", norm(q_lora))
    w.add_tensor(p + "attn_q_b.weight", mat(n_head * k_mla, q_lora))
    w.add_tensor(p + "attn_kv_a_mqa.weight", mat(kv_lora + rope, n_embd))
    w.add_tensor(p + "attn_kv_a_norm.weight", norm(kv_lora))
    w.add_tensor(p + "attn_k_b.weight", mat(n_head, kv_lora, nope))
    w.add_tensor(p + "attn_v_b.weight", mat(n_head, v_head, kv_lora))
    w.add_tensor(p + "attn_output.weight", mat(n_embd, n_head * v_head))
    if i < n_dense:
        w.add_tensor(p + "ffn_gate.weight", mat(n_ff, n_embd))
        w.add_tensor(p + "ffn_up.weight", mat(n_ff, n_embd))
        w.add_tensor(p + "ffn_down.weight", mat(n_embd, n_ff))
    else:
        w.add_tensor(p + "ffn_gate_inp.weight", mat(n_expert, n_embd, std=0.3))
        w.add_tensor(p + "exp_probs_b.bias", rng.normal(0.0, 0.1, size=n_expert).astype(np.float32))
        w.add_tensor(p + "ffn_gate_exps.weight", mat(n_expert, n_ff_exp, n_embd))
        w.add_tensor(p + "ffn_up_exps.weight", mat(n_expert, n_ff_exp, n_embd))
        w.add_tensor(p + "ffn_down_exps.weight", mat(n_expert, n_embd, n_ff_exp))
        w.add_tensor(p + "ffn_gate_shexp.weight", mat(n_ff_exp * n_shared, n_embd))
        w.add_tensor(p + "ffn_up_shexp.weight", mat(n_ff_exp * n_shared, n_embd))
        w.add_tensor(p + "ffn_down_shexp.weight", mat(n_embd, n_ff_exp * n_shared))
    if mtp:
        w.add_tensor(p + "nextn.eh_proj.weight", mat(n_embd, 2 * n_embd))
        w.add_tensor(p + "nextn.enorm.weight", norm(n_embd))
        w.add_tensor(p + "nextn.hnorm.weight", norm(n_embd))
        w.add_tensor(p + "nextn.embed_tokens.weight", mat(n_vocab, n_embd))
        w.add_tensor(p + "nextn.shared_head_head.weight", mat(n_vocab, n_embd))
        w.add_tensor(p + "nextn.shared_head_norm.weight", norm(n_embd))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, "n_vocab", n_vocab, "n_layer", n_layer)
