#!/usr/bin/env python3
# Synthetic random-weight "ricursive" GGUF with the tensor and key names of ik_llama.cpp PR 2852.
# Run both engines on it to compare perplexity chunk by chunk (docs/quasar/IK-TRIAGE-W2-MODELS.md):
#   STDEV=0.15 CLAMP=0.5 python3 gen-ricursive-gguf.py <gguf-py dir> out.gguf <seed> [embedding_scale]
#   TIED=1 leaves out output.weight
import os
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])  # gguf-py
import gguf  # noqa: E402

out, seed = sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(seed)

n_layer, n_embd, n_head, n_head_kv, head, n_ff = 4, 64, 4, 2, 16, 96
n_swa, freq_base, clamp, stdev = 12, 1.0e6, float(os.environ.get("CLAMP", "0.4")), float(os.environ.get("STDEV", "0.4"))
pattern = [1, 1, 0, 1]  # 1 = sliding window + RoPE, 0 = global NoPE

# vocab: unk, bos, eos, 256 bytes, a few pieces
tokens = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
types = [2, 3, 3] + [6] * 256
pieces = ["▁"] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["▁" + chr(c) for c in range(ord("a"), ord("z") + 1)]
pieces += ["▁the", "▁of", "▁and", "▁to", "ing", "ion", "er", "th", "he", "in"]
tokens += pieces
types += [1] * len(pieces)
scores = [0.0] * 3 + [0.0] * 256 + [-float(i) for i in range(len(pieces))]
n_vocab = len(tokens)

w = gguf.GGUFWriter(out, "ricursive")
a = "ricursive"
w.add_name("synthetic-ricursive")
w.add_uint32(f"{a}.context_length", 256)
w.add_uint32(f"{a}.embedding_length", n_embd)
w.add_uint32(f"{a}.block_count", n_layer)
w.add_uint32(f"{a}.feed_forward_length", n_ff)
w.add_uint32(f"{a}.attention.head_count", n_head)
w.add_uint32(f"{a}.attention.head_count_kv", n_head_kv)
w.add_uint32(f"{a}.attention.key_length", head)
w.add_uint32(f"{a}.attention.value_length", head)
w.add_float32(f"{a}.attention.layer_norm_rms_epsilon", 1e-6)
w.add_uint32(f"{a}.attention.sliding_window", n_swa)
w.add_array(f"{a}.attention.sliding_window_pattern", pattern)
w.add_uint32(f"{a}.rope.dimension_count", head)
w.add_float32(f"{a}.rope.freq_base", freq_base)
w.add_array(f"{a}.swiglu_clamp", [clamp] * n_layer)
if len(sys.argv) > 4:
    w.add_float32(f"{a}.embedding_scale", float(sys.argv[4]))

w.add_tokenizer_model("llama")
w.add_token_list(tokens)
w.add_token_scores(scores)
w.add_token_types(types)
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
w.add_add_space_prefix(True)


def mat(*shape):
    return rng.normal(0.0, stdev, size=shape).astype(np.float32)


def norm(n):
    return (1.0 + rng.normal(0.0, 0.1, size=n)).astype(np.float32)


# gguf shapes are given in numpy order (reversed ne)
w.add_tensor("token_embd.weight", mat(n_vocab, n_embd))
w.add_tensor("output_norm.weight", norm(n_embd))
if not os.environ.get("TIED"):
    w.add_tensor("output.weight", mat(n_vocab, n_embd))
for i in range(n_layer):
    p = f"blk.{i}."
    w.add_tensor(p + "attn_norm.weight", norm(n_embd))
    w.add_tensor(p + "post_attention_norm.weight", norm(n_embd))
    w.add_tensor(p + "attn_q.weight", mat(head * n_head, n_embd))
    w.add_tensor(p + "attn_k.weight", mat(head * n_head_kv, n_embd))
    w.add_tensor(p + "attn_v.weight", mat(head * n_head_kv, n_embd))
    w.add_tensor(p + "attn_output.weight", mat(n_embd, head * n_head))
    w.add_tensor(p + "attn_q_norm.weight", norm(head))
    w.add_tensor(p + "attn_k_norm.weight", norm(head))
    w.add_tensor(p + "attn_gate.weight", mat(head * n_head, n_embd))
    w.add_tensor(p + "attn_vres_lambda.weight", rng.normal(0.0, 1.0, size=(1,)).astype(np.float32))
    w.add_tensor(p + "ffn_norm.weight", norm(n_embd))
    w.add_tensor(p + "post_ffw_norm.weight", norm(n_embd))
    w.add_tensor(p + "ffn_gate.weight", mat(n_ff, n_embd))
    w.add_tensor(p + "ffn_up.weight", mat(n_ff, n_embd))
    w.add_tensor(p + "ffn_down.weight", mat(n_embd, n_ff))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out, "n_vocab", n_vocab)
