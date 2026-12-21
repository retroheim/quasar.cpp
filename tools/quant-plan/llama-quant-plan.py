#!/usr/bin/env python3
"""llama-quant-plan: per-tensor quantization + expert residency plan for one machine and one model.

Reads a GGUF (tensor list + metadata, no tensor data) or a model description derived from a Hugging Face
config.json, plus a hardware description (GPUs, RAM, SSD tiers), and produces:

  * a per-tensor-class quant type (attention / shared experts / embeddings / output at high precision,
    routed experts at the fastest low-bit type that meets the chosen quality profile)
  * where each class lives (VRAM per GPU, RAM tier, Optane blob tier, NVMe source) and the expected
    decode speed from a simple bandwidth model
  * ready-to-run llama-quantize and llama-server command lines

Standard library only, so it runs without numpy/gguf-py. Every speed and quality number is an estimate:
validate with llama-bench and llama-perplexity --kl-divergence on the target machine.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field, asdict
from typing import TypedDict

GIB = 1024 ** 3
MIB = 1024 ** 2

# ggml type id -> (name, block size, bytes per block). Mirrors ggml/include/ggml.h of quasar.cpp,
# including the PrismML (PQ2_0/PTQ1_0), TheTom (TQ*/CR/TURBO) and ik_llama.cpp (Q6_0, IQ*_K/KS/KL) types.
GGML_TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18), 3: ("q4_1", 32, 20), 6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24), 8: ("q8_0", 32, 34), 9: ("q8_1", 32, 36), 10: ("q2_K", 256, 84), 11: ("q3_K", 256, 110),
    12: ("q4_K", 256, 144), 13: ("q5_K", 256, 176), 14: ("q6_K", 256, 210), 15: ("q8_K", 256, 292),
    16: ("iq2_xxs", 256, 66), 17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98), 19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18), 21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1), 25: ("i16", 1, 2), 26: ("i32", 1, 4), 27: ("i64", 1, 8), 28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56), 30: ("bf16", 1, 2), 34: ("tq1_0", 256, 54), 35: ("tq2_0", 256, 66),
    39: ("mxfp4", 32, 17), 40: ("nvfp4", 64, 36), 41: ("q1_0", 128, 18), 42: ("q2_0", 64, 18),
    45: ("tq3_1s", 32, 16), 46: ("tq4_1s", 32, 20), 48: ("q8_cr", 256, 272), 49: ("q5_cr", 256, 176),
    50: ("q6_cr", 256, 210), 133: ("q6_0", 32, 26), 137: ("iq2_k", 256, 76), 138: ("iq3_k", 256, 110),
    139: ("iq4_k", 256, 144), 140: ("iq5_k", 256, 176), 141: ("iq6_k", 256, 212), 142: ("pq2_0", 128, 34),
    143: ("ptq1_0", 128, 28), 144: ("iq4_ks", 256, 136), 145: ("iq2_ks", 256, 70), 146: ("iq4_kss", 256, 128),
    152: ("iq5_ks", 256, 168), 156: ("iq3_ks", 256, 102), 157: ("iq2_kl", 256, 86),
}
TYPE_BY_NAME = {v[0]: (k, v[1], v[2]) for k, v in GGML_TYPES.items()}


def bpw(type_name: str) -> float:
    if type_name == "source":
        return float("nan")  # resolved per class from the source GGUF (see class_bytes)
    _, blk, nbytes = TYPE_BY_NAME[type_name]
    return nbytes * 8.0 / blk


# Rough quality guidance for routed-expert types, as an estimated KLD vs BF16 on a large MoE at the
# same type for every routed expert. These are ESTIMATES assembled from public discussions, not
# measurements on any specific model; always confirm with llama-perplexity --kl-divergence:
#   - ik_llama.cpp IQ*_K / IQ*_KS / IQ2_KL PRs and discussions (ikawrakow/ik_llama.cpp #89, #116, #602)
#     report IQ*_K at 0.2-0.4 bpw lower than the K-quant of similar perplexity
#   - llama.cpp k-quant/i-quant tables (ggml-org/llama.cpp #1684, #5747) for Q*_K and IQ*_XS/S
#   - PrismML Bonsai cards: PTQ1_0/PQ2_0 are lossless only for ternary-trained models; for ordinary
#     models they behave like plain 2-bit quants (huggingface.co/prism-ml)
# kld: smaller is better. ternary_ok: lossless on ternary-trained weights.
QUALITY = {
    "ptq1_0":  {"kld": 0.40,  "ternary_ok": True},
    "pq2_0":   {"kld": 0.25,  "ternary_ok": True},
    "q2_0":    {"kld": 0.28,  "ternary_ok": True},
    "iq2_ks":  {"kld": 0.14},
    "iq2_k":   {"kld": 0.11},
    "iq2_kl":  {"kld": 0.08},
    "q2_K":    {"kld": 0.15},
    "iq3_ks":  {"kld": 0.05},
    "iq3_k":   {"kld": 0.04},
    "q3_K":    {"kld": 0.06},
    "tq3_1s":  {"kld": 0.045},
    "iq4_kss": {"kld": 0.025},
    "iq4_ks":  {"kld": 0.018},
    "iq4_k":   {"kld": 0.016},
    "tq4_1s":  {"kld": 0.020},
    "q4_K":    {"kld": 0.022},
    "iq5_ks":  {"kld": 0.008},
    "q5_K":    {"kld": 0.009},
    "q6_K":    {"kld": 0.004},
    "q8_0":    {"kld": 0.001},
}

class Profile(TypedDict):
    max_kld: float
    dense: list[str]


# quality profiles: max estimated routed-expert KLD, and the precision ladder for the always-read
# (dense) part, best first. The dense ladder is walked down only if the dense part would not leave
# room in VRAM for KV, buffers and a useful expert tier.
PROFILES: dict[str, Profile] = {
    "aggressive": {"max_kld": 0.15, "dense": ["q6_K", "q5_K", "q4_K", "iq4_ks", "iq3_k"]},
    "balanced":   {"max_kld": 0.06, "dense": ["q8_0", "q6_K", "q5_K", "q4_K", "iq4_ks"]},
    "quality":    {"max_kld": 0.02, "dense": ["q8_0", "q6_K", "q5_K", "q4_K"]},
}

# KV cache options, most precise first: (name, bytes per element for K and V)
KV_LADDER = [("f16", 2.0), ("q8_0", 34 / 32), ("turbo4", 4.25 / 8), ("turbo3", 3.5 / 8), ("turbo2", 2.5 / 8)]

# share of the CPU-computed / SSD-read part of a miss that prefetch hides behind other work (estimate)
PREFETCH_HIDE = 0.3

# LRU hit-rate curve H(c) = c ** alpha for a cache holding fraction c of all routed experts.
# Calibrated on upstream llama.cpp PR #27861: LRU over 128 of 512 experts (c = 0.25) hit ~81% on a
# real routing trace, so alpha = ln(0.81) / ln(0.25) = 0.152.
HIT_ALPHA = math.log(0.81) / math.log(0.25)


def hit_rate(c: float, alpha: float = HIT_ALPHA) -> float:
    if c <= 0.0:
        return 0.0
    return min(1.0, c ** alpha)


# ---------------------------------------------------------------------------------------------------
# model inventory


@dataclass
class TensorClass:
    name: str               # routed, shared, attention, embed, output, lookup, other, small
    params: float = 0.0     # total parameters
    per_token: float = 0.0  # parameters read per decoded token
    pattern: str = ""       # llama-quantize --tensor-type regex
    src_bytes: float = 0.0  # bytes in the source GGUF (0 if unknown)


@dataclass
class Model:
    name: str
    arch: str
    n_layer: int
    n_moe_layer: int
    n_expert: int
    n_expert_used: int
    expert_params: float            # parameters of one routed expert (up + gate + down)
    classes: dict = field(default_factory=dict)
    kv_elems_per_token: float = 0.0  # K+V elements per token over all attention layers
    ternary: bool = False
    assumptions: list = field(default_factory=list)
    source: str = ""

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and self.n_expert_used > 0


CLASS_PATTERNS = [
    ("routed",    r"blk\.\d+\.ffn_(up|gate|down|gate_up)_exps", r"ffn_(up|gate|down|gate_up)_exps"),
    ("shared",    r"_shexp",                                   r"_shexp"),
    ("lookup",    r"engram|per_layer_token_embd|ngram",        r"engram|per_layer_token_embd|ngram"),
    ("embed",     r"^token_embd\.",                            r"token_embd"),
    ("output",    r"^output\.weight$",                         r"^output\.weight"),
    ("small",     r"ffn_gate_inp|exp_probs_b|norm|_b$|\.bias$", ""),
    ("attention", r"attn|ssm_|indexer|\.wq|\.wk|\.wv|\.wo|latent|hc_", r"attn|ssm_|indexer|latent|hc_"),
]


def classify(name: str) -> str:
    for cls, rx, _ in CLASS_PATTERNS:
        if re.search(rx, name):
            return cls
    return "other"


class GGUFReader:
    """Minimal GGUF metadata + tensor-info reader (no tensor data)."""

    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path: str):
        self.kv: dict = {}
        self.tensors: list = []  # (name, shape, type_id)
        with open(path, "rb") as f:
            self._f = f
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            (self.version,) = struct.unpack("<I", f.read(4))
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            for _ in range(n_kv):
                key = self._str()
                (vt,) = struct.unpack("<I", f.read(4))
                self.kv[key] = self._val(vt)
            for _ in range(n_tensors):
                name = self._str()
                (nd,) = struct.unpack("<I", f.read(4))
                shape = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                (ty,) = struct.unpack("<I", f.read(4))
                f.read(8)  # offset
                self.tensors.append((name, shape, ty))

    def _str(self) -> str:
        (n,) = struct.unpack("<Q", self._f.read(8))
        return self._f.read(n).decode("utf-8", errors="replace")

    def _val(self, vt: int):
        if vt in self.SCALAR:
            fmt = self.SCALAR[vt]
            return struct.unpack(fmt, self._f.read(struct.calcsize(fmt)))[0]
        if vt == 8:
            return self._str()
        if vt == 9:
            (at,) = struct.unpack("<I", self._f.read(4))
            (n,) = struct.unpack("<Q", self._f.read(8))
            if at in self.SCALAR and n > 4096:  # skip big arrays (tokenizer)
                self._f.seek(n * struct.calcsize(self.SCALAR[at]), 1)
                return None
            return [self._val(at) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vt}")


def tensor_bytes(shape, type_id: int) -> float:
    name, blk, nbytes = GGML_TYPES.get(type_id, ("?", 1, 2))
    n = 1
    for d in shape:
        n *= d
    b = n / blk * nbytes
    if name.endswith(("_ks", "_kss", "_kl")):
        b += 4 * (n // max(1, shape[0]))  # per-row scale
    return b


def model_from_gguf(path: str) -> Model:
    paths = [path]
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if m:
        paths = sorted(glob.glob(f"{m.group(1)}-*-of-{m.group(3)}.gguf"))
    kv: dict = {}
    tensors: list = []
    for p in paths:
        r = GGUFReader(p)
        kv.update(r.kv)
        tensors.extend(r.tensors)
    arch = kv.get("general.architecture", "?")
    g = lambda k, d=0: kv.get(f"{arch}.{k}", d)  # noqa: E731
    n_layer = int(g("block_count", 0))
    n_expert = int(g("expert_count", 0))
    n_used = int(g("expert_used_count", 0))
    classes: dict = {}
    expert_params = 0.0
    moe_layers = set()
    for name, shape, ty in tensors:
        cls = classify(name)
        n = 1
        for d in shape:
            n *= d
        tc = classes.setdefault(cls, TensorClass(cls))
        tc.params += n
        tc.src_bytes += tensor_bytes(shape, ty)
        if cls == "routed":
            layer = re.search(r"blk\.(\d+)\.", name)
            if layer is None:
                raise ValueError(f"missing layer number in routed tensor {name}")
            moe_layers.add(int(layer.group(1)))
            n_exp = shape[2] if len(shape) >= 3 else 1
            expert_params += n / max(1, n_exp)
            tc.per_token += n / max(1, n_exp) * max(1, n_used)
        elif cls == "embed":
            tc.per_token += shape[0]  # one row per token
        elif cls == "lookup":
            tc.per_token += 0.0  # a handful of rows; negligible against the rest
        else:
            tc.per_token += n
    for cls, _, pat in CLASS_PATTERNS:
        if cls in classes:
            classes[cls].pattern = pat
    if "other" in classes:
        classes["other"].pattern = ""
    n_moe = max(1, len(moe_layers))
    expert_params = expert_params / n_moe if moe_layers else 0.0
    # KV: per layer K and V elements (GQA heads x head dims); MLA models store the compressed latent
    n_head_kv = g("attention.head_count_kv", 0)
    if isinstance(n_head_kv, list):
        n_attn = sum(1 for x in n_head_kv if x)
        n_head_kv = max(n_head_kv) if n_head_kv else 0
    else:
        n_attn = n_layer
        interval = g("full_attention_interval", 0)
        if interval:
            n_attn = n_layer // int(interval)
    kl = g("attention.key_length", 0) or 0
    vl = g("attention.value_length", 0) or 0
    lora = g("attention.kv_lora_rank", 0) or 0
    if lora:
        per_layer = lora + (g("rope.dimension_count", 64) or 64)
    else:
        per_layer = n_head_kv * (kl + vl)
    name = kv.get("general.name", os.path.basename(path))
    ident = " ".join(str(kv.get(k, "")) for k in ("general.name", "general.basename", "general.finetune")) + " " + path
    tern = bool(re.search(r"ternary|bonsai", ident, re.I)) or any(ty in (142, 143) for _, _, ty in tensors)
    return Model(name=str(name), arch=arch, n_layer=n_layer, n_moe_layer=len(moe_layers), n_expert=n_expert,
                 n_expert_used=n_used, expert_params=expert_params, classes=classes,
                 kv_elems_per_token=per_layer * n_attn, ternary=tern, source=path)


def model_from_hf(desc: dict) -> Model:
    """Model inventory from a Hugging Face config.json (optionally wrapped with planner hints)."""
    cfg = desc.get("config", desc)
    cfg = cfg.get("text_config", cfg)
    hint = desc.get("planner", {})
    h = cfg["hidden_size"]
    n_layer = cfg["num_hidden_layers"]
    n_expert = cfg.get("n_routed_experts") or cfg.get("num_experts") or cfg.get("num_local_experts") or 0
    n_used = cfg.get("num_experts_per_tok") or cfg.get("num_experts_per_token") or 0
    d_ff = cfg.get("moe_intermediate_size") or cfg.get("intermediate_size")
    d_in = cfg.get("routed_expert_hidden_size") or cfg.get("moe_latent_size") or h
    n_shared = cfg.get("n_shared_experts") or cfg.get("num_shared_experts") or 0
    first_dense = cfg.get("first_k_dense_replace", 0) or 0
    n_moe = n_layer - first_dense if n_expert else 0
    vocab = cfg["vocab_size"]
    expert_params = 3.0 * d_in * d_ff
    classes = {}
    routed = n_moe * n_expert * expert_params
    classes["routed"] = TensorClass("routed", routed, n_moe * n_used * expert_params, CLASS_PATTERNS[0][2])
    shared = n_moe * n_shared * 3.0 * h * d_ff
    if shared:
        classes["shared"] = TensorClass("shared", shared, shared, CLASS_PATTERNS[1][2])
    classes["embed"] = TensorClass("embed", vocab * h, h, CLASS_PATTERNS[3][2])
    if not cfg.get("tie_word_embeddings", False):
        classes["output"] = TensorClass("output", vocab * h, vocab * h, CLASS_PATTERNS[4][2])
    known = sum(c.params for c in classes.values())
    total = float(desc.get("total_params") or 0)
    rest = max(0.0, total - known)
    attn_pl = hint.get("attention_params_per_layer")
    lookup = hint.get("lookup_params", 0)
    if attn_pl:
        attn = attn_pl * n_layer
        classes["attention"] = TensorClass("attention", attn, attn, CLASS_PATTERNS[6][2])
        if lookup == "remainder":
            lk = max(0.0, rest - attn)
            if lk:
                classes["lookup"] = TensorClass("lookup", lk, 0.0, CLASS_PATTERNS[2][2])
    elif rest:
        # everything else is read every token (attention, latent projections, dense layers)
        classes["attention"] = TensorClass("attention", rest, rest, CLASS_PATTERNS[6][2])
    kv = hint.get("kv_elems_per_token_per_layer", 0) * hint.get("kv_layers", n_layer)
    return Model(name=desc.get("name", cfg.get("model_type", "hf-model")), arch=cfg.get("model_type", "?"),
                 n_layer=n_layer, n_moe_layer=n_moe, n_expert=n_expert, n_expert_used=n_used,
                 expert_params=expert_params, classes=classes, kv_elems_per_token=kv,
                 assumptions=list(desc.get("assumptions", [])), source=desc.get("source", ""))


def class_bytes(c: "TensorClass", ty: str, per_token: bool = False) -> float:
    """bytes of a tensor class (or bytes read per token) at type ty; "source" keeps the GGUF's own types"""
    n = c.per_token if per_token else c.params
    if c.name == "small":
        ty = "f32"
    if ty == "source":
        return c.src_bytes * (n / c.params if c.params else 0.0)
    return n * bpw(ty) / 8.0


# ---------------------------------------------------------------------------------------------------
# hardware + cost model


def load_cpu_rates(path: str) -> dict:
    """Per-type CPU expert streaming GB/s from the llama-expert-cost cache (measured with 4 threads)."""
    rates: dict = {}
    if not path or not os.path.exists(path):
        return rates
    with open(path, errors="replace") as f:
        lines = f.readlines()
    for line in lines:
        m = re.match(r"v1\|type:([\w]+)\|.*?threads:(\d+).*?\tt \d+ ([0-9.eE+-]+)", line)
        if m:
            ty, thr, gbps = m.group(1), int(m.group(2)), float(m.group(3))
            rates[ty] = max(rates.get(ty, 0.0), gbps * 4.0 / max(1, thr))
    return rates


@dataclass
class Plan:
    profile: str
    routed_type: str
    dense_type: str
    kv_type: str
    ctx: int
    n_parallel: int
    sizes_gib: dict
    placement_gib: dict
    per_gpu_expert_mib: list
    tensor_split: list
    hit: dict
    tok_s: float
    time_ms: dict
    est_routed_kld: float
    warnings: list
    candidates: list


def layer_split(vram: list, reserve: float, layered: float) -> list:
    """-ts shares for the layers (dense weights + KV) that leave the same free VRAM on every GPU.

    The expert VRAM tier flag is one per-device size, so equal free VRAM lets every GPU hold a full tier;
    a plain VRAM-proportional split would cap the tier at the smallest card's leftover.
    """
    n = len(vram)
    room = [max(0.0, v - reserve) for v in vram]
    if layered <= 0:
        return [1.0 / n] * n
    free = (sum(room) - layered) / n
    share = [(r - free) / layered for r in room]
    if min(share) < 0.0:
        # a small card cannot reach the common free size without giving up all its layers (and an
        # expert tier is only useful on a GPU that owns layers): split proportional to room instead
        share = [r / sum(room) for r in room]
    return share


def kv_bytes(model: Model, kv_type: str, ctx: int, n_parallel: int) -> float:
    per_el = dict(KV_LADDER)[kv_type]
    return model.kv_elems_per_token * per_el * ctx * n_parallel


def evaluate(model: Model, hw: dict, routed_type: str, dense_type: str, kv_type: str, ctx: int,
             n_parallel: int, cpu_rates: dict, alpha: float) -> dict:
    gpus = hw["gpus"]
    eff = hw.get("gpu_mem_efficiency", 0.6)
    vram = [g["vram_gib"] * GIB for g in gpus]
    vram_total = sum(vram)
    reserve = hw.get("gpu_reserve_gib", 1.5) * GIB * len(gpus)

    routed = model.classes.get("routed")
    dense_cls = [c for k, c in model.classes.items() if k not in ("routed", "lookup")]
    dense_bytes = sum(class_bytes(c, dense_type) for c in dense_cls)
    dense_tok = sum(class_bytes(c, dense_type, True) for c in dense_cls)
    lookup = model.classes.get("lookup")
    lookup_bytes = class_bytes(lookup, "q4_K") if lookup else 0.0
    kvb = kv_bytes(model, kv_type, ctx, n_parallel)
    routed_bytes = class_bytes(routed, routed_type) if routed else 0.0
    routed_tok = class_bytes(routed, routed_type, True) if routed else 0.0
    share = layer_split(vram, hw.get("gpu_reserve_gib", 1.5) * GIB, dense_bytes + kvb)

    # the expert VRAM tier is one per-device size: every GPU gets the smallest leftover
    free = [max(0.0, v - hw.get("gpu_reserve_gib", 1.5) * GIB - sh * (dense_bytes + kvb)) for v, sh in zip(vram, share)]
    t0 = min(free) * len(free)
    t1 = hw["ram"]["expert_tier_gib"] * GIB
    blob = next((t for t in hw["tiers"] if t["kind"] == "blob"), None)
    src = next((t for t in hw["tiers"] if t["kind"] == "source"), {"read_gbps": 5.0})
    t2 = blob["capacity_gib"] * GIB if blob else 0.0
    warnings = []
    if vram_total - reserve - kvb < dense_bytes:
        warnings.append("dense part does not fit in VRAM at this precision; some of it would run on the CPU")

    # placement, fastest tier first
    p0 = min(routed_bytes, t0)
    p1 = min(routed_bytes - p0, t1)
    p2 = min(routed_bytes - p0 - p1, t2)
    p3 = routed_bytes - p0 - p1 - p2
    if routed_bytes > 0:
        c0, c1, c2 = p0 / routed_bytes, (p0 + p1) / routed_bytes, (p0 + p1 + p2) / routed_bytes
        h0, h1, h2 = hit_rate(c0, alpha), hit_rate(c1, alpha), hit_rate(c2, alpha)
    else:
        h0 = h1 = h2 = 1.0
    f0, f1, f2, f3 = h0, h1 - h0, h2 - h1, 1.0 - h2

    gpu_bw = sum(s * g["mem_gbps"] for s, g in zip(share, gpus)) * eff * 1e9
    link = sum(s * g["link_gbps"] for s, g in zip(share, gpus)) * 1e9
    ddr = hw["cpu"]["ddr_gbps"] * 1e9
    thr = hw["cpu"]["threads"]
    per4 = cpu_rates.get(routed_type, hw["cpu"].get("default_gbps_per_4_threads", 12.0))
    cpu = min(ddr, per4 * thr / 4.0 * 1e9)
    t1_rate = max(link, cpu)  # cost model picks zero-copy over PCIe or CPU compute, whichever is faster
    t2_rate = (blob["read_gbps"] if blob else src["read_gbps"]) * 1e9
    t3_rate = src["read_gbps"] * 1e9

    ms = {
        "dense_vram": dense_tok / gpu_bw * 1e3,
        "experts_vram": routed_tok * f0 / gpu_bw * 1e3,
        "experts_ram": routed_tok * f1 / t1_rate * 1e3,
        "experts_optane": routed_tok * f2 * (1.0 / t2_rate + (1.0 - PREFETCH_HIDE) / cpu) * 1e3,
        "experts_nvme": routed_tok * f3 * (1.0 / t3_rate + (1.0 - PREFETCH_HIDE) / cpu) * 1e3,
    }
    total_ms = sum(ms.values())
    # per-GPU expert tier in MiB, split like the layers
    per_gpu = [int(p0 / len(free) / MIB)] * len(free)
    return {
        "sizes": {"dense": dense_bytes, "routed": routed_bytes, "lookup": lookup_bytes, "kv": kvb},
        "placement": {"vram_experts": p0, "ram_experts": p1, "optane_experts": p2, "nvme_experts": p3},
        "per_gpu_mib": per_gpu,
        "ts": [round(x * 100, 1) for x in share],
        "hit": {"vram": f0, "ram": f1, "optane": f2, "nvme": f3},
        "ms": ms,
        "tok_s": 1000.0 / total_ms if total_ms > 0 else float("inf"),
        "warnings": warnings,
        "fits_vram": dense_bytes + kvb + routed_bytes + lookup_bytes <= vram_total - reserve,
    }


def routed_candidates(model: Model, profile: str) -> list:
    max_kld = PROFILES[profile]["max_kld"]
    out = []
    for ty, q in QUALITY.items():
        if q.get("ternary_ok") and not model.ternary:
            continue  # ternary formats only make sense for ternary-trained weights
        kld = 0.001 if (model.ternary and q.get("ternary_ok")) else q["kld"]
        if kld <= max_kld:
            out.append((ty, kld))
    return out


def plan(model: Model, hw: dict, profile: str, ctx: int, n_parallel: int, cpu_rates: dict,
         alpha: float = HIT_ALPHA) -> Plan:
    prof = PROFILES[profile]
    warnings = []
    if model.ternary and not model.is_moe:
        prof = Profile(max_kld=prof["max_kld"], dense=["source"])
    # dense precision: best rung that leaves >= 20% of VRAM for KV + experts (MoE) / fits (dense)
    vram_total = sum(g["vram_gib"] for g in hw["gpus"]) * GIB
    dense_type = prof["dense"][-1]
    for ty in prof["dense"]:
        d = sum(class_bytes(c, ty) for k, c in model.classes.items() if k not in ("routed", "lookup"))
        if d <= vram_total * (0.8 if model.is_moe else 0.95):
            dense_type = ty
            break
    else:
        warnings.append(f"dense part exceeds 80% of VRAM even at {dense_type}")
    if dense_type != prof["dense"][0]:
        warnings.append(f"dense precision lowered from {prof['dense'][0]} to {dense_type} to leave VRAM for experts/KV")

    # KV: most precise type that keeps the cache under 10% of VRAM (25% for dense models)
    kv_type = KV_LADDER[-1][0]
    for name, _ in KV_LADDER:
        if kv_bytes(model, name, ctx, n_parallel) <= vram_total * (0.10 if model.is_moe else 0.25):
            kv_type = name
            break

    cands = []
    if model.is_moe:
        for ty, kld in routed_candidates(model, profile):
            r = evaluate(model, hw, ty, dense_type, kv_type, ctx, n_parallel, cpu_rates, alpha)
            cands.append((r["tok_s"], ty, kld, r))
        if not cands:
            raise SystemExit(f"no routed-expert type meets profile {profile}")
        cands.sort(key=lambda x: (-x[0], x[2]))
        tok, routed_type, kld, best = cands[0]
    else:
        routed_type, kld = "-", 0.0
        best = evaluate(model, hw, "q8_0", dense_type, kv_type, ctx, n_parallel, cpu_rates, alpha)
    warnings += best["warnings"]
    if model.is_moe and (best["placement"]["optane_experts"] + best["placement"]["nvme_experts"]) > 0:
        # experts spill past RAM: show the most precise type that would stay in VRAM + RAM
        fit = None
        for ty, q in sorted(QUALITY.items(), key=lambda kv: kv[1]["kld"]):
            if q.get("ternary_ok") and not model.ternary:
                continue
            r = evaluate(model, hw, ty, dense_type, kv_type, ctx, n_parallel, cpu_rates, alpha)
            if r["placement"]["optane_experts"] + r["placement"]["nvme_experts"] <= 0:
                fit = (ty, q["kld"], r["tok_s"])
                break
        spill = best["placement"]["optane_experts"] + best["placement"]["nvme_experts"]
        if spill < 4 * GIB:
            warnings.append(f"routed experts spill only {spill / GIB:.1f} GiB past RAM: a slightly larger RAM tier "
                            "(--expert-ram-mib) or a smaller KV/context keeps them all in VRAM + RAM")
        elif fit:
            warnings.append(f"routed experts spill past RAM; {fit[0]} (est. KLD {fit[1]}) would stay in VRAM + RAM "
                            f"at ~{fit[2]:.1f} tok/s")
        else:
            warnings.append(f"routed experts exceed VRAM + RAM at every type with dense at {dense_type}; decode is SSD-bound (try a lower profile)")
    if best["fits_vram"]:
        warnings.append("fits in VRAM, no residency needed")
    return Plan(
        profile=profile, routed_type=routed_type, dense_type=dense_type, kv_type=kv_type, ctx=ctx,
        n_parallel=n_parallel,
        sizes_gib={k: round(v / GIB, 2) for k, v in best["sizes"].items()},
        placement_gib={k: round(v / GIB, 2) for k, v in best["placement"].items()},
        per_gpu_expert_mib=best["per_gpu_mib"],
        tensor_split=best["ts"],
        hit={k: round(v, 3) for k, v in best["hit"].items()},
        tok_s=round(best["tok_s"], 2),
        time_ms={k: round(v, 2) for k, v in best["ms"].items()},
        est_routed_kld=kld, warnings=warnings,
        candidates=[{"type": ty, "est_kld": k, "tok_s": round(t, 2)} for t, ty, k, _ in cands],
    )


# ---------------------------------------------------------------------------------------------------
# commands


def quantize_command(model: Model, p: Plan, src: str, out: str) -> tuple[str, list]:
    if p.dense_type == "source" and not model.is_moe:
        return f"none: {src} keeps its ternary weights (lossless for ternary-trained models)", []
    lines = []
    for k, c in model.classes.items():
        if not c.pattern or k == "small":
            continue
        ty = p.routed_type if k == "routed" else ("q4_K" if k == "lookup" else p.dense_type)
        if ty != "-":
            lines.append(f"{c.pattern}={ty}")
    base = p.dense_type.upper()
    cmd = f"llama-quantize --tensor-type-file {os.path.splitext(out)[0]}.tensor-types.txt {src} {out} {base}"
    return cmd, lines


def server_command(model: Model, hw: dict, p: Plan, gguf: str) -> str:
    ts = ",".join(f"{x:g}" for x in p.tensor_split)
    if p.dense_type == "source" and not model.is_moe:
        gguf = model.source
    parts = [f"llama-server -m {gguf} -ngl 99 -ts {ts} -fa on -c {p.ctx * p.n_parallel} -np {p.n_parallel}"]
    k = p.kv_type
    parts.append(f"-ctk {k} -ctv {k}" if k != "f16" else "-ctk f16 -ctv f16")
    if model.is_moe and not any("no residency" in w for w in p.warnings):
        vram_mib = min(p.per_gpu_expert_mib) if p.per_gpu_expert_mib else 0
        parts.append(f"--expert-vram-mib {vram_mib}")
        if p.placement_gib["ram_experts"] > 0:
            parts.append(f"--expert-ram-mib {int(hw['ram']['expert_tier_gib'] * 1024)}")
        blob = next((t for t in hw["tiers"] if t["kind"] == "blob"), None)
        if blob and p.placement_gib["optane_experts"] > 0:
            parts.append(f"--expert-blob-dir {blob.get('path', '/mnt/optane')} "
                         f"--expert-blob-mib {int(blob['capacity_gib'] * 1024)}")
        parts.append("--prefetch-experts router+temporal")
    return " ".join(parts)


def render(model: Model, hw: dict, p: Plan, qcmd: str, qlines: list, scmd: str) -> str:
    o = []
    o.append(f"model: {model.name} ({model.arch})  layers={model.n_layer}  "
             f"experts={model.n_expert} used={model.n_expert_used} moe_layers={model.n_moe_layer}"
             f"{'  [ternary-trained]' if model.ternary else ''}")
    o.append(f"hardware: {hw['name']}  profile: {p.profile}  ctx={p.ctx} x np={p.n_parallel}")
    o.append("")
    o.append(f"{'class':<10} {'params':>10} {'type':>8} {'GiB':>9}")
    for k, c in model.classes.items():
        ty = "f32" if k == "small" else (p.routed_type if k == "routed" else ("q4_K" if k == "lookup" else p.dense_type))
        gib = class_bytes(c, ty if ty != "-" else "q8_0") / GIB
        o.append(f"{k:<10} {c.params / 1e9:>9.2f}B {ty:>8} {gib:>9.2f}")
    o.append(f"{'kv':<10} {'':>10} {p.kv_type:>8} {p.sizes_gib['kv']:>9.2f}")
    o.append("")
    o.append("placement (GiB): " + ", ".join(f"{k}={v}" for k, v in p.placement_gib.items())
             + f"; per-GPU expert tier MiB={p.per_gpu_expert_mib}")
    o.append("expected share of routed-expert reads: " + ", ".join(f"{k}={v:.1%}" for k, v in p.hit.items()))
    o.append("decode time per token (ms): " + ", ".join(f"{k}={v}" for k, v in p.time_ms.items()))
    o.append(f"=> estimated decode: {p.tok_s} tok/s (single stream; estimate, validate with llama-bench)")
    if model.is_moe:
        o.append(f"routed experts: {p.routed_type} (est. KLD {p.est_routed_kld}); alternatives: "
                 + ", ".join(f"{c['type']} {c['tok_s']}t/s kld~{c['est_kld']}" for c in p.candidates[1:6]))
    for w in p.warnings:
        o.append(f"note: {w}")
    o.append("")
    o.append("quantize: " + qcmd)
    if qlines:
        o.append("  tensor types:\n    " + "\n    ".join(qlines))
    o.append("serve:    " + scmd)
    for a in model.assumptions:
        o.append(f"assumption: {a}")
    return "\n".join(o)


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf", help="model GGUF (first shard of a split model is enough)")
    src.add_argument("--hf-config", help="HF config.json, or a planner model file from tools/quant-plan/models/")
    ap.add_argument("--total-params", type=float, help="total parameters (with --hf-config; overrides the file)")
    ap.add_argument("--hw", default=os.path.join(here, "hardware", "quasar-server.json"), help="hardware JSON")
    ap.add_argument("--profile", choices=list(PROFILES), default="balanced")
    ap.add_argument("--ctx", type=int, default=32768, help="context per sequence")
    ap.add_argument("-np", "--parallel", type=int, default=1, help="parallel sequences")
    ap.add_argument("--hit-alpha", type=float, default=HIT_ALPHA, help="LRU hit curve exponent, H(c) = c^alpha")
    ap.add_argument("--cpu-cost-cache", default=os.path.expanduser("~/.cache/llama.cpp/expert-cost.txt"))
    ap.add_argument("--source-gguf", default="MODEL-BF16.gguf", help="source file for the quantize command")
    ap.add_argument("--out", default="MODEL-quasar.gguf", help="output file for the quantize command")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the table")
    args = ap.parse_args(argv)

    with open(args.hw) as f:
        hw = json.load(f)
    if args.gguf:
        model = model_from_gguf(args.gguf)
        source = args.gguf
    else:
        with open(args.hf_config) as f:
            desc = json.load(f)
        if args.total_params:
            desc["total_params"] = args.total_params
        model = model_from_hf(desc)
        source = args.source_gguf
    rates = load_cpu_rates(args.cpu_cost_cache)
    p = plan(model, hw, args.profile, args.ctx, args.parallel, rates, args.hit_alpha)
    qcmd, qlines = quantize_command(model, p, source if args.gguf else args.source_gguf, args.out)
    scmd = server_command(model, hw, p, args.out)
    if args.json:
        print(json.dumps({"model": {k: v for k, v in asdict(model).items() if k != "classes"},
                          "classes": {k: asdict(c) for k, c in model.classes.items()},
                          "plan": asdict(p), "quantize": {"command": qcmd, "tensor_types": qlines},
                          "serve": scmd}, indent=2))
    else:
        print(render(model, hw, p, qcmd, qlines, scmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
