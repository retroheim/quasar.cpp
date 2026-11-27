#!/usr/bin/env python3
"""Evaluate ternary storage on F16 K/V rows from a single-stream slot file."""

import argparse
import ctypes
import json
import struct
from itertools import chain
from pathlib import Path

import numpy as np


TRIT_POWERS = np.array([1, 3, 9, 27, 81], dtype=np.int16)


def read_exact(file, count):
    data = file.read(count)
    if len(data) != count:
        raise ValueError("truncated sequence file")
    return data


def unpack(file, layout):
    return struct.unpack(layout, read_exact(file, struct.calcsize(layout)))


def read_cache(file, layers, cell_ext_bytes):
    file_size = file.seek(0, 2)
    file.seek(0)
    magic, version, token_count = unpack(file, "<III")
    if (magic, version) != (0x67677371, 4):
        raise ValueError("expected a version 4 llama sequence file")
    file.seek(token_count * 4, 1)
    streams, cells = unpack(file, "<II")
    if streams != 1 or cells == 0 or cells > (file_size - file.tell()) // (12 + cell_ext_bytes):
        raise ValueError("expected one populated attention stream")
    for i in range(cells):
        position, n_seq = unpack(file, "<iI")
        if position != i or n_seq != 1:
            raise ValueError("expected contiguous positions in one sequence")
        read_exact(file, cell_ext_bytes + 4)
    if unpack(file, "<IIII") != (0, layers, 0, 0):
        raise ValueError("expected untransposed, unrotated attention rows and the requested layer count")
    for side in ("K", "V"):
        for layer in range(layers):
            kind, row_bytes = unpack(file, "<IQ")
            if kind != 1 or row_bytes < 2 or row_bytes % 2:
                raise ValueError("expected F16 attention rows")
            if row_bytes > (file_size - file.tell()) // cells:
                raise ValueError("truncated sequence file")
            values = np.frombuffer(read_exact(file, cells * row_bytes), dtype="<f2")
            yield side, layer, values.reshape(cells, row_bytes // 2).astype(np.float32)


def pack_trits(trits):
    width = trits.shape[-1]
    digits = np.pad(trits, ((0, 0), (0, (-width) % 5))) + 1
    return np.sum(digits.reshape(trits.shape[0], -1, 5) * TRIT_POWERS, axis=-1).astype(np.uint8)


def unpack_trits(packed, width):
    digits = ((packed[:, :, None] // TRIT_POWERS) % 3).astype(np.int8)
    return digits.reshape(packed.shape[0], -1)[:, :width] - 1


def hadamard(blocks):
    out = blocks.copy()
    step = 1
    while step < blocks.shape[1]:
        pairs = out.reshape(-1, 2 * step)
        left = pairs[:, :step].copy()
        pairs[:, :step] = left + pairs[:, step:]
        pairs[:, step:] = left - pairs[:, step:]
        step *= 2
    return out / np.sqrt(blocks.shape[1], dtype=np.float32)


def optimal_ternary_scale(blocks):
    # For a fixed nonzero count, choose the largest magnitudes and their mean.
    magnitudes = np.sort(np.abs(blocks), axis=1)[:, ::-1]
    sums = np.cumsum(magnitudes, axis=1, dtype=np.float64)
    counts = np.arange(1, blocks.shape[1] + 1)
    best = np.argmax(sums * sums / counts, axis=1)
    return sums[np.arange(len(blocks)), best] / (best + 1)


def encode_blocks(values, width, mode, rotated=False):
    if values.shape[1] % width:
        raise ValueError(f"row width must be divisible by {width}")
    blocks = values.reshape(-1, width)
    if rotated:
        blocks = hadamard(blocks)
    amax = np.max(np.abs(blocks), axis=1)
    if mode == "q8":
        scale = amax / 127
    elif mode == "pq2":
        scale = amax
    else:
        scale = optimal_ternary_scale(blocks)
    safe_scale = np.where(scale > 0, scale, 1)
    codes = np.copysign(np.floor(np.abs(blocks / safe_scale[:, None]) + 0.5), blocks)
    fp16 = scale.astype(np.float16)
    if mode == "q8":
        payload = np.clip(codes, -127, 127).astype(np.int8)
    else:
        trits = np.clip(codes, -1, 1).astype(np.int8)
        if mode == "pq2":
            digits = (trits + 1).astype(np.uint8).reshape(len(trits), -1, 4)
            packed = np.sum(digits << np.array([0, 2, 4, 6], dtype=np.uint8), axis=-1).astype(np.uint8)
            payload = ((packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3)
            payload = payload.reshape(len(trits), width).astype(np.int8) - 1
        else:
            packed = pack_trits(trits)
            payload = unpack_trits(packed, width)
    decoded = payload * fp16.astype(np.float32)[:, None]
    if rotated:
        decoded = hadamard(decoded)
    return decoded.reshape(values.shape), (payload.nbytes if mode == "q8" else packed.nbytes) + fp16.nbytes


def turbo3_encoder(library):
    ggml = ctypes.CDLL(str(library.resolve()))
    ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    ggml.ggml_row_size.restype = ctypes.c_size_t
    ggml.quantize_turbo3_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    ggml.quantize_turbo3_0.restype = ctypes.c_size_t
    ggml.dequantize_row_turbo3_0.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ggml.dequantize_row_turbo3_0.restype = None
    ggml.turbo_cpu_fwht_inverse.argtypes = [ctypes.c_void_p, ctypes.c_int]
    ggml.turbo_cpu_fwht_inverse.restype = None

    def encode(values):
        rows, width = values.shape
        if width % 128:
            raise ValueError("Turbo3 comparison requires rows divisible by 128")
        size = rows * ggml.ggml_row_size(44, width)  # GGML_TYPE_TURBO3_0
        packed = np.empty(size, dtype=np.uint8)
        decoded = np.empty_like(values)
        if ggml.quantize_turbo3_0(values.ctypes.data, packed.ctypes.data, rows, width, None) != size:
            raise ValueError("Turbo3 encoded a different number of bytes")
        ggml.dequantize_row_turbo3_0(packed.ctypes.data, decoded.ctypes.data, values.size)
        for offset in range(0, values.nbytes, 128 * values.itemsize):
            ggml.turbo_cpu_fwht_inverse(decoded.ctypes.data + offset, 128)
        return decoded, size

    return encode


def summarize(path, layers, cell_ext_bytes, turbo3=None):
    configs = (
        ("q8-32", 32, "q8", False),
        ("pq2-128", 128, "pq2", False),
        ("trit-16", 16, "ternary", False),
        ("trit-32", 32, "ternary", False),
        ("trit-128", 128, "ternary", False),
        ("wht-trit-16", 16, "ternary", True),
        ("wht-trit-32", 32, "ternary", True),
        ("wht-trit-128", 128, "ternary", True),
    )
    stats = {}
    with path.open("rb") as file:
        for side, _, values in read_cache(file, layers, cell_ext_bytes):
            if not np.isfinite(values).all():
                raise ValueError("nonfinite activation")
            energy = float(np.sum(values * values, dtype=np.float64))
            candidates = ((name, encode_blocks(values, width, mode, rotated)) for name, width, mode, rotated in configs)
            if turbo3 is not None:
                candidates = chain(candidates, [("turbo3-ggml", turbo3(values))])
            for name, (decoded, size) in candidates:
                error = decoded - values
                err = float(np.sum(error * error, dtype=np.float64))
                count, total_size, total_error, total_energy, worst = stats.get((side, name), (0, 0, 0, 0, 0))
                stats[side, name] = (count + values.size, total_size + size, total_error + err,
                                     total_energy + energy, max(worst, err / energy if energy else 0))
    for (side, name), (count, size, error, energy, worst) in stats.items():
        yield dict(side=side, codec=name, values=count, packed_bytes=size, bits_per_value=8 * size / count,
                   normalized_mse=error / energy if energy else 0, worst_layer_mse=worst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=Path)
    parser.add_argument("--layers", type=int, required=True, help="number of layers with attention KV")
    parser.add_argument("--cell-ext-bytes", type=int, choices=[0, 12], default=0)
    parser.add_argument("--ggml-base", type=Path, help="libggml-base for the native CPU Turbo3 reference")
    args = parser.parse_args()
    if args.layers < 1:
        parser.error("--layers must be positive")
    turbo3 = turbo3_encoder(args.ggml_base) if args.ggml_base is not None else None
    for row in summarize(args.slot, args.layers, args.cell_ext_bytes, turbo3):
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
