#!/usr/bin/env python3

import io
import itertools
import runpy
import struct
import unittest
from pathlib import Path

import numpy as np

codec = runpy.run_path(str(Path(__file__).with_name("quasar-bench-ternary-kv.py")))


class TernaryKV(unittest.TestCase):
    def test_all_base_three_codewords_round_trip(self):
        trits = np.array(list(itertools.product((-1, 0, 1), repeat=5)), dtype=np.int8)
        packed = codec["pack_trits"](trits)
        self.assertEqual(set(packed[:, 0]), set(range(243)))
        np.testing.assert_array_equal(codec["unpack_trits"](packed, 5), trits)
        tail = trits[:, :3]
        np.testing.assert_array_equal(codec["unpack_trits"](codec["pack_trits"](tail), 3), tail)

    def test_exact_ternary_blocks_and_encoded_bytes(self):
        values = np.array([[-2, 0, 2, 0] * 32, [0] * 128], dtype=np.float32)
        for mode, size in (("pq2", 68), ("ternary", 56)):
            with self.subTest(mode=mode):
                decoded, bytes_used = codec["encode_blocks"](values, 128, mode)
                np.testing.assert_array_equal(decoded, values)
                self.assertEqual(bytes_used, size)

    def test_fitting_is_better_than_absmax_on_outliers(self):
        values = np.array([[4] + [1, -1] * 63 + [1]], dtype=np.float32)
        pq2, _ = codec["encode_blocks"](values, 128, "pq2")
        ternary, _ = codec["encode_blocks"](values, 128, "ternary")
        self.assertLess(np.square(ternary - values).sum(), np.square(pq2 - values).sum())
        rotated = codec["hadamard"](values)
        np.testing.assert_allclose(codec["hadamard"](rotated), values, atol=1e-6)

    def test_validates_file_layout_and_reads_exact_f16_cache_rows(self):
        k = np.array([[1, 2], [3, 4]], dtype="<f2")
        v = k / 2
        payload = struct.pack("<III", 0x67677371, 4, 2)
        payload += struct.pack("<II", 11, 12) + struct.pack("<II", 1, 2)
        for pos in range(2):
            payload += struct.pack("<iI", pos, 1) + bytes(12) + struct.pack("<i", 0)
        payload += struct.pack("<IIII", 0, 1, 0, 0)
        for values in (k, v):
            payload += struct.pack("<IQ", 1, 4) + values.tobytes()
        rows = list(codec["read_cache"](io.BytesIO(payload), 1, 12))
        self.assertEqual([(side, layer) for side, layer, _ in rows], [("K", 0), ("V", 0)])
        np.testing.assert_array_equal(rows[0][2], k)
        np.testing.assert_array_equal(rows[1][2], v)
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(codec["read_cache"](io.BytesIO(payload[:-1]), 1, 12))


if __name__ == "__main__":
    unittest.main()
