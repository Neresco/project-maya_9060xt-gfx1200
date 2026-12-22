"""Checks for tools/hy4/requant_bf16_matrices.py's Q8_0 conversion."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("requant", ROOT / "tools/hy4/requant_bf16_matrices.py")
requant = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(requant)


class RequantTests(unittest.TestCase):
    def test_q8_0_values_round_trip(self):
        x = np.array([1, -2, 0.125, 3.5] + [0] * 28, dtype=np.float32)
        bf16 = (x.view(np.uint32) >> 16).astype("<u2").tobytes()
        q8 = requant.bf16_to_q8(bf16)
        self.assertEqual(len(q8), 34)
        scale = float(np.frombuffer(q8[:2], dtype="<f2")[0])
        got = np.frombuffer(q8[2:], dtype=np.int8).astype(np.float32) * scale
        self.assertLess(float(np.max(np.abs(got - x))), 0.02)

    def test_q8_0_zero_block_has_zero_scale_and_bytes(self):
        q8 = requant.bf16_to_q8(b"\0" * 64)
        self.assertEqual(q8, b"\0" * 34)

    def test_tensor_bytes_match_ggml_blocks(self):
        self.assertEqual(requant.tensor_bytes(30, [64, 3]), 384)
        self.assertEqual(requant.tensor_bytes(8, [64, 3]), 204)
        self.assertEqual(requant.tensor_bytes(0, [10, 2]), 80)


if __name__ == "__main__":
    unittest.main()
