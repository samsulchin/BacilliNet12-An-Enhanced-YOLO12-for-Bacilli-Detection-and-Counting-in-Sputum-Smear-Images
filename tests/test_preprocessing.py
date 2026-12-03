"""
Unit tests for Section 3.3.3 CIELAB preprocessing reference implementation:
  1. Signed subtraction (a* < 128 must clamp to 0 without uint8 wrap-around).
  2. Empty-mask / zero-dynamic-range case (E(x, y) = 0, no enhancement applied).
  3. Signed addition/subtraction clipping to [0, 255] without overflow/underflow.
  4. Full 3-stage pipeline determinism and output shape/dtype preservation.
"""
import unittest
import numpy as np
from Preprocessing import preprocess_bacilli_image


class TestPreprocessing(unittest.TestCase):
    def test_signed_subtraction_no_wraparound(self):
        # Pure green/cyan background -> a* < 128 everywhere -> no red boost
        img = np.full((64, 64, 3), [180, 210, 40], dtype=np.uint8)  # BGR
        out = preprocess_bacilli_image(img, use_median=False, use_clahe=False, use_color_synthesis=True)
        np.testing.assert_array_equal(out, img)

    def test_empty_mask_zero_dynamic_range(self):
        # Uniform neutral gray image -> a* == 128 everywhere -> dynamic range == 0 -> E == 0
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        out = preprocess_bacilli_image(img, use_median=False, use_clahe=False, use_color_synthesis=True)
        np.testing.assert_array_equal(out, img)

    def test_clipping_high_red_and_low_green(self):
        # Background (neutral blue-gray) + bright red-magenta bacillus patch (high R, high B, low G)
        img = np.full((64, 64, 3), [160, 140, 110], dtype=np.uint8)  # BGR background
        img[24:40, 24:40] = [230, 20, 245]  # BGR bright magenta-red -> R+E > 255, G-50 < 0
        out = preprocess_bacilli_image(img, use_median=False, use_clahe=False, use_color_synthesis=True)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, img.shape)
        # Center of red patch must clip cleanly to 255 (R, B) and 0 (G), never wrap around
        center = out[32, 32]
        self.assertEqual(int(center[2]), 255)  # R clipped at 255
        self.assertEqual(int(center[0]), 255)  # B clipped at 255
        self.assertEqual(int(center[1]), 0)    # G clipped at 0 (20 - 50 -> 0)
        # Background pixel remains untouched
        np.testing.assert_array_equal(out[2, 2], img[2, 2])

    def test_full_pipeline_deterministic(self):
        rng = np.random.default_rng(0)
        img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
        out1 = preprocess_bacilli_image(img, use_median=True, use_clahe=True, use_color_synthesis=True)
        out2 = preprocess_bacilli_image(img, use_median=True, use_clahe=True, use_color_synthesis=True)
        np.testing.assert_array_equal(out1, out2)


if __name__ == "__main__":
    unittest.main()
