"""Core tests on synthetic motion with known ground truth. Runs without Blender."""

import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mocap_refine.core import analyze, filters  # noqa: E402

FPS = 30.0


class QuatTests(unittest.TestCase):
    def test_flipped_sign_is_made_continuous(self):
        q = np.array([[1, 0, 0, 0], [0.99, 0.1, 0, 0], [-0.98, -0.2, 0, 0]], dtype=float)
        out = filters.quat_continuity(q)
        self.assertTrue(np.all(np.sum(out[1:] * out[:-1], axis=1) >= 0))

    def test_flip_detector_finds_the_jump(self):
        q = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0]], dtype=float)
        self.assertEqual(analyze.quat_flip_frames(q), [2])


class DespikeTests(unittest.TestCase):
    def test_removes_single_outlier(self):
        x = np.zeros(21)
        x[10] = 5.0
        out = filters.despike(x)
        self.assertLess(abs(out[10]), 0.5)

    def test_keeps_sustained_fast_motion(self):
        x = np.concatenate([np.zeros(10), np.linspace(0, 10, 10), np.full(10, 10.0)])
        out = filters.despike(x)
        np.testing.assert_allclose(out[8:14], x[8:14], atol=1.0)


class OneEuroTests(unittest.TestCase):
    def _step_with_noise(self, seed=0):
        rng = np.random.default_rng(seed)
        truth = np.zeros(120)
        truth[60:] = 1.0  # a fast, intentional step
        noisy = truth + rng.normal(0, 0.02, truth.shape)
        return truth, noisy

    def test_reduces_noise_on_still_part(self):
        truth, noisy = self._step_with_noise()
        out = filters.one_euro(noisy, FPS)  # shipped defaults
        still_before = np.std(noisy[10:50])
        still_after = np.std(out[10:50])
        self.assertLess(still_after, still_before)

    def test_keeps_fast_step_better_than_moving_average(self):
        truth, noisy = self._step_with_noise()
        ae = filters.one_euro(noisy, FPS)  # shipped defaults
        ma = filters.uniform_moving_average(noisy, half_width=4)
        err_ae = np.mean(np.abs(ae[55:70] - truth[55:70]))
        err_ma = np.mean(np.abs(ma[55:70] - truth[55:70]))
        self.assertLess(err_ae, err_ma)

    def test_zero_phase_removes_the_lag_on_a_ramp(self):
        t = np.arange(200)
        ramp = 0.02 * t  # steady fast motion
        causal = filters.one_euro(ramp, FPS)
        zero = filters.one_euro_zero_phase(ramp, FPS)
        # mean error in the middle of the ramp, where the filter has settled
        err_causal = np.mean(np.abs(causal[50:150] - ramp[50:150]))
        err_zero = np.mean(np.abs(zero[50:150] - ramp[50:150]))
        self.assertLess(err_zero, err_causal)
        self.assertLess(err_zero, 0.2 * err_causal)

    def test_one_d_and_multi_channel_shapes(self):
        x = np.random.default_rng(1).normal(size=50)
        self.assertEqual(filters.one_euro(x, FPS).shape, (50,))
        self.assertEqual(filters.one_euro(np.stack([x, x], 1), FPS).shape, (50, 2))


class AnalyzeTests(unittest.TestCase):
    def test_pop_detection(self):
        x = np.linspace(0, 1, 60)
        x[30:] += 2.0  # a sudden jump
        self.assertIn(30, analyze.pop_frames(x))

    def test_still_foot_has_no_slide(self):
        xy = np.tile([0.0, 0.0], (60, 1))
        h = np.full(60, 0.01)
        self.assertEqual(analyze.foot_slide(xy, h, FPS), 0.0)

    def test_sliding_planted_foot_is_measured(self):
        xy = np.stack([np.linspace(0, 0.3, 60), np.zeros(60)], axis=1)  # 0.3 m in 2 s
        h = np.full(60, 0.01)
        slide = analyze.foot_slide(xy, h, FPS)
        self.assertAlmostEqual(slide, 0.15, delta=0.02)

    def test_ranges_merge_small_gaps(self):
        self.assertEqual(analyze.ranges([1, 2, 3, 10, 11, 40]), [[1, 3], [10, 11], [40, 40]])

    def test_report_is_compact_for_a_300_frame_clip(self):
        rng = np.random.default_rng(2)
        channels = {f'bone_{i:03d}': rng.normal(0, 0.01, 300) for i in range(100)}
        report = analyze.build_report(channels, FPS)
        size = len(json.dumps(report).encode('utf-8'))
        self.assertLess(size, 1500)  # plan target: about 1.5 KB regardless of channel count
        self.assertEqual(report['channels'], 100)


if __name__ == '__main__':
    unittest.main()
