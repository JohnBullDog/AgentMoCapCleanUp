"""Tests for per-frame segments, group membership, and per-frame cleanup. No Blender."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mocap_refine.core import cleanup  # noqa: E402
from mocap_refine.core import params as P  # noqa: E402

FPS = 30.0


class SegmentTests(unittest.TestCase):
    def test_segment_changes_only_its_frames(self):
        t = P.validate_table({'segments': [{'target': 'Hips', 'start': 11, 'end': 20,
                                            'params': {'min_cutoff': 5.0}}]})
        arr = P.resolve_frames('Hips', t, first_frame=1, n_frames=30)['min_cutoff']
        self.assertTrue(np.all(arr[:10] == P.DEFAULTS['min_cutoff']))   # frames 1-10
        self.assertTrue(np.all(arr[10:20] == 5.0))                      # frames 11-20
        self.assertTrue(np.all(arr[20:] == P.DEFAULTS['min_cutoff']))   # frames 21-30

    def test_later_segment_wins_on_overlap(self):
        t = P.validate_table({'segments': [
            {'target': 'all', 'start': 1, 'end': 30, 'params': {'weight': 0.2}},
            {'target': 'Hips', 'start': 5, 'end': 5, 'params': {'weight': 0.9}}]})
        w = P.resolve_frames('Hips', t, 1, 30)['weight']
        self.assertEqual(w[4], 0.9)
        self.assertEqual(w[0], 0.2)

    def test_group_target_hits_only_that_group(self):
        t = P.validate_table({'segments': [{'target': 'group:fingers', 'start': 1, 'end': 10,
                                            'params': {'despike': 1.0}}]})
        f = P.resolve_frames('LeftHandIndex1', t, 1, 10)['despike']
        h = P.resolve_frames('Hips', t, 1, 10)['despike']
        self.assertTrue(np.all(f == 1.0))
        self.assertTrue(np.all(h == P.DEFAULTS['despike']))

    def test_membership_moves_bone_into_group(self):
        t = P.validate_table({'groups': {'legs': {'min_cutoff': 2.0}},
                              'membership': {'Spine1': 'legs'}})
        self.assertEqual(P.resolve_frames('Spine1', t, 1, 5)['min_cutoff'][0], 2.0)
        self.assertEqual(P.resolve_frames('Spine2', t, 1, 5)['min_cutoff'][0],
                         P.DEFAULTS['min_cutoff'])

    def test_bone_override_beats_group_and_segment_beats_bone(self):
        t = P.validate_table({'groups': {'arms': {'min_cutoff': 2.0}},
                              'bones': {'LeftHand': {'min_cutoff': 3.0}},
                              'segments': [{'target': 'LeftHand', 'start': 4, 'end': 4,
                                            'params': {'min_cutoff': 9.0}}]})
        m = P.resolve_frames('LeftHand', t, 1, 5)['min_cutoff']
        self.assertEqual(m[0], 3.0)
        self.assertEqual(m[3], 9.0)

    def test_rejects_bad_segments_and_unknown_names(self):
        bad = [
            {'segments': [{'target': 'Hips', 'start': 9, 'end': 2, 'params': {'weight': 0.5}}]},
            {'segments': [{'target': 'group:nope', 'start': 1, 'end': 2, 'params': {'weight': 0.5}}]},
            {'segments': [{'target': 'Hips', 'start': 1, 'end': 2, 'params': {'weight': 7}}]},
            {'segments': [{'target': 'Hips', 'start': 1, 'end': 2, 'params': {}}]},
            {'membership': {'Hips': 'torso'}},
            {'groups': {'torso': {'weight': 0.5}}},
        ]
        for table in bad:
            with self.subTest(table=table), self.assertRaises(ValueError):
                P.validate_table(table)


class PerFrameCleanupTests(unittest.TestCase):
    def _noisy_rotation(self, n=200):
        rng = np.random.default_rng(3)
        Q = np.tile([1.0, 0, 0, 0], (n, 1)) + rng.normal(0, 0.02, (n, 4))
        return Q / np.linalg.norm(Q, axis=1, keepdims=True)

    def test_zero_weight_on_some_frames_leaves_them_raw(self):
        Q = self._noisy_rotation()
        n = len(Q)
        p = dict(P.DEFAULTS)
        p = {k: np.full(n, v, dtype=float) for k, v in p.items()}
        p['weight'] = np.ones(n)
        p['weight'][:50] = 0.0  # frames 0-49 left raw
        out = cleanup.clean_rotation(Q, FPS, p)
        self.assertTrue(np.array_equal(out[:50], Q[:50]))
        self.assertFalse(np.array_equal(out[60:140], Q[60:140]))

    def test_scalar_params_still_work(self):
        Q = self._noisy_rotation()
        out = cleanup.clean_rotation(Q, FPS, dict(P.DEFAULTS))
        self.assertEqual(out.shape, Q.shape)


if __name__ == '__main__':
    unittest.main()
