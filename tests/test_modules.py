"""Tests for per-bone params, cleanup, loop/trim and the agent bridge. No Blender needed."""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mocap_refine import agent  # noqa: E402
from mocap_refine.core import analyze, cleanup, looptrim  # noqa: E402
from mocap_refine.core import params as P  # noqa: E402

FPS = 30.0


class ParamTests(unittest.TestCase):
    def test_groups_by_bone_name(self):
        self.assertEqual(P.group_of('LeftHandIndex2'), 'fingers')
        self.assertEqual(P.group_of('LeftForeArm'), 'arms')
        self.assertEqual(P.group_of('Hips'), 'root')
        self.assertEqual(P.group_of('Jaw'), 'other')

    def test_precedence_bone_over_group_over_defaults(self):
        table = P.validate_table({'groups': {'fingers': {'min_cutoff': 0.3}},
                                  'bones': {'LeftHandIndex2': {'min_cutoff': 0.1}}})
        self.assertEqual(P.resolve('LeftHandIndex2', table)['min_cutoff'], 0.1)
        self.assertEqual(P.resolve('LeftHandIndex3', table)['min_cutoff'], 0.3)
        self.assertEqual(P.resolve('Hips', table)['min_cutoff'], P.DEFAULTS['min_cutoff'])

    def test_rejects_unknown_key_and_out_of_range_values(self):
        with self.assertRaises(ValueError):
            P.validate_table({'bones': {'Hips': {'lol': 1}}})
        with self.assertRaises(ValueError):
            P.validate_table({'bones': {'Hips': {'weight': 3}}})
        with self.assertRaises(ValueError):
            P.validate_table({'extra': {}})


class CleanupTests(unittest.TestCase):
    def _quat_path(self, n=200):
        t = np.linspace(0, 1, n)
        q = np.stack([np.cos(t), np.sin(t), 0 * t, 0 * t], axis=1)
        q[::17] += np.array([0.3, 0, 0, 0])  # sparse spikes
        return q / np.linalg.norm(q, axis=1, keepdims=True)

    def test_weight_zero_leaves_raw_untouched(self):
        Q = self._quat_path()
        out = cleanup.clean_rotation(Q, FPS, dict(P.DEFAULTS, weight=0.0))
        np.testing.assert_allclose(out, Q)

    def test_stronger_smoothing_reduces_jitter(self):
        rng = np.random.default_rng(3)
        Q = self._quat_path()
        Q = Q + rng.normal(0, 0.01, Q.shape)
        soft = cleanup.clean_rotation(Q, FPS, dict(P.DEFAULTS, min_cutoff=0.3))
        hard = cleanup.clean_rotation(Q, FPS, dict(P.DEFAULTS, min_cutoff=3.0))
        j_soft = np.mean([analyze.jitter_rms(soft[:, i]) for i in range(4)])
        j_hard = np.mean([analyze.jitter_rms(hard[:, i]) for i in range(4)])
        self.assertLess(j_soft, j_hard)

    def test_output_stays_unit_length(self):
        Q = self._quat_path()
        out = cleanup.clean_rotation(Q, FPS, P.DEFAULTS)
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


class LoopTrimTests(unittest.TestCase):
    def test_trim_is_inclusive_and_validated(self):
        x = np.arange(10.0)
        np.testing.assert_array_equal(looptrim.trim(x, 2, 4), [2, 3, 4])
        with self.assertRaises(ValueError):
            looptrim.trim(x, 5, 20)

    def test_best_loop_finds_the_period_of_a_cycle(self):
        t = np.arange(120)
        cyc = np.sin(2 * np.pi * t / 40.0)  # period 40 frames
        s, e, cost = looptrim.best_loop(cyc, min_len=30, window=3)
        self.assertLess(cost, 1e-3)
        self.assertEqual((e - s) % 40, 0)


class AgentTests(unittest.TestCase):
    def test_request_is_smaller_on_save_than_best(self):
        report = {'groups': {'fingers': {'n': 48}}, 'worst': [{'ch': f'c{i}', 'jitter': 0.1, 'pops': i}
                                                              for i in range(30)]}
        save = agent.build_request(report, {}, 'x', quality='save')
        best = agent.build_request(report, {}, 'x', quality='best')
        self.assertLess(len(save), len(best))
        self.assertNotIn('groups', json.loads(save)['report'])

    def test_accepts_only_a_valid_proposal(self):
        good = json.dumps({'table': {'groups': {'fingers': {'min_cutoff': 0.4}}}})
        table = agent.parse_reply('Here you go: ' + good)
        self.assertEqual(table['groups']['fingers']['min_cutoff'], 0.4)

    def test_rejects_invalid_proposal(self):
        bad = json.dumps({'table': {'bones': {'Hips': {'weight': 9}}}})
        with self.assertRaises(ValueError):
            agent.parse_reply(bad)

    def test_ask_round_trip_with_fake_runner_and_session_file(self):
        with tempfile.TemporaryDirectory() as d:
            calls = {}

            def fake(args, stdin_text):
                calls['args'] = args
                calls['stdin'] = stdin_text
                return json.dumps({'result': json.dumps({'table': {'bones': {'Hips': {'beta': 4.0}}}})})

            table = agent.ask(d, {'groups': {}, 'worst': []}, {}, 'steady the hips', runner=fake)
            self.assertEqual(table['bones']['Hips']['beta'], 4.0)
            session = agent.load_session(d)
            # first call creates the session with --session-id, never --resume
            self.assertIn('--session-id', calls['args'])
            self.assertNotIn('--resume', calls['args'])
            self.assertIn(session['session_id'], calls['args'])
            # later calls resume the same session
            agent.ask(d, {'groups': {}, 'worst': []}, {}, 'again', runner=fake)
            self.assertIn('--resume', calls['args'])
            self.assertIn(session['session_id'], calls['args'])
            self.assertEqual(agent.load_session(d)['session_id'], session['session_id'])


if __name__ == '__main__':
    unittest.main()
