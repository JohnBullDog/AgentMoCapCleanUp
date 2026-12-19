"""Tests for the goal pack (frame sampling, ffmpeg commands) and recipes. No Blender, no ffmpeg."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mocap_refine.core import goalpack as G  # noqa: E402
from mocap_refine.core import recipes as R  # noqa: E402


class GoalPackTests(unittest.TestCase):
    def test_frame_to_video_time_uses_trim_start(self):
        self.assertAlmostEqual(G.frame_to_video_time(1, 1, 30.0, 10.0), 10.0)
        self.assertAlmostEqual(G.frame_to_video_time(31, 1, 30.0, 10.0), 11.0)

    def test_samples_cover_segment_ends(self):
        picks = G.sample_frames([[10, 40]], first_frame=1, fps=30.0, start_seconds=0.0, per_segment=3)
        frames = [f for f, _ in picks]
        self.assertIn(10, frames)
        self.assertIn(40, frames)
        self.assertEqual(len(frames), 3)

    def test_ffmpeg_command_seeks_and_downscales(self):
        cmd = G.ffmpeg_command('clip.mp4', 12.5, 'out.jpg', width=320)
        self.assertIn('-ss', cmd)
        self.assertEqual(cmd[cmd.index('-ss') + 1], '12.500')
        self.assertIn('scale=320:-2', cmd)

    def test_extract_writes_one_command_per_sample(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            out = G.extract('clip.mp4', [(5, 1.0), (9, 2.0)], d, runner=lambda c: calls.append(c))
        self.assertEqual(len(calls), 2)
        self.assertEqual([f for f, _ in out], [5, 9])


class RecipeTests(unittest.TestCase):
    def test_round_trip(self):
        table = {'defaults': {}, 'groups': {'fingers': {'min_cutoff': 0.3}}, 'bones': {}}
        with tempfile.TemporaryDirectory() as d:
            path = R.save_recipe(d, 'walk cleanup', table, note='slow walk')
            loaded = R.load_recipe(path)
            self.assertEqual(loaded['note'], 'slow walk')
            self.assertEqual(loaded['table']['groups']['fingers']['min_cutoff'], 0.3)
            self.assertEqual(len(R.list_recipes(d)), 1)

    def test_name_cannot_escape_the_folder(self):
        with tempfile.TemporaryDirectory() as d:
            path = R.save_recipe(d, '../../evil name', {})
            self.assertEqual(os.path.dirname(path), R.recipes_dir(d))

    def test_rejects_out_of_range_saved_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = R.save_recipe(d, 'ok', {})
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            data['table'] = {'bones': {'Hips': {'weight': 9}}}
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f)
            with self.assertRaises(ValueError):
                R.load_recipe(path)


class AgentFrameTests(unittest.TestCase):
    def test_frames_are_listed_and_their_folder_is_granted_read(self):
        from mocap_refine import agent
        calls = {}

        def fake(args, stdin_text):
            calls['args'] = args
            calls['stdin'] = stdin_text
            return json.dumps({'result': json.dumps({'table': {}})})

        with tempfile.TemporaryDirectory() as d:
            frames = [os.path.join(d, 'frame_00001.jpg'), os.path.join(d, 'frame_00060.jpg')]
            agent.ask(d, {'worst': []}, {}, 'check the reach', runner=fake, frames=frames)
            self.assertIn('view_frames', json.loads(calls['stdin']))
            self.assertIn('--add-dir', calls['args'])
            self.assertEqual(calls['args'][calls['args'].index('--add-dir') + 1], d)

    def test_no_frames_means_no_extra_access(self):
        from mocap_refine import agent
        calls = {}

        def fake(args, stdin_text):
            calls['args'] = args
            return json.dumps({'result': json.dumps({'table': {}})})

        with tempfile.TemporaryDirectory() as d:
            agent.ask(d, {'worst': []}, {}, 'hello', runner=fake)
            self.assertNotIn('--add-dir', calls['args'])

    def test_save_quality_sends_no_frames_by_default(self):
        from mocap_refine import agent
        self.assertEqual(agent.FRAMES_BY_QUALITY['save'], 0)


if __name__ == '__main__':
    unittest.main()
