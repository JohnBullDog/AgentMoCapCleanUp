"""Headless clean-up run (Blender 5.3). Uses the same pipeline as the add-on.

Run:
  blender -b --factory-startup -P tools/run_cleanup.py -- <in.fbx> <out.blend> <report.json> [table.json]

The source FBX is only read. table.json is optional per-bone settings
(see mocap_refine/core/params.py for keys and ranges).
"""

import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

from mocap_refine.blender import pipeline  # noqa: E402
from mocap_refine.core import params as P  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:]
src, out_blend, out_report = argv[0], argv[1], argv[2]
table = {}
if len(argv) > 3:
    with open(argv[3], encoding='utf-8') as f:
        table = P.validate_table(json.load(f))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)

arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
fps = pipeline.fps_of(bpy.context.scene)
_, summary, _ = pipeline.clean_action(arm, table, fps)
summary['source'] = os.path.basename(src)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
with open(out_report, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print('SUMMARY', json.dumps({k: summary[k] for k in
                             ('raw_unchanged', 'lag_max_frames', 'deviation')}))
