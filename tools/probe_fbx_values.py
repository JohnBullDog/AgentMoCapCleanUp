"""Read-only value probe for an FBX export (Blender 5.3, headless).

Reports, per channel type: how many curves, and the min/max of their values.
Also reports the action's real key range. Writes nothing to the source file.
Run: blender -b --factory-startup -P tools/probe_fbx_values.py -- <file.fbx> <out.json>
"""

import json
import sys

import bpy

argv = sys.argv[sys.argv.index('--') + 1:]
src, out_path = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)


def action_fcurves(act):
    if hasattr(act, 'fcurves'):
        return list(act.fcurves)
    found = []
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                found.extend(bag.fcurves)
    return found


result = {}
for act in bpy.data.actions:
    groups = {}
    first, last = None, None
    for fc in action_fcurves(act):
        kind = fc.data_path.rsplit('.', 1)[-1]
        vals = [kp.co[1] for kp in fc.keyframe_points]
        frames = [kp.co[0] for kp in fc.keyframe_points]
        if frames:
            first = min(frames) if first is None else min(first, min(frames))
            last = max(frames) if last is None else max(last, max(frames))
        if not vals:
            continue
        g = groups.setdefault(kind, {'curves': 0, 'min': float('inf'), 'max': float('-inf'),
                                     'varying_curves': 0})
        g['curves'] += 1
        g['min'] = min(g['min'], min(vals))
        g['max'] = max(g['max'], max(vals))
        if max(vals) - min(vals) > 1e-6:
            g['varying_curves'] += 1
    result[act.name] = {'key_range': [first, last], 'channels': groups}

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
print('WROTE', out_path)
