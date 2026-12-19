"""Headless check of the Blender add-on: register, clean, export, reimport, unregister.

Run: blender -b --factory-startup -P tools/test_addon.py -- <in.fbx> <out_dir>
Writes only into out_dir. The source FBX is only read.
"""

import json
import os
import sys

import bpy

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

import mocap_refine  # noqa: E402

src, out_dir = sys.argv[sys.argv.index('--') + 1:][:2]
os.makedirs(out_dir, exist_ok=True)
results = {}

bpy.ops.wm.read_factory_settings(use_empty=True)
mocap_refine.register()
results['registered'] = hasattr(bpy.ops.mocap_refine, 'clean')

bpy.ops.import_scene.fbx(filepath=src)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
bpy.context.view_layer.objects.active = arm
# Settings are set through the same controls a user sees, not through JSON.
scn = bpy.context.scene
scn.mocap_groups.fingers.enabled = True
scn.mocap_groups.fingers.min_cutoff = 0.3
ov = scn.mocap_overrides.add()
ov.bone = 'LeftHand'
ov.weight = 0.5
from mocap_refine.blender import addon as UI  # noqa: E402
built = UI.table_from_ui(scn)
results['table_groups'] = sorted(built['groups'])
results['table_bones'] = sorted(built['bones'])
results['override_weight'] = built['bones']['LeftHand']['weight']

r = bpy.ops.mocap_refine.clean()
# Clean runs in a background thread; wait for it and run the main-thread finish step,
# which is what Blender's timer does in the running app.
import time as _t
while UI._busy():
    _t.sleep(0.05)
UI._poll_bg()
results['clean_result'] = sorted(r)
results['actions_after_clean'] = [a.name for a in bpy.data.actions]
results['active_action'] = arm.animation_data.action.name

# Slider check: at 0 the active clip must equal the original; at 1 it must equal the corrected.
from mocap_refine.blender import actions as A  # noqa: E402
import numpy as np  # noqa: E402

raw_act = next(a for a in bpy.data.actions if a.name.endswith('BaseLayer'))
clean_act = arm.animation_data.action
rot_raw = A.group_by_bone(A.fcurves_of(raw_act))['Hips']['rotation_quaternion']
rot_clean = A.group_by_bone(A.fcurves_of(clean_act))['Hips']['rotation_quaternion']
raw_q = np.stack([A.read_values(rot_raw[i])[1] for i in range(4)], axis=1)
clean_q = np.stack([A.read_values(rot_clean[i])[1] for i in range(4)], axis=1)
bpy.context.scene.mocap_refine_mix = 0.0
at0 = np.stack([A.read_values(rot_clean[i])[1] for i in range(4)], axis=1)
bpy.context.scene.mocap_refine_mix = 0.5
at_half = np.stack([A.read_values(rot_clean[i])[1] for i in range(4)], axis=1)
bpy.context.scene.mocap_refine_mix = 1.0
at1 = np.stack([A.read_values(rot_clean[i])[1] for i in range(4)], axis=1)
results['mix_at_0_matches_original'] = bool(np.allclose(at0, raw_q, atol=1e-5))
results['mix_at_1_matches_corrected'] = bool(np.allclose(at1, clean_q, atol=1e-5))
results['mix_half_is_between'] = bool(np.all(np.abs(at_half - (raw_q + clean_q) / 2) < 0.05))
results['raw_action_still_original'] = bool(np.allclose(
    np.stack([A.read_values(rot_raw[i])[1] for i in range(4)], axis=1), raw_q))

# Loop finder: sets the scene range to a loop inside the corrected clip (before export).
bpy.context.scene.mocap_refine_mix = 1.0
r = bpy.ops.mocap_refine.find_loop()
sc = bpy.context.scene
results['find_loop_result'] = sorted(r)
results['loop_range'] = [sc.frame_start, sc.frame_end]
results['loop_inside_clip'] = bool(1 <= sc.frame_start and sc.frame_end <= 319
                                   and sc.frame_end - sc.frame_start >= 29)
# Export uses the full clip, so put the scene range back to the whole action first.
sc.frame_start, sc.frame_end = 1, 319

out_fbx = os.path.join(out_dir, 'clip_clean.fbx')
r = bpy.ops.mocap_refine.export_fbx(filepath=out_fbx)
results['export_result'] = sorted(r)
results['export_exists'] = os.path.exists(out_fbx)

# Reimport into an empty scene and check the exported clip is usable.
bpy.ops.wm.read_factory_settings(use_empty=True)
if os.path.exists(out_fbx):
    bpy.ops.import_scene.fbx(filepath=out_fbx)
    arm2 = next((o for o in bpy.context.scene.objects if o.type == 'ARMATURE'), None)
    results['reimport_bones'] = len(arm2.data.bones) if arm2 else 0
    act = arm2.animation_data.action if arm2 and arm2.animation_data else None
    results['reimport_action_range'] = list(act.frame_range) if act else None

# Agent proposal round-trip: a proposal written into the controls reads back identically.
proposal = {'defaults': {}, 'groups': {'legs': {'min_cutoff': 0.5, 'beta': 3.0}},
            'bones': {'Hips': {'weight': 0.25}},
            'membership': {'Spine1': 'legs'},
            'segments': [{'target': 'group:legs', 'start': 10, 'end': 40,
                          'params': {'min_cutoff': 4.0}}]}
from mocap_refine.core import params as P  # noqa: E402
scn = bpy.context.scene  # the export round-trip replaced the scene, so take the current one
UI.apply_table_to_ui(scn, P.validate_table(proposal))
back = UI.table_from_ui(scn)
results['proposal_roundtrip'] = bool(back['groups'].get('legs', {}).get('beta') == 3.0
                                     and back['bones'].get('Hips', {}).get('weight') == 0.25
                                     and 'fingers' not in back['groups']
                                     and back['membership'] == {'Spine1': 'legs'}
                                     and back['segments'][0]['start'] == 10
                                     and back['segments'][0]['params']['min_cutoff'] == 4.0)

mocap_refine.unregister()
results['unregistered'] = not hasattr(bpy.types.Scene, 'mocap_refine_table')

with open(os.path.join(out_dir, 'addon_test.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2)
print('ADDON', json.dumps(results))
