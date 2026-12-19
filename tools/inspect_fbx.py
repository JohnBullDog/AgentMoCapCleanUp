"""Read-only inspection of an RGB MoCap FBX export (Blender 5.3, headless).

Run: blender -b --factory-startup -P tools/inspect_fbx.py -- <file.fbx> <out.json>
Imports into an empty scene; the source file is never written.
"""

import json
import sys

import bpy

argv = sys.argv[sys.argv.index('--') + 1:]
src, out_path = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src)

scene = bpy.context.scene
report = {
    'file': src,
    'fps': scene.render.fps / scene.render.fps_base,
    'frame_start': scene.frame_start,
    'frame_end': scene.frame_end,
    'objects': [],
    'actions': [],
}

for obj in scene.objects:
    entry = {'name': obj.name, 'type': obj.type,
             'scale': [round(v, 4) for v in obj.scale],
             'location': [round(v, 4) for v in obj.location]}
    if obj.type == 'ARMATURE':
        entry['bone_count'] = len(obj.data.bones)
        entry['bones'] = [b.name for b in obj.data.bones]
        entry['root_bones'] = [b.name for b in obj.data.bones if b.parent is None]
    report['objects'].append(entry)

def action_fcurves(act):
    """Blender 5.x stores curves per slot in layers/strips; older builds used act.fcurves."""
    if hasattr(act, 'fcurves'):
        return list(act.fcurves)
    found = []
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                found.extend(bag.fcurves)
    return found


for act in bpy.data.actions:
    curves = []
    for fc in action_fcurves(act):
        pts = fc.keyframe_points
        curves.append({'path': fc.data_path, 'index': fc.array_index,
                       'keys': len(pts),
                       'first_frame': pts[0].co[0] if len(pts) else None,
                       'last_frame': pts[-1].co[0] if len(pts) else None})
    report['actions'].append({'name': act.name, 'fcurves': len(action_fcurves(act)),
                              'curves_sample': curves[:12]})

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2)
print('WROTE', out_path)
