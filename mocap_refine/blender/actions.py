"""Read and write F-curve values in Blender actions (Blender 5.x API).

Blender 5 stores curves per slot inside layers/strips. Older builds expose
act.fcurves directly. Both paths are handled here so the rest of the add-on
never sees the difference.

Writes go to a *copy* of the action, so the raw capture is never overwritten.
"""

import numpy as np


def fcurves_of(act):
    if hasattr(act, 'fcurves'):
        return list(act.fcurves)
    found = []
    for layer in act.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                found.extend(bag.fcurves)
    return found


def key_range(fc):
    frames = [kp.co[0] for kp in fc.keyframe_points]
    return (min(frames), max(frames)) if frames else (None, None)


def read_values(fc):
    """Returns (frames, values) as numpy arrays, sorted by frame."""
    pts = sorted(fc.keyframe_points, key=lambda kp: kp.co[0])
    frames = np.array([kp.co[0] for kp in pts], dtype=float)
    values = np.array([kp.co[1] for kp in pts], dtype=float)
    return frames, values


def write_values(fc, values):
    """Overwrite key values in order and let Blender recompute auto handles."""
    pts = sorted(fc.keyframe_points, key=lambda kp: kp.co[0])
    if len(pts) != len(values):
        raise ValueError(f'{fc.data_path}[{fc.array_index}]: {len(values)} values for {len(pts)} keys')
    for kp, v in zip(pts, values):
        kp.co[1] = float(v)
        kp.handle_left_type = 'AUTO_CLAMPED'
        kp.handle_right_type = 'AUTO_CLAMPED'
    fc.update()


def group_by_bone(fcurves):
    """{bone_name: {'rotation_quaternion': {index: fc}, 'location': {...}}} for pose bones."""
    groups = {}
    for fc in fcurves:
        path = fc.data_path
        if not path.startswith('pose.bones["'):
            continue
        bone = path.split('"')[1]
        kind = path.rsplit('.', 1)[-1]
        groups.setdefault(bone, {}).setdefault(kind, {})[fc.array_index] = fc
    return groups
