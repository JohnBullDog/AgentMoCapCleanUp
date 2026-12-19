"""Clean an armature's action per bone, non-destructively. Shared by the add-on and the CLI.

The raw action is never written. Cleaning happens on a copy. A snapshot of the raw values
is taken first and compared afterwards, so 'raw unchanged' is measured, not assumed.
"""

import numpy as np

from . import actions as A
from ..core import analyze, cleanup
from ..core import params as P


def fps_of(scene):
    return scene.render.fps / scene.render.fps_base


def snapshot_action(act):
    """{(bone, kind, index): values} for every processed channel, copied."""
    snap = {}
    for bone, kinds in A.group_by_bone(A.fcurves_of(act)).items():
        for kind in ('rotation_quaternion', 'location'):
            for idx, fc in kinds.get(kind, {}).items():
                snap[(bone, kind, idx)] = A.read_values(fc)[1].copy()
    return snap


def unchanged(act, snap):
    now = snapshot_action(act)
    return all(np.array_equal(now[k], v) for k, v in snap.items() if k in now)


def prepare_clean(arm, table, fps, suffix='clean'):
    """Main thread: copy the active action and read every curve the cleanup needs.

    Touches bpy, so it must run on Blender's main thread. Returns a job for compute_clean.
    """
    raw = arm.animation_data.action
    snap = snapshot_action(raw)
    clean = raw.copy()
    clean.name = raw.name.split('|')[0] + '|' + suffix
    arm.animation_data.action = clean

    tasks, per_bone_params = [], {}
    for bone, kinds in A.group_by_bone(A.fcurves_of(clean)).items():
        rot = kinds.get('rotation_quaternion', {})
        loc = kinds.get('location', {})
        any_fc = rot.get(0) or loc.get(0)
        if any_fc is None:
            continue
        frames_of_bone, _ = A.read_values(any_fc)
        p = P.resolve_frames(bone, table, int(frames_of_bone[0]), len(frames_of_bone))
        per_bone_params[bone] = {k: (float(v[0]), float(v[-1])) for k, v in p.items()}
        if len(rot) == 4:
            Q = np.stack([A.read_values(rot[i])[1] for i in range(4)], axis=1)
            tasks.append({'bone': bone, 'kind': 'quat', 'fcs': [rot[i] for i in range(4)],
                          'raw': Q, 'p': p})
        if len(loc) == 3 and bone == 'Hips':
            L = np.stack([A.read_values(loc[i])[1] for i in range(3)], axis=1)
            tasks.append({'bone': bone, 'kind': 'loc', 'fcs': [loc[i] for i in range(3)],
                          'raw': L, 'p': p})
    return {'raw': raw, 'clean': clean, 'snap': snap, 'tasks': tasks, 'fps': fps,
            'per_bone_params': per_bone_params, 'table': table}


def compute_clean(job):
    """Pure numpy: no bpy, so it is safe to run in a background thread."""
    for t in job['tasks']:
        if t['kind'] == 'quat':
            t['clean'] = cleanup.clean_rotation(t['raw'], job['fps'], t['p'])
        else:
            t['clean'] = cleanup.clean_location(t['raw'], job['fps'], t['p'])
    return job


def finish_clean(job):
    """Main thread: write the cleaned curves and build the summary."""
    raw, clean, table, fps = job['raw'], job['clean'], job['table'], job['fps']
    raw_ch, clean_ch, pairs = {}, {}, []
    for t in job['tasks']:
        key = f"{t['bone']}.{'quat' if t['kind'] == 'quat' else 'loc'}"
        for i, fc in enumerate(t['fcs']):
            A.write_values(fc, t['clean'][:, i])
        raw_ch[key], clean_ch[key] = t['raw'], t['clean']
        pairs.append({'fcs': t['fcs'], 'raw': t['raw'], 'clean': t['clean'],
                      'quat': t['kind'] == 'quat'})

    lags = {k: analyze.best_lag(raw_ch[k], clean_ch[k]) for k in raw_ch}
    report_raw = analyze.build_report(raw_ch, fps, cleaned=clean_ch)
    report_clean = analyze.build_report(clean_ch, fps)
    diffs = np.concatenate([np.abs(clean_ch[k] - raw_ch[k]).ravel() for k in raw_ch])
    per_bone_params = job['per_bone_params']
    summary = {
        'raw_action': raw.name,
        'clean_action': clean.name,
        'raw_unchanged': unchanged(raw, job['snap']),
        'channels': len(raw_ch),
        'lag_max_frames': max(lags.values()) if lags else 0,
        'deviation': {'mean': round(float(diffs.mean()), 6),
                      'p95': round(float(np.percentile(diffs, 95)), 6),
                      'max': round(float(diffs.max()), 6)},
        'report_before': report_raw,
        'report_after': report_clean,
        'bones_with_overrides': sorted(b for b in per_bone_params
                                       if b in table.get('bones', {})),
        'segments': len(table.get('segments', [])),
    }
    return clean, summary, pairs


def clean_action(arm, table, fps, suffix='clean'):
    """Synchronous wrapper for the CLI and tests. The add-on uses the three steps above."""
    job = prepare_clean(arm, table, fps, suffix)
    return finish_clean(compute_clean(job))


def apply_mix(pairs, mix):
    """Blend every processed channel between the original (mix 0) and corrected (mix 1).

    Quaternions are blended per component and renormalized (nlerp). Writes into the
    clean action's curves; the raw action is never touched.
    """
    mix = float(min(1.0, max(0.0, mix)))
    for pr in pairs:
        blended = pr['raw'] * (1.0 - mix) + pr['clean'] * mix
        if pr['quat']:
            norm = np.linalg.norm(blended, axis=1, keepdims=True)
            blended = blended / np.where(norm > 1e-9, norm, 1.0)
        for i, fc in enumerate(pr['fcs']):
            A.write_values(fc, blended[:, i])
