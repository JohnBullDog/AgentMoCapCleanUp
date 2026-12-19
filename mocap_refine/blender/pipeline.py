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


def clean_action(arm, table, fps, suffix='clean'):
    """Copy the armature's active action, clean each bone with its resolved parameters.

    table: validated table from params.validate_table (or {} for defaults).
    Returns (clean_action, summary dict).
    """
    raw = arm.animation_data.action
    snap = snapshot_action(raw)
    clean = raw.copy()
    clean.name = raw.name.split('|')[0] + '|' + suffix
    arm.animation_data.action = clean

    raw_ch, clean_ch = {}, {}
    per_bone_params = {}
    pairs = []  # kept so the original/corrected slider can blend without re-cleaning
    for bone, kinds in A.group_by_bone(A.fcurves_of(clean)).items():
        p = P.resolve(bone, table)
        per_bone_params[bone] = p
        rot = kinds.get('rotation_quaternion', {})
        if len(rot) == 4:
            Q = np.stack([A.read_values(rot[i])[1] for i in range(4)], axis=1)
            Qc = cleanup.clean_rotation(Q, fps, p)
            for i in range(4):
                A.write_values(rot[i], Qc[:, i])
            raw_ch[f'{bone}.quat'], clean_ch[f'{bone}.quat'] = Q, Qc
            pairs.append({'fcs': [rot[i] for i in range(4)], 'raw': Q, 'clean': Qc, 'quat': True})
        loc = kinds.get('location', {})
        if len(loc) == 3 and bone == 'Hips':
            L = np.stack([A.read_values(loc[i])[1] for i in range(3)], axis=1)
            Lc = cleanup.clean_location(L, fps, p)
            for i in range(3):
                A.write_values(loc[i], Lc[:, i])
            raw_ch[f'{bone}.loc'], clean_ch[f'{bone}.loc'] = L, Lc
            pairs.append({'fcs': [loc[i] for i in range(3)], 'raw': L, 'clean': Lc, 'quat': False})

    lags = {k: analyze.best_lag(raw_ch[k], clean_ch[k]) for k in raw_ch}
    report_raw = analyze.build_report(raw_ch, fps, cleaned=clean_ch)
    report_clean = analyze.build_report(clean_ch, fps)
    diffs = np.concatenate([np.abs(clean_ch[k] - raw_ch[k]).ravel() for k in raw_ch])
    summary = {
        'raw_action': raw.name,
        'clean_action': clean.name,
        'raw_unchanged': unchanged(raw, snap),
        'channels': len(raw_ch),
        'lag_max_frames': max(lags.values()) if lags else 0,
        'deviation': {'mean': round(float(diffs.mean()), 6),
                      'p95': round(float(np.percentile(diffs, 95)), 6),
                      'max': round(float(diffs.max()), 6)},
        'report_before': report_raw,
        'report_after': report_clean,
        'bones_with_overrides': sorted(b for b in per_bone_params
                                       if b in table.get('bones', {})),
    }
    return clean, summary, pairs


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
