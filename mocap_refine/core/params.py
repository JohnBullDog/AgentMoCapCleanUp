"""Per-bone, per-frame cleanup parameters: groups, bone overrides, frame segments, validation.

Table sections (all optional):
  defaults   {param: value}                    applies to every bone
  groups     {group: {param: value}}           applies to bones in that group
  membership {bone: group}                     moves a bone into a group (overrides the name rule)
  bones      {bone: {param: value}}            applies to one bone, beats its group
  segments   [{target, start, end, params}]    per-frame control, applied in order (later wins)

target is a bone name, 'group:<name>', or 'all'. start/end are absolute animation frame
numbers, inclusive. Resolution order for one bone at one frame:
  defaults -> group -> bone -> segments (in list order).
"""

import numpy as np

DEFAULTS = {
    'min_cutoff': 0.8,      # One Euro: smoothing strength at slow speed (lower = smoother)
    'beta': 2.0,            # One Euro: how much fast motion is let through
    'despike': 3.0,         # outlier threshold in scale units (higher = fewer spikes removed)
    'weight': 1.0,          # blend: 0 = leave raw, 1 = full cleanup
    'exaggerate': 1.0,      # stylize: 1 = unchanged, >1 = push away from the smoothed baseline
}

RANGES = {
    'min_cutoff': (0.01, 20.0),
    'beta': (0.0, 50.0),
    'despike': (0.5, 20.0),
    'weight': (0.0, 1.0),
    'exaggerate': (0.0, 3.0),
}

GROUP_NAMES = ('root', 'spine', 'arms', 'fingers', 'legs', 'other')
SECTIONS = {'defaults', 'groups', 'bones', 'membership', 'segments'}

# Bone-name rules. First match wins. Names follow the GEM-X / SOMA Native77 export.
# The agent may override any bone's group through 'membership'.
GROUP_RULES = [
    ('root', ('Hips',)),
    ('fingers', ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')),
    ('arms', ('Shoulder', 'Arm', 'ForeArm', 'Hand')),
    ('legs', ('UpLeg', 'Leg', 'Foot', 'Toe')),
    ('spine', ('Spine', 'Chest', 'Neck', 'Head')),
]


def group_of(bone):
    for group, keys in GROUP_RULES:
        if any(k in bone for k in keys):
            return group
    return 'other'


def clamp_params(p):
    out = {}
    for k, v in p.items():
        if k not in RANGES:
            raise ValueError(f'unknown parameter: {k}')
        lo, hi = RANGES[k]
        v = float(v)
        if not (lo <= v <= hi):
            raise ValueError(f'{k}={v} outside {lo}..{hi}')
        out[k] = v
    return out


def _check_target(target):
    if not isinstance(target, str) or not target:
        raise ValueError('segment target must be a bone name, group:<name>, or all')
    if target == 'all':
        return
    if target.startswith('group:'):
        if target[len('group:'):] not in GROUP_NAMES:
            raise ValueError(f'unknown group in segment target: {target}')


def validate_table(table):
    """Return a checked copy. Raises ValueError on anything out of range or unknown."""
    unknown = set(table) - SECTIONS
    if unknown:
        raise ValueError(f'unknown table sections: {sorted(unknown)}')
    checked = {
        'defaults': clamp_params({**DEFAULTS, **table.get('defaults', {})}),
        'groups': {},
        'bones': {},
        'membership': {},
        'segments': [],
    }
    for g, p in table.get('groups', {}).items():
        if g not in GROUP_NAMES:
            raise ValueError(f'unknown group: {g}')
        checked['groups'][g] = clamp_params(p)
    for b, p in table.get('bones', {}).items():
        checked['bones'][b] = clamp_params(p)
    for b, g in table.get('membership', {}).items():
        if g not in GROUP_NAMES:
            raise ValueError(f'membership of {b}: unknown group {g}')
        checked['membership'][b] = g
    for seg in table.get('segments', []):
        _check_target(seg.get('target'))
        start, end = int(seg['start']), int(seg['end'])
        if end < start:
            raise ValueError(f'segment {seg.get("target")}: end {end} before start {start}')
        params = clamp_params(seg.get('params', {}))
        if not params:
            raise ValueError(f'segment {seg.get("target")} has no parameters')
        checked['segments'].append({'target': seg['target'], 'start': start, 'end': end,
                                    'params': params})
    return checked


def _group(bone, table):
    return table.get('membership', {}).get(bone, group_of(bone))


def _layers(bone, table):
    """Scalar layers for one bone: defaults, its group, then the bone itself."""
    params = dict(table.get('defaults', DEFAULTS))
    params.update(table.get('groups', {}).get(_group(bone, table), {}))
    params.update(table.get('bones', {}).get(bone, {}))
    return params


def resolve(bone, table):
    """Scalar parameters for one bone (no frame segments). Kept for simple callers."""
    return _layers(bone, table)


def _segment_matches(seg, bone, table):
    t = seg['target']
    if t == 'all':
        return True
    if t.startswith('group:'):
        return _group(bone, table) == t[len('group:'):]
    return t == bone


def resolve_frames(bone, table, first_frame, n_frames):
    """Per-frame parameter arrays for one bone.

    Returns {param: np.ndarray(n_frames)}. Frame index i is absolute frame first_frame + i.
    Segments apply in list order, so a later segment overrides an earlier one on overlap.
    """
    base = _layers(bone, table)
    out = {k: np.full(n_frames, float(v)) for k, v in base.items()}
    for k in RANGES:
        out.setdefault(k, np.full(n_frames, float(DEFAULTS[k])))
    frames = np.arange(first_frame, first_frame + n_frames)
    for seg in table.get('segments', []):
        if not _segment_matches(seg, bone, table):
            continue
        hit = (frames >= seg['start']) & (frames <= seg['end'])
        for k, v in seg['params'].items():
            out[k][hit] = v
    return out
