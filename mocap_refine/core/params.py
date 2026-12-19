"""Per-bone cleanup parameters: group defaults, per-bone overrides, validation.

Resolution order for one bone: explicit bone entry > its group > global defaults.
The agent and the GUI both write this same table; it is validated before use.
"""

import copy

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

# Bone-name rules. First match wins. Names follow the GEM-X / SOMA Native77 export;
# unknown names fall into 'other' and use the global defaults.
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


def validate_table(table):
    """table = {'defaults': {...}, 'groups': {group: {...}}, 'bones': {bone: {...}}}"""
    checked = {'defaults': {}, 'groups': {}, 'bones': {}}
    checked['defaults'] = clamp_params({**DEFAULTS, **table.get('defaults', {})})
    for g, p in table.get('groups', {}).items():
        checked['groups'][g] = clamp_params(p)
    for b, p in table.get('bones', {}).items():
        checked['bones'][b] = clamp_params(p)
    unknown = set(table) - {'defaults', 'groups', 'bones'}
    if unknown:
        raise ValueError(f'unknown table sections: {sorted(unknown)}')
    return checked


def resolve(bone, table):
    """Effective parameters for one bone."""
    params = copy.deepcopy(table.get('defaults', DEFAULTS))
    params.update(table.get('groups', {}).get(group_of(bone), {}))
    params.update(table.get('bones', {}).get(bone, {}))
    return params
