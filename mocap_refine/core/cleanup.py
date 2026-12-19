"""Clean-up for one bone, driven by that bone's resolved parameters. No bpy here.

Order for rotations: sign continuity -> spike removal -> zero-phase One Euro ->
renormalize -> optional exaggeration -> blend with raw by weight.
Scale channels are not processed (probing showed they are constant).
"""

import numpy as np

from . import filters


def _blend(raw, cleaned, weight):
    return raw * (1.0 - weight) + cleaned * weight


def clean_rotation(Q, fps, p):
    """Q: (frames, 4) quaternion components of one bone. p: resolved params."""
    Q = np.asarray(Q, dtype=float)
    q = filters.quat_continuity(Q)
    q = np.stack([filters.despike(q[:, i], threshold=p['despike']) for i in range(4)], axis=1)
    q = filters.one_euro_zero_phase(q, fps, min_cutoff=p['min_cutoff'], beta=p['beta'])
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norm > 1e-9, norm, 1.0)
    q = filters.quat_continuity(q)
    if p['exaggerate'] != 1.0:
        base = filters.one_euro_zero_phase(q, fps, min_cutoff=0.5, beta=0.0)
        q = base + (q - base) * p['exaggerate']
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(norm > 1e-9, norm, 1.0)
    return _blend(Q, q, p['weight'])


def clean_location(L, fps, p):
    """L: (frames, 3) translation of one bone (used for the root)."""
    L = np.asarray(L, dtype=float)
    l = filters.one_euro_zero_phase(L, fps, min_cutoff=p['min_cutoff'], beta=p['beta'])
    if p['exaggerate'] != 1.0:
        base = filters.one_euro_zero_phase(l, fps, min_cutoff=0.5, beta=0.0)
        l = base + (l - base) * p['exaggerate']
    return _blend(L, l, p['weight'])
