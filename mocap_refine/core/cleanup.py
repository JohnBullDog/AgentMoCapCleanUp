"""Clean-up for one bone, driven by that bone's per-frame parameters. No bpy here.

p maps each parameter to a scalar or a per-frame array (see params.resolve_frames).
Order for rotations: sign continuity -> spike removal -> zero-phase One Euro ->
renormalize -> optional exaggeration -> blend with raw by weight.
Scale channels are not processed (probing showed they are constant).
"""

import numpy as np

from . import filters


def _frames(v, n):
    """Per-frame column vector (n, 1) from a scalar or per-frame array."""
    return np.broadcast_to(np.asarray(v, dtype=float), (n,)).reshape(n, 1)


def _unit(q):
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    return q / np.where(norm > 1e-9, norm, 1.0)


def clean_rotation(Q, fps, p):
    """Q: (frames, 4) quaternion components of one bone. p: per-frame params."""
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    q = filters.quat_continuity(Q)
    q = np.stack([filters.despike(q[:, i], threshold=p['despike']) for i in range(4)], axis=1)
    q = filters.one_euro_zero_phase(q, fps, min_cutoff=p['min_cutoff'], beta=p['beta'])
    q = _unit(q)
    q = filters.quat_continuity(q)
    ex = _frames(p['exaggerate'], n)
    if np.any(ex != 1.0):
        base = filters.one_euro_zero_phase(q, fps, min_cutoff=0.5, beta=0.0)
        q = _unit(base + (q - base) * ex)
    w = _frames(p['weight'], n)
    return Q * (1.0 - w) + q * w


def clean_location(L, fps, p):
    """L: (frames, 3) translation of one bone (used for the root)."""
    L = np.asarray(L, dtype=float)
    n = len(L)
    l = filters.one_euro_zero_phase(L, fps, min_cutoff=p['min_cutoff'], beta=p['beta'])
    ex = _frames(p['exaggerate'], n)
    if np.any(ex != 1.0):
        base = filters.one_euro_zero_phase(l, fps, min_cutoff=0.5, beta=0.0)
        l = base + (l - base) * ex
    w = _frames(p['weight'], n)
    return L * (1.0 - w) + l * w
