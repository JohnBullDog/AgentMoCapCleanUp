"""Trim and loop helpers on (frames, channels) arrays. No bpy here."""

import numpy as np


def trim(values, start, end):
    """Inclusive frame range [start, end], zero-based."""
    x = np.asarray(values, dtype=float)
    if not (0 <= start <= end < len(x)):
        raise ValueError(f'range {start}..{end} outside 0..{len(x) - 1}')
    return x[start:end + 1]


def best_loop(values, min_len=30, window=5, max_candidates=None):
    """Find (start, end) so that the frames at `end` continue into `start`.

    For a candidate period L, the window of frames at `start` is compared with the
    window L frames later, on both position and velocity. A cycle with period P is
    therefore found at L = P. Playing start..end and wrapping back to start gives a
    seamless loop. Returns (start, end, cost); end is the frame that matches start.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if n < min_len + window:
        raise ValueError('clip too short for a loop')
    vel = np.gradient(x, axis=0)
    best = (0, n - 1, float('inf'))
    starts = range(0, n - min_len - window + 1)
    if max_candidates:
        starts = list(starts)[:max_candidates]
    for s in starts:
        head = slice(s, s + window)
        for L in range(min_len, n - s - window + 1):
            tail = slice(s + L, s + L + window)
            cost = (np.mean((x[head] - x[tail]) ** 2)
                    + np.mean((vel[head] - vel[tail]) ** 2))
            if cost < best[2]:
                best = (s, s + L, float(cost))
    return best


def crossfade_loop(values, start, end, blend=5):
    """Make the loop seam continuous by blending the last `blend` frames toward the first."""
    x = trim(values, start, end).copy()
    if x.ndim == 1:
        x = x[:, None]
    blend = min(blend, len(x) // 2)
    for i in range(blend):
        w = (i + 1) / (blend + 1)
        x[len(x) - blend + i] = (1 - w) * x[len(x) - blend + i] + w * x[i]
    return x
