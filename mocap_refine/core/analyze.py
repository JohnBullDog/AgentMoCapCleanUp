"""Motion analysis. Algorithmic only: no inference, no Claude.

The report is deliberately small: per-group aggregates, plus the few worst channels
in full. It never holds raw keyframes.
"""

import numpy as np

from . import params as P


def jitter_rms(values):
    """RMS of the second difference: high-frequency noise per frame^2."""
    x = np.asarray(values, dtype=float)
    if len(x) < 3:
        return 0.0
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    return float(np.sqrt(np.mean(d2 ** 2)))


def pop_frames(values, factor=6.0):
    """Frames where a step is far larger than the typical step."""
    x = np.asarray(values, dtype=float)
    if len(x) < 3:
        return []
    step = np.abs(np.diff(x))
    typical = np.median(step) + 1e-9
    return [int(i + 1) for i in np.nonzero(step > factor * typical)[0]]


def quat_flip_frames(quats):
    """Frames where a quaternion jumps to the opposite sign."""
    q = np.asarray(quats, dtype=float)
    dots = np.sum(q[1:] * q[:-1], axis=1)
    return [int(i + 1) for i in np.nonzero(dots < 0.0)[0]]


def best_lag(raw, cleaned, max_lag=5):
    """Frame shift k (0..max_lag) that best aligns cleaned(t) with raw(t-k).

    A positive value means the cleaned motion trails the capture by k frames.
    Only meaningful for channels with real motion; flat channels return 0.
    """
    r = np.asarray(raw, dtype=float)
    c = np.asarray(cleaned, dtype=float)
    if r.ndim == 1:
        r, c = r[:, None], c[:, None]
    if np.var(r) < 1e-9:
        return 0
    best_k, best_err = 0, float('inf')
    for k in range(max_lag + 1):
        err = np.mean((c[k:] - r[:len(r) - k]) ** 2) if k else np.mean((c - r) ** 2)
        if err < best_err:
            best_k, best_err = k, err
    return best_k


def ranges(frame_list, gap=3):
    """Collapse frame indices into [start, end] runs, merging small gaps."""
    if not frame_list:
        return []
    out = [[frame_list[0], frame_list[0]]]
    for f in frame_list[1:]:
        if f - out[-1][1] <= gap:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def contact_mask(heights, speeds, height_thresh, speed_thresh):
    h = np.asarray(heights, dtype=float)
    s = np.asarray(speeds, dtype=float)
    return (h <= height_thresh) & (s <= speed_thresh)


def foot_slide(foot_xy, heights, fps, height_thresh=0.03, speed_thresh=0.25):
    """Mean horizontal drift (m/s) while the foot is low and slow. 0 if never planted.

    speed_thresh is the most a foot may move and still count as planted. Normal
    stride swing is well above it. This is a judgment call; experiments should check it.
    """
    xy = np.asarray(foot_xy, dtype=float)
    vel = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
    speeds = np.concatenate([[0.0], vel])
    mask = contact_mask(heights, speeds, height_thresh, speed_thresh)
    slide = speeds[mask]
    return float(slide.mean()) if slide.size else 0.0


def group_summary(per_channel):
    """per_channel: {channel_name: {'group': g, 'jitter': j, 'lag': k, 'pops': n}}.

    Returns one short line per group: channel count, mean jitter, max lag, pop count.
    """
    groups = {}
    for ch in per_channel.values():
        g = groups.setdefault(ch['group'], {'n': 0, 'jit': [], 'lag': [], 'pops': 0})
        g['n'] += 1
        g['jit'].append(ch['jitter'])
        g['lag'].append(ch['lag'])
        g['pops'] += ch['pops']
    out = {}
    for name, g in sorted(groups.items()):
        out[name] = {
            'n': g['n'],
            'jitter_mean': round(float(np.mean(g['jit'])), 5),
            'lag_max': int(max(g['lag'])),
            'pops': g['pops'],
        }
    return out


def build_report(channels, fps, cleaned=None, worst=8, quats=None, foot=None):
    """Compact report.

    channels: {name: (frames,) or (frames, k) array}, one entry per channel.
    cleaned: optional {name: same shape} to measure lag of the cleaned motion.
    Channels are grouped by bone, so the summary stays short whatever the bone count.
    """
    per = {}
    for name, arr in channels.items():
        a = np.asarray(arr, dtype=float)
        col = a if a.ndim == 1 else a[:, 0]
        lag = 0
        if cleaned is not None and name in cleaned:
            c = np.asarray(cleaned[name], dtype=float)
            c = c if c.ndim == 1 else c[:, 0]
            lag = best_lag(col, c)
        bone = name.split('.')[0]
        per[name] = {
            'group': P.group_of(bone),
            'jitter': round(jitter_rms(col), 5),
            'lag': lag,
            'pops': len(pop_frames(col)),
        }
    summary = group_summary(per)
    worst_list = sorted(per.items(), key=lambda kv: (-kv[1]['pops'], -kv[1]['jitter']))[:worst]
    report = {
        'fps': fps,
        'frames': int(len(next(iter(channels.values())))) if channels else 0,
        'channels': len(channels),
        'groups': summary,
        'worst': [{'ch': k, 'jitter': v['jitter'], 'pops': v['pops']} for k, v in worst_list],
    }
    if quats is not None:
        report['quat_flips'] = len(quat_flip_frames(quats))
    if foot is not None:
        xy, h = foot
        report['foot_slide_mps'] = round(foot_slide(xy, h, fps), 4)
    return report
