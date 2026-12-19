"""Experiment harness: algorithmic cleanup methods scored against known truth. No Blender.

Synthetic clips have an exact correct answer, so error can be measured, not guessed.
Each clip is a smooth reach (a fast intentional move) with sensor-style noise and spikes.
Methods are compared on error vs truth, lag, and residual jitter.

Agent and video methods are NOT run here. They need a live Claude session and are a
separate, later experiment (see docs/experiments.md).
"""

import numpy as np

from . import analyze, filters

FPS = 30.0


def synthetic_clip(seed, n=300):
    """Ground truth: calm sway, then a fast reach, then a settle. Plus noise and spikes."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    sway = 0.05 * np.sin(2 * np.pi * t / 90.0)
    reach_centre = rng.uniform(90, 200)
    reach = 0.6 / (1 + np.exp(-(t - reach_centre) / 4.0))  # fast intentional move
    truth = sway + reach
    noisy = truth + rng.normal(0, 0.01, n)
    spikes = rng.choice(n, size=max(3, n // 60), replace=False)
    noisy[spikes] += rng.choice([-1, 1], size=len(spikes)) * rng.uniform(0.1, 0.25, len(spikes))
    return truth, noisy


def methods():
    """name -> function(noisy, fps) -> cleaned. The shipped defaults are used throughout."""
    return {
        'raw (no cleanup)': lambda x, fps: x,
        'moving average (hw 4)': lambda x, fps: filters.uniform_moving_average(x, 4),
        'one euro causal': lambda x, fps: filters.one_euro(x, fps),
        'one euro zero-phase only': lambda x, fps: filters.one_euro_zero_phase(x, fps),
        'spike removal + zero-phase (shipped)': lambda x, fps: filters.one_euro_zero_phase(
            filters.despike(x), fps),
    }


def lag_of(truth, out, max_lag=6):
    """Shift k that best aligns out(t) with truth(t-k), in frames (>=0 means trailing)."""
    best_k, best_err = 0, float('inf')
    for k in range(max_lag + 1):
        err = np.mean((out[k:] - truth[:len(truth) - k]) ** 2) if k else np.mean((out - truth) ** 2)
        if err < best_err:
            best_k, best_err = k, err
    return best_k


def score(truth, out):
    return {
        'mae': float(np.mean(np.abs(out - truth))),
        'reach_mae': float(np.mean(np.abs(out - truth)[truth.argmax() - 30:truth.argmax() + 30])),
        'jitter': analyze.jitter_rms(out),
        'lag_frames': lag_of(truth, out),
    }


def run(seeds=range(20)):
    """Average each method's scores over the seeds. Returns {method: {metric: mean}}."""
    table = {}
    for name, fn in methods().items():
        rows = []
        for s in seeds:
            truth, noisy = synthetic_clip(s)
            rows.append(score(truth, fn(noisy, FPS)))
        table[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return table


if __name__ == '__main__':
    results = run()
    print(f"{'method':38s} {'mae':>8s} {'reach':>8s} {'jitter':>9s} {'lag':>5s}")
    for name, v in results.items():
        print(f"{name:38s} {v['mae']:8.5f} {v['reach_mae']:8.5f} {v['jitter']:9.5f} {v['lag_frames']:5.1f}")
