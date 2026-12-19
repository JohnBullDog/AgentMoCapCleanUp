"""Pure-numpy motion filters. No bpy import, so these are unit-testable anywhere.

Arrays are shaped (frames, channels). Frame rate is passed explicitly.
"""

import numpy as np


def quat_continuity(quats):
    """Flip quaternion signs so consecutive frames take the short path.

    quats: (frames, 4) array, w-first or any fixed order. Returns a new array.
    """
    q = np.asarray(quats, dtype=float).copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


def _per_frame(value, n):
    """A scalar or a per-frame array, as a float array of length n."""
    return np.broadcast_to(np.asarray(value, dtype=float), (n,))


def despike(values, window=5, threshold=3.0):
    """Replace isolated outliers with the local median.

    A sample is an outlier when it deviates from the local median by more than
    `threshold` times the median absolute deviation of the window. Real fast
    motion moves the median too, so it is left alone.
    """
    x = np.asarray(values, dtype=float).copy()
    n = len(x)
    thr = _per_frame(threshold, n)
    half = window // 2
    out = x.copy()
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = x[lo:hi]
        med = np.median(seg)
        mad = np.median(np.abs(seg - med)) * 1.4826
        # A flat window has zero MAD, so floor the scale at a small fraction of the
        # whole signal's range. Otherwise any spike in a flat section is never flagged.
        scale = max(mad, 0.02 * np.ptp(x), 1e-12)
        if abs(x[i] - med) > thr[i] * scale:
            out[i] = med
    return out


def _alpha(cutoff, rate):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau * rate)


def one_euro(values, rate, min_cutoff=0.8, beta=2.0, d_cutoff=1.0):
    """One Euro adaptive low-pass filter, per channel.

    Slow motion gets strong smoothing (min_cutoff). Fast motion raises the cutoff
    (beta), so intentional fast movement is kept rather than flattened.
    rate: frames per second.

    Defaults chosen by measurement on a synthetic step with noise (see
    tests/test_core.py): beta 0.05 lagged the step badly; beta 2.0 tracked it
    while still halving the noise on still sections.
    """
    x = np.asarray(values, dtype=float)
    one_d = x.ndim == 1
    if one_d:
        x = x[:, None]
    mc = _per_frame(min_cutoff, len(x))  # per-frame settings, or scalars broadcast
    bt = _per_frame(beta, len(x))
    out = np.empty_like(x)
    out[0] = x[0]
    dx_hat = np.zeros(x.shape[1])
    for i in range(1, len(x)):
        dx = (x[i] - out[i - 1]) * rate
        a_d = _alpha(d_cutoff, rate)
        dx_hat = a_d * dx + (1 - a_d) * dx_hat
        cutoff = mc[i] + bt[i] * np.abs(dx_hat)
        a = _alpha(cutoff, rate)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out[:, 0] if one_d else out


def one_euro_zero_phase(values, rate, **kwargs):
    """Offline One Euro with no lag: filter forward, filter backward, average.

    A causal filter trails fast motion by a few frames (measured: median 3 frames at
    30 fps on RGB MoCap output). This clip is processed offline, so the future
    samples are available. Running the filter in both directions and averaging
    cancels the delay while keeping the smoothing.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    # Per-frame arrays must run backwards with the signal in the backward pass.
    back = {k: (np.asarray(v, dtype=float)[::-1] if np.ndim(v) else v) for k, v in kwargs.items()}
    fwd = one_euro(x, rate, **kwargs)
    bwd = one_euro(x[::-1], rate, **back)[::-1]
    return 0.5 * (fwd + bwd)


def uniform_moving_average(values, half_width=2):
    """Baseline for comparison: plain box filter that flattens everything alike."""
    x = np.asarray(values, dtype=float)
    k = 2 * half_width + 1
    pad = np.pad(x, ((half_width, half_width),) + ((0, 0),) * (x.ndim - 1), mode='edge')
    kernel = np.ones(k) / k
    if x.ndim == 1:
        return np.convolve(pad, kernel, mode='valid')
    return np.stack([np.convolve(pad[:, c], kernel, mode='valid') for c in range(x.shape[1])], axis=1)
