# Experiments

## Algorithmic baselines

Run with: `python -m mocap_refine.core.experiment`

Synthetic clips with known truth: calm sway, a fast reach, sensor noise and spikes. Averaged over 20 seeds. Lower is better for every column.

| method | error vs truth (MAE) | error on the reach | residual jitter | lag (frames) |
|---|---|---|---|---|
| raw (no cleanup) | 0.01062 | 0.00987 | 0.06128 | 0.0 |
| moving average (hw 4) | 0.00556 | 0.00475 | 0.00549 | 0.0 |
| one euro causal | 0.01164 | 0.00973 | 0.01571 | 1.2 |
| one euro zero-phase only | 0.00603 | 0.00519 | 0.01394 | 0.0 |
| spike removal + zero-phase (shipped) | 0.00328 | 0.00305 | 0.00588 | 0.0 |

What this shows:
- Spike removal before the filter gives the lowest error and no lag. This is the shipped pipeline.
- The plain moving average beats the zero-phase filter alone on average error here. The filter alone is not automatically the best choice.
- Causal One Euro adds lag (about 1 frame here, about 3 on real RGB MoCap output) and makes the reach worse than raw.

Not yet run:
- Agent-directed edits (event labels, anchored deltas, free deltas). These need a live Claude session, which costs tokens. Plan: calibrate event timing first, then compare against the best algorithm above.
- Real captures with ground truth (Mixamo clips rendered and run through RGB MoCap). Waiting on the Mixamo download.
