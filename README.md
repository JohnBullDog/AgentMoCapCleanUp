# MoCap Refine

Per-bone cleanup for RGB MoCap animation, as a Blender 5.3 add-on, plus a headless tool.

## What it does
- **Clean motion, per bone.** Quaternion sign fixes, spike removal, zero-phase One Euro filter, renormalization. Each bone takes its own settings: a per-bone table with group defaults (root, spine, arms, legs, fingers, other) and bone overrides.
- **Original / corrected slider.** Blends the whole clip live between the raw capture (0) and the corrected motion (1). The raw action is never changed.
- **Find loop.** Sets the scene range to the best seamless loop of at least 2 seconds.
- **Export FBX (Unity).** Y up, -Z forward, full clip range. Round-trip verified: 93 bones, frames 1-319.
- **Agent.** Sends a compact report and your prompt to a persistent Claude Code session, and accepts a reply only if it passes validation. Quality modes: Save tokens, Balanced, Best quality (default).

## Verified
- 25 unit tests (`tests/`), run with Blender 5.3's Python.
- Headless add-on test (`tools/test_addon.py`): register, clean, slider at 0/0.5/1, loop, export, reimport, unregister.

## Not built yet
- Retarget to a named character rig (needs target bone maps).
- Stylize controls in the panel (the `exaggerate` setting exists in the table only).
- Live agent test (the CLI call is tested with a fake runner, not a real session).
- Public repo (waiting on your name and visibility choice).

## Known limits
- The "pops" count is relative to the median step. Smoothing lowers that median, so the count can rise after a good cleanup. Do not read it as a quality score.
- Jitter can be reduced by over-smoothing. Lag and per-bone deviation are the checks against that.
- Foot slide uses a 0.25 m/s planted threshold. That value is a judgment call for the experiments.
