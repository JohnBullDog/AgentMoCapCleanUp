# MoCap Refine

Per-bone cleanup for RGB MoCap animation, as a Blender 5.3 add-on, plus a headless tool and experiments.

## What it does
- **Clean motion, per bone.** Quaternion sign fixes, spike removal, zero-phase One Euro filter, renormalization. Settings: defaults, six body groups (root, spine, arms, fingers, legs, other), and per-bone overrides, all as sliders in the panel.
- **Original / corrected slider.** Blends the whole clip live between the raw capture (0) and the corrected motion (1). The raw action is never changed.
- **Find loop.** Sets the scene range to the best seamless loop of at least 2 seconds.
- **Export FBX (Unity).** Y up, -Z forward, full clip range. Round-trip verified: 93 bones, frames 1-319.
- **Agent.** Sends a compact report, your prompt and the current settings to a persistent Claude Code session. Replies are accepted only if they pass validation, and appear as plain-language lines with Apply and Discard.
- **Quality modes:** Save tokens, Balanced, Best quality (default). Higher quality sends more report detail and more video frames.
- **Video (optional, off by default).** Sends evenly spaced still frames of your video to the agent. Turn it on per clip. Frames show real people.
- **Recipes.** Save and load validated settings sets in the project folder.
- **Experiments.** Algorithm baselines on synthetic clips with known truth. See `docs/experiments.md`.

## Verified
- 35 unit tests (`tests/`), run with Blender 5.3's Python.
- Headless add-on test (`tools/test_addon.py`): register, settings from controls, clean, slider at 0/0.5/1, loop, export, reimport, proposal round-trip, unregister.
- Video frames extracted with ffmpeg from a real clip.

## Not built yet
- **Retarget** to a named character (Mixamo, Unity). Needs a target rig to test against.
- **Time warp, anticipation and overshoot** for stylize. Exaggerate works; the rest does not exist yet.
- **Agent-directed edits in the experiment.** Needs a live Claude session and a calibration run.
- **Live agent test.** The CLI call is tested with a fake runner only.
- **Mixamo dataset and rendered ground-truth clips.** Waiting on your download.
- **A/B history, stage cache, auto-flagged segments, regression clip set.** Not started.
- **Blender panel visual check.** Registers headless; not looked at in the window.

## Known limits
- The pops count is relative to the median step. Smoothing lowers that median, so the count can rise after a good cleanup. Do not read it as a quality score.
- Jitter can be reduced by over-smoothing. Lag and deviation are the checks against that.
- Foot slide uses a 0.25 m/s planted threshold. That is a judgment call for the experiments.
- Video frames are evenly spaced across the clip, not focused on the segments that need judgment.
