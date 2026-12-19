# Phase 1 findings: RGB MoCap FBX export (sample clip)

Source: a local RGB MoCap FBX export (not included in this repo). The original was never modified.
Inspected with `tools/inspect_fbx.py` in headless Blender 5.3.0.

## Structure
- Armature (one), 93 bones, root `Hips`, scale 1.0.
- Frame rate 30 fps.
- Scene frame range 1-250, but the action keyframes run 1-319. **Pipeline must use the action's own key range, not the scene range.**
- One action, `<name>|Motion|BaseLayer`, with 770 F-curves.

## Which bones move
- 770 F-curves = 77 animated bones x 10 channels (location x3, quaternion rotation x4, scale x3).
- 77 matches GEM-X's SOMA Native77 skeleton. The other 16 armature bones are static rest bones (eyes, jaw, fingers, ends).
- Each animated curve has 319 keys (one per frame), so the export is dense, not sparse.

## Consequences for the design
- Rotations are quaternions, so `quat_continuity` applies to all 77 animated bones.
- Scale channels are probably constant (check before filtering them; skip if so).
- Root translation is the `Hips` location channel.
- Retarget and loop work will use the 77 SOMA names as the source map.

## Verified values (tools/probe_fbx_values.py)
- Action key range: frames 1 to 319 (confirmed).
- Location: 231 curves, only 3 vary (the `Hips` root). The rest are constant.
- Rotation quaternion: 308 curves, 303 vary (77 bones x 4 components; 5 are constant, likely the w of fixed bones).
- Scale: 231 curves, **none vary** (all 1.0). Cleanup should skip scale.

## First clean-up result (tools/run_cleanup.py, headless, Blender 5.3)
Output goes to the git-ignored `out/` folder.

| Measure | Raw | Clean |
|---|---|---|
| Mean jitter (RMS, 2nd difference) | 0.00322 | 0.00043 |
| Quaternion flips | 0 | 0 |
| Lag vs raw (median frames, 77 bones) | - | 0 |

- Deviation from raw: mean 0.0019, p95 0.0072, max 0.052 (quaternion components).
- Raw action verified unchanged after the run.
- **Lag found and fixed:** the causal One Euro filter trailed the capture by a median of 3 frames. Offline zero-phase filtering (forward and backward, averaged) removed it.
- The jitter metric alone can be met by over-smoothing. Lag and deviation together show the cleaned motion is not flattening the capture, but that is one clip, checked by these measures only. Visual review is still needed.

## Known gaps
- The analyzer report is 8 to 11 KB for 77 bones, against the plan's target of about 1.5 KB. It lists every channel with any jitter. Needs trimming.
- The clean-up runs headless only. It is not yet wired into the Blender panel.

## Open items
- Confirm the RGB MoCap project's own frame count matches the 319-frame action (not yet checked against the project file).
- The 5 constant rotation curves: confirm they are fixed bones and not a stuck channel.
