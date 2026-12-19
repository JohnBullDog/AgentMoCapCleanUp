"""Read-only lag check: does the cleaned motion trail the raw capture? (Blender 5.3, headless)

For each rotation channel, finds the frame shift k that best matches clean(t) to raw(t-k).
A consistent positive k means the filter delays fast motion by k frames.
Run: blender -b <clean.blend> --factory-startup -P tools/check_lag.py -- <out.json>
"""

import json
import sys

import bpy
import numpy as np

sys.path.insert(0, __file__.rsplit('tools', 1)[0])
from mocap_refine.blender import actions as A  # noqa: E402

out_path = sys.argv[sys.argv.index('--') + 1]
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
acts = {a.name: a for a in bpy.data.actions}
raw = next(a for a in acts.values() if a.name.endswith('BaseLayer'))
clean = next(a for a in acts.values() if a.name.endswith('|clean'))

raw_g = A.group_by_bone(A.fcurves_of(raw))
clean_g = A.group_by_bone(A.fcurves_of(clean))

shifts = []
for bone, kinds in raw_g.items():
    rot = kinds.get('rotation_quaternion', {})
    if len(rot) != 4 or bone not in clean_g:
        continue
    r = np.stack([A.read_values(rot[i])[1] for i in range(4)], axis=1)
    c = np.stack([A.read_values(clean_g[bone]['rotation_quaternion'][i])[1] for i in range(4)], axis=1)
    best_k, best_err = 0, float('inf')
    for k in range(0, 6):  # clean lags raw by 0..5 frames
        if k == 0:
            err = np.mean((c - r) ** 2)
        else:
            err = np.mean((c[k:] - r[:-k]) ** 2)
        if err < best_err:
            best_k, best_err = k, err
    # only count bones with real motion, so flat channels don't drown the answer
    if np.var(r) > 1e-6:
        shifts.append(best_k)

hist = {str(k): shifts.count(k) for k in sorted(set(shifts))}
result = {'bones_checked': len(shifts), 'best_shift_histogram': hist,
          'median_shift': float(np.median(shifts)) if shifts else None}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
print('LAG', json.dumps(result))
