# Person as SMPL-X from EasyMocap: first run (2026-12-09)

## What ran
- EasyMocap (zju3dv/EasyMocap, commit e6006fd) in its own env `.venv-easymocap`, using the main
  `.venv`'s torch 2.15 (a `.pth` file), plus chumpy patched for Python 3.12 / NumPy 2.
- 2D keypoints: `apps/preprocess/extract_keypoints.py --mode yolo-hrnet` (YOLOv4 + HRNet-w48),
  604 images in 47 s, person found in all of them (confidence 0.66-0.68, body25).
- Fit: `apps/demo/mv1p.py --body body25 --model smplx --gender neutral --undis`, 151 frames in 18 s.
  Local EasyMocap patch: with `--model smplx` it always ran the hand and face stages, which crash
  without hand/face keypoints (`easymocap/pipeline/basic.py`: only when the joints exist).
- The fitted body is in our world: its surface is ~24 mm (median) from the measured person hull
  on frames 0, 50, 100, 150.

## Fixed in `mv4d/template/smplx_person.py`
1. Reading EasyMocap's output: `poses[3:66]` is the body (3 zeros for the root come first), and
   EasyMocap applies Rh about the origin, smplx about the pelvis: `transl = Th + R(Rh) J0 - J0`.
   Before: body 19-45 cm off; after: 4.5 mm from EasyMocap's own vertices.
2. `SMPLXMotion` starts from the rest frame's fitted pose (was all zeros: a T-pose at the origin),
   and has `g_rot` / `g_trans` (a rigid transform about the centre), which the tracker's
   rigid-first fit and hull snap need. Its start reproduces the template exactly (0.000 mm).

## Clothing offsets broke the stretch guard (now off: offset_iters=0)
Rest frame IoU per camera 0.72-0.82 (best of all runs), but every later frame is rejected for
stretch (0.25-0.97 > 0.15), so the person only moves rigidly. Cause, measured with EasyMocap's
own poses (known-good bodies):

| pose of frame | stretch with offsets | bare body |
|---|---|---|
| 1 | 0.057 | 0.004 |
| 9 | 0.245 | 0.023 |
| 50 | 0.855 | 0.052 |

The offsets (median 23 mm, max 50 mm) are added in world space after posing, so they don't turn
with the limbs; 5,570 of 31,378 edges are under 1 mm, which makes the relative measure explode.
Options: rotate the offsets with each vertex's skinning transform (LBS), or measure the stretch
on the bare body for `smplx` motion. The run was stopped at frame 11; log in
`captures/.../run3_smplx_stopped.log`.

Decision (run 4 on): no offsets, bare body. EasyMocap's bare body, untracked, matches the masks at
IoU 0.77 on average (0.74 worst frame, every 5th frame checked); with offsets frame 0 was 0.88.

## Depth points pull the bare body apart (energy weight changed for the person only)
**This changes an energy weight, which RERUN_TRACKING.md asked not to do. Agreed with the user.**

Run 4 (bare body, default weights): no rejected frames, but the tracker made the person worse each
frame: frame 0 went from EasyMocap's 0.79 to 0.69, frame 10 to 0.57. Frame 0 fitted alone, starting
from EasyMocap's pose (IoU 0.788), switching off one term at a time:

| tracker energy | IoU after the fit | largest joint change |
|---|---|---|
| default | 0.587 | 43 deg |
| no pose regulariser (reg=0) | 0.577 | 31 deg |
| no 2D tracks (trk=0) | 0.591 | 44 deg |
| no photo term (photo=0) | 0.589 | 41 deg |
| **no depth points (pts=0)** | **0.838** | 29 deg |

The depth points are measured on the clothed surface; the bare body is 2-3 cm inside it, and the
tracker twists the limbs to reach them. Run 5: person tracked with `Weights(pts=0.0)`, backpack
with the default weights (`tools/easymocap/8_track_to_eval.sh`).

## Run 5 results (eval/metrics.md)
| | run 1 (Hunyuan mesh, old tracker) | run 5 (bare SMPL-X, person pts=0) |
|---|---|---|
| person mean IoU (route C) | 0.584 | **0.800** |
| person min IoU | 0.000 (lost after ~131) | **0.502** |
| person jitter | 22,996 mm (lost frames) | **18.6 mm** |
| backpack mean IoU | 0.299 | **0.536** (min 0, hidden behind the person) |
| scene LPIPS / SSIM / PSNR | 0.310 / 0.720 / 24.8 | **0.217 / 0.785** / 22.5 |

Person: 0 frames rejected by the guard, mean stretch 0.086. Tracking took 40 min (2386 s) for the
person (first fit + full SMPL-X forward each iteration), 12 min for the backpack.
Previous runs' outputs are kept as `track_run1/`, `appearance_run1/`, `export_run1/`, `eval_run1/`;
the Hunyuan person template as `template_run1_obj_01_ai/`.
