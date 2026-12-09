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

## Not fixed (design): the clothing offsets break the stretch guard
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
