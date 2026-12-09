# Results index (branch fixes-2026-12-08)

Everything produced on the RTX 5060 Ti machine (WSL2), every run, and the data it comes from.
**BEHAVE research licence: this repository must stay private.** SMPL-X model files are not included
(licence: download them yourself, see `tools/easymocap/README.md`).

## Source data (`data/behave/`)
- `video/Date01_Sub01_backpack_back.{0..3}.color.mp4` and `video/Date01_Sub01_chairwood_hand.{0..3}.color.mp4`:
  the 4 cameras of each recording, plus `*.time.json` timestamps.
- `calibs/Date01/`, `calibs/intrinsics/`: the calibration used (the other days are not needed).
- Each capture uses 10 s from 1 s in, at 15 fps: 151 frames x 4 cameras.

## Recording 1: `captures/Date01_Sub01_backpack_back/` (person + backpack)
Shared stages, run once and reused by every run:
`calib/`, `frames/`, `sync.json`, `import_report.json` (import), `masks/`, `masks_raw/` (SAM 3.1),
`area/`, `area.json`, `measure/` (Depth Anything 3 + hulls), `static/` (floor), `objects.json`, `progress.json`.

| run | what | person result | where |
|---|---|---|---|
| 1 | Hunyuan3D person + backpack, original tracker | IoU 0.584, lost after ~131 | `template_run1_obj_01_ai/`, `track_run1/`, `appearance_run1/`, `export_run1/`, `eval_run1/`, `run_log_run1.txt` |
| 2 | Adam's new tracker (guard) | every frame rejected (stretch), stopped at 51 | `track_stopped_0200/` (partial), log in `run_log.txt` |
| 3 | EasyMocap SMPL-X person with clothing offsets | every frame rejected (offsets don't turn with limbs), stopped at 11 | `run3_smplx_stopped.log` |
| 4 | bare SMPL-X, default weights | tracker worse each frame (depth points), stopped at 10 | `track_stopped_141601/` (partial) |
| **5** | **bare SMPL-X, person tracked without depth points** | **IoU 0.800, min 0.502, jitter 18.6 mm** | `template/`, `track/`, `appearance/`, `export/` (viewer.html, animation.glb), `eval/`, `run5_log.txt` |

EasyMocap (person): `easymocap/` = `images/`, `intri.yml`, `extri.yml` (export), `annots/` (2D keypoints),
`output/keypoints3d/`, `output/smpl/` (SMPL-X per frame), `viewer_easymocap.html` (raw EasyMocap body, no tracker).

## Recording 2: `captures/Date01_Sub01_chairwood_hand/` (person + wooden chair)
Templates only, no static/eval. Person = EasyMocap SMPL-X with no tracking; chair = rigid template, tracked rigidly.
- `template/obj_01` (SMPL-X), `template/obj_02` (rigid_fusion, 3193 vertices, 0.50 x 0.57 x 0.61 m: backrest probably incomplete)
- `track/obj_01` = EasyMocap's bodies (not tracked), `track/obj_02` = chair, mean IoU 0.625 (0.64 already at the rest frame)
- `appearance/`: colours, person 98 % / chair 88 % of the surface seen
- `templates_view/`: `viewer_templates.html` (chair still), `viewer_tracked.html` (grey), `viewer_tracked_coloured.html`
- logs: `run_log.txt`, `run_templates_log.txt`, `run_chair_track_log.txt`

## Code and notes
- Commits on this branch, each describing its problem: `git log master..fixes-2026-12-08`.
- `FIXES_2026-12-08.md`: first run (floor vs ceiling, SAM 3.1, measure, Hunyuan decimation).
- `EASYMOCAP_NOTES.md`: SMPL-X adapter fixes, clothing offsets, depth points, run 5 numbers.
- `tools/easymocap/`: every script used, in order (README inside), and the EasyMocap patch.
- `fixes.patch`: all code changes vs master.
- Viewers have no smoothing unless made by the pipeline's export (run 1 and run 5 `export/viewer.html`).
