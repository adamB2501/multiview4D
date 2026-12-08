# Rerun only the tracking (2026-12-09)

For the assistant on the machine that ran `Date01_Sub01_backpack_back`.

## Why
In the first run the Hunyuan3D template of the person was good, but the tracker crumpled it from
frame 0 (free deformation graph, nothing preserving the shape) and both objects drifted away
(person after ~frame 110, backpack after ~frame 58, meshes hundreds of metres away).
`tracker_only.patch` changes only the tracking:

- each frame is fitted rigidly first, then deformed; the rest frame is not deformed at all;
- a guard rejects a frame that stretches/crumples (mean edge-length change > 15 %), leaves the
  capture area, or loses > 40 % of its IoU vs the previous frame; it is refitted rigidly from the
  previous pose, or the previous pose is kept ("hold");
- an object less than 35 % visible (vs its rest frame) moves rigidly only;
- `objects.json` gets `"motion"`: `"graph"` for person / yoga mat, `"rigid"` for the rest
  (the backpack is now a rigid body). Set automatically by `tools/run_behave.py` at the track step.

## Steps
1. In the repository root: `git apply tracker_only.patch` (it applies on top of your
   `fixes.patch` changes; it touches only `mv4d/track/tracker.py`, `mv4d/pipeline.py`,
   `tools/run_behave.py`). Run the CPU tests: `.venv/bin/python -m pytest -q` (23 pass).
2. In `captures/Date01_Sub01_backpack_back/progress.json`, remove `"track"`, `"appearance"`,
   `"export"` and `"eval"` from the list of finished stages. Do NOT remove the earlier stages:
   masks, depth, static part and templates are kept and reused (no new Hunyuan generation).
3. Delete or rename the old outputs so they are not mixed up: `track/`, `appearance/`, `export/`,
   `eval/` inside the capture folder (rename to `*_run1` to keep them for comparison).
4. Run the same command as the first time (`./run.sh` with the same arguments). Only
   `track`, `appearance`, `export`, `eval` run. If GPU memory is tight, run it in a fresh process.

## What to send back
- `run_log.txt` (the part of this run): lines `frame ... rejected (...)` say which frames the guard
  refused and why;
- `track/obj_01/report.json`, `track/obj_02/report.json` (per-frame IoU, `visible`, `stretch`,
  `rejected`, `mean_stretch`);
- `eval/` (metrics.md, plots) and `export/` (animation.glb, obj_kk/frames/).

## If something goes wrong
- Many frames "hold" in a row for the person: report it with the reasons printed; do not loosen
  the thresholds (`max_stretch`, `iou_drop`, `min_visible` in `TrackConfig`) without saying so.
- Do not change the energy weights or the template stage. Do not push `captures/` (BEHAVE data).
