# Person as SMPL-X with EasyMocap (scripts of the 2026-12-09 run)

Run in order, from WSL. The SMPL-X model files are a manual download (see SMPLX_DOWNLOAD steps:
register at smpl-x.is.tue.mpg.de, "SMPL-X v1.1 (NPZ+PKL)", unzip to `models/smplx/`; never commit them).

| step | script | what | time |
|---|---|---|---|
| 1 | `1_install_env.sh` | `.venv-easymocap` (reuses `.venv`'s torch via a .pth) + EasyMocap from `third_party/EasyMocap` | ~2 min |
| 2 | `2_patch_chumpy.py` | chumpy for Python 3.12 / NumPy 2 (run with `.venv-easymocap/bin/python`) | s |
| - | `easymocap_body25_smplx.patch` | `git apply` inside `third_party/EasyMocap`: no hand/face stages without hand/face keypoints | s |
| 3 | `3_download_weights.sh` | YOLOv4 + HRNet-w48 (public) | ~3 min |
| 4 | `4_export_capture.py` | frames + intri/extri.yml in EasyMocap's layout (`.venv`) | ~1 min |
| 5 | `5_keypoints.sh` | 2D keypoints, 604 images | 47 s |
| 6 | `6_fit_smplx.sh` | multi-view SMPL-X fit, 151 frames | 18 s |
| 7 | `7_person_template.py` | objects.json person -> template "person", motion "smplx"; template + tracks2d for the person only | ~1 min |
| 8 | `8_track_to_eval.sh` | track (person without the depth-points term), appearance, export, eval | ~20 min |

The other `.py` files are the checks quoted in EASYMOCAP_NOTES.md.
