"""Viewer of EasyMocap's raw SMPL-X body, one mesh per frame (no tracker, no smoothing, no texture).
Same viewer as the pipeline's export (camera photos of the rest frame). Run from the repo root with .venv.
Output: captures/<seq>/easymocap/viewer_easymocap.html
"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d.export.glb import write_scene_glb
from mv4d.export.viewer import write_viewer
from mv4d.template.smplx_person import easymocap_to_smplx

cap = Capture("captures/Date01_Sub01_backpack_back")
src = Path(json.loads(cap.objects_path.read_text())["objects"][0]["easymocap"])
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
V = []
for t in range(cap.num_frames()):
    p = json.loads((src / f"{t:06d}.json").read_text())[0]
    with torch.no_grad():
        V.append(sm(**easymocap_to_smplx({k: np.asarray(x) for k, x in p.items() if k != "id"}, sm)).vertices[0].numpy())
V = np.stack(V).astype(np.float32)
fps = json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 30.0
out = cap.root / "easymocap"
glb = write_scene_glb(out / "easymocap_raw.glb",
                      [dict(name="person_easymocap_raw", verts=V, faces=sm.faces.astype(np.int64), appearance=None)], fps)
cams = cap.cameras()
photos = [cap.read_frame(c.name, 0) for c in cams]
html = write_viewer(out / "viewer_easymocap.html", glb, cams, photos, fps, target=V[0].mean(0))
print(V.shape, "->", html, f"{Path(html).stat().st_size / 1e6:.1f} MB")
