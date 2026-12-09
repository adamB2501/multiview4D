"""Appearance (colours from the cameras) for the chair recording, then a coloured viewer.
Person: EasyMocap's bodies written as its 'track' (no tracking). Chair: its rigid track.
Usage (repo root, .venv): python chair_appearance.py captures/<seq>
"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d import pipeline as P
from mv4d.export.glb import write_scene_glb
from mv4d.export.viewer import write_viewer
from mv4d.template.smplx_person import easymocap_to_smplx

cap = Capture(sys.argv[1])
d = json.loads(cap.objects_path.read_text())
person = next(o for o in d["objects"] if o.get("prompt") == "person")
emc = Path(person["easymocap"])

# 1. EasyMocap bodies -> track/obj_01 (what appearance and the viewer read)
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
V = []
for t in range(cap.num_frames()):
    p = json.loads((emc / f"{t:06d}.json").read_text())[0]
    with torch.no_grad():
        V.append(sm(**easymocap_to_smplx({k: np.asarray(x) for k, x in p.items() if k != "id"}, sm)).vertices[0].numpy())
V = np.stack(V).astype(np.float32)
tdir = Capture.obj_dir(cap.track_dir, person["id"])
tdir.mkdir(parents=True, exist_ok=True)
np.save(tdir / "verts.npy", V)
np.save(tdir / "faces.npy", sm.faces.astype(np.int64))
cap.write_report(tdir, {"obj": person["id"], "source": "EasyMocap SMPL-X, no tracking", "frames": len(V)})
print("person track (EasyMocap):", V.shape, flush=True)

# 2. appearance for both objects
print("===== appearance =====", flush=True)
rep = P.stage_appearance(cap)
for k, r in rep.items():
    print(f"object {k}: seen {r.get('seen_fraction', float('nan')):.2f} of the surface", flush=True)

# 3. coloured viewer (no smoothing: the meshes as they are)
objs = []
for o in d["objects"]:
    k = o["id"]
    t = Capture.obj_dir(cap.track_dir, k)
    app = dict(np.load(Capture.obj_dir(cap.appearance_dir, k) / "appearance.npz"))
    objs.append(dict(name=f"obj_{k:02d}_{o.get('prompt')}", verts=np.load(t / "verts.npy").astype(np.float32),
                     faces=np.load(t / "faces.npy").astype(np.int64), appearance=app))
fps = json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 15.0
out = cap.root / "templates_view"
glb = write_scene_glb(out / "tracked_coloured.glb", objs, fps)
rest = int(d.get("rest_frame", 0))
cams = cap.cameras()
html = write_viewer(out / "viewer_tracked_coloured.html", glb, cams, [cap.read_frame(c.name, rest) for c in cams], fps,
                    target=objs[0]["verts"][rest].mean(0))
print("viewer:", html)
