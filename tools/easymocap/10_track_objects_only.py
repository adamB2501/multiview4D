"""Chair only: 2D point tracks (process 'tracks2d') or rigid tracking + viewer (process 'track').
Person stays EasyMocap (no tracker). Usage (repo root, .venv): python chair_track.py captures/<seq> tracks2d|track
"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d import pipeline as P

cap = Capture(sys.argv[1])
d = json.loads(cap.objects_path.read_text())
others = [o["id"] for o in d["objects"] if o.get("prompt") != "person"]
for o in d["objects"]:
    if o["id"] in others:
        o["motion"] = "rigid"
cap.objects_path.write_text(json.dumps(d, indent=2))

if sys.argv[2] == "tracks2d":
    print("tracks2d:", {k: {kk: vv for kk, vv in v.items() if np.ndim(vv) == 0} for k, v in P.stage_tracks2d(cap, only=others).items()})
    sys.exit(0)

print("===== track =====", flush=True)
for k, r in P.stage_track(cap, only=others).items():
    print(f"object {k}: mean IoU {r['mean_iou']:.3f}, min {r['min_iou']:.3f}, {r['seconds']:.0f} s", flush=True)

from mv4d.export.glb import write_scene_glb
from mv4d.export.viewer import write_viewer
from mv4d.template.smplx_person import easymocap_to_smplx
emc = Path(next(o["easymocap"] for o in d["objects"] if o.get("prompt") == "person"))
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
V = []
for t in range(cap.num_frames()):
    p = json.loads((emc / f"{t:06d}.json").read_text())[0]
    with torch.no_grad():
        V.append(sm(**easymocap_to_smplx({k: np.asarray(x) for k, x in p.items() if k != "id"}, sm)).vertices[0].numpy())
objs = [dict(name="person_easymocap", verts=np.stack(V).astype(np.float32), faces=sm.faces.astype(np.int64), appearance=None)]
for k in others:
    t = Capture.obj_dir(cap.track_dir, k)
    objs.append(dict(name=f"obj_{k:02d}_tracked_rigid", verts=np.load(t / "verts.npy").astype(np.float32),
                     faces=np.load(t / "faces.npy").astype(np.int64), appearance=None))
fps = json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 15.0
out = cap.root / "templates_view"
glb = write_scene_glb(out / "tracked.glb", objs, fps)
rest = int(d.get("rest_frame", 0))
cams = cap.cameras()
html = write_viewer(out / "viewer_tracked.html", glb, cams, [cap.read_frame(c.name, rest) for c in cams], fps,
                    target=objs[0]["verts"][rest].mean(0))
print("viewer:", html)
