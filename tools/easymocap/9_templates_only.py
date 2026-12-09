"""Templates for a capture: person from EasyMocap (SMPL-X, bare), other objects as chosen (rigid).
Then a viewer: EasyMocap's body on every frame (no tracker) + each other template at its rest pose.
Usage (repo root, .venv): python chair_templates.py captures/<seq>
"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d import pipeline as P
from mv4d.template.base import Template
from mv4d.export.glb import write_scene_glb
from mv4d.export.viewer import write_viewer
from mv4d.template.smplx_person import easymocap_to_smplx

cap = Capture(sys.argv[1])
emc = (cap.root / "easymocap" / "output" / "smpl").resolve()
d = json.loads(cap.objects_path.read_text())
for o in d["objects"]:
    if o.get("prompt") == "person":
        o.update(template="person", motion="smplx", easymocap=str(emc))
cap.objects_path.write_text(json.dumps(d, indent=2))
print("objects:", [(o["id"], o.get("prompt"), o["template"]) for o in d["objects"]])
rep = P.stage_template(cap)
print("templates:", rep)

# viewer
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
V = []
for t in range(cap.num_frames()):
    p = json.loads((emc / f"{t:06d}.json").read_text())[0]
    with torch.no_grad():
        V.append(sm(**easymocap_to_smplx({k: np.asarray(x) for k, x in p.items() if k != "id"}, sm)).vertices[0].numpy())
objs = [dict(name="person_easymocap", verts=np.stack(V).astype(np.float32), faces=sm.faces.astype(np.int64), appearance=None)]
for o in d["objects"]:
    if o.get("prompt") != "person":
        tpl = Template.load(cap, o["id"])
        objs.append(dict(name=f"obj_{o['id']:02d}_{o.get('prompt')}_template_rest", verts=tpl.verts.astype(np.float32),
                         faces=tpl.faces.astype(np.int64), appearance=None))
        print(f"obj {o['id']} {o.get('prompt')}: {tpl.adapter}, {len(tpl.verts)} vertices, {len(tpl.faces)} faces, "
              f"size {np.ptp(tpl.verts, 0).round(3)} m")
fps = json.loads((cap.root / "sync.json").read_text())["fps"] if (cap.root / "sync.json").exists() else 15.0
out = cap.root / "templates_view"
glb = write_scene_glb(out / "templates.glb", objs, fps)
rest = int(d.get("rest_frame", 0))
cams = cap.cameras()
html = write_viewer(out / "viewer_templates.html", glb, cams, [cap.read_frame(c.name, rest) for c in cams], fps,
                    target=objs[0]["verts"][rest].mean(0))
print("viewer:", html)
