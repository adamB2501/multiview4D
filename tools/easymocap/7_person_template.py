"""Person -> SMPL-X template (EasyMocap fit): rebuild template + tracks2d for object 1 only.
Run from the repo root with .venv. The backpack's template and tracks are kept.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d import pipeline as P
from mv4d.template.base import Template
from mv4d.template.smplx_person import SMPLXMotion

cap = Capture("captures/Date01_Sub01_backpack_back")
root = Path(cap.root)

# 1. keep the first run's person template (Hunyuan) for comparison
old = cap.template_dir / "obj_01"
bak = cap.template_dir / "obj_01_ai_run1"
if old.exists() and not bak.exists():
    shutil.copytree(old, bak)
    print("kept", bak)

# 2. objects.json: person = SMPL-X template from EasyMocap, SMPL-X motion
d = json.loads(cap.objects_path.read_text())
for o in d["objects"]:
    if o["id"] == 1:
        o.update(template="person", motion="smplx",
                 easymocap=str((root / "easymocap" / "output" / "smpl").resolve()))
cap.objects_path.write_text(json.dumps(d, indent=2))
print("objects.json:", [(o["id"], o["template"], o.get("motion")) for o in d["objects"]])

# 3. template for the person only
print("template:", P.stage_template(cap, only=[1]))

# 4. the motion must reproduce the template exactly at its start
tpl = Template.load(cap, 1)
m = SMPLXMotion(tpl, device="cuda")
with torch.no_grad():
    v = m.verts(m.init_params()).cpu().numpy()
print(f"init == template: max diff {1000 * np.abs(v - tpl.verts).max():.3f} mm, "
      f"{len(tpl.verts)} vertices, {len(tpl.faces)} faces")

# 5. 2D point tracks for the person (vertex ids of the new mesh)
r = P.stage_tracks2d(cap, only=[1])
print("tracks2d:", {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if np.ndim(vv) == 0}) for k, v in r.items()})
