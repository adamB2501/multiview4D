"""Mask IoU of EasyMocap's per-frame SMPL-X body, with and without the clothing offsets, scored like the
tracker (scale 0.5, pixels of other objects ignored). No tracking: EasyMocap's poses as they are.
Run from the repo root with .venv."""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx, cv2
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d.render_cpu import rasterize
from mv4d.template.base import Template
from mv4d.template.smplx_person import easymocap_to_smplx

cap = Capture("captures/Date01_Sub01_backpack_back")
cams = cap.cameras()
names = cap.camera_names()
tpl = Template.load(cap, 1)
off = tpl.data["offsets"]
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
faces = sm.faces.astype(np.int64)
src = Path(json.loads(cap.objects_path.read_text())["objects"][0]["easymocap"])

def iou(verts, t, s=0.5):
    out = []
    for c, n in zip(cams, names):
        cs = c.scaled(s)
        r = rasterize(cs, verts, faces).mask
        lab = cv2.resize(cap.read_labels(n, t), (cs.width, cs.height), interpolation=cv2.INTER_NEAREST)
        mm = lab == 1
        other = (lab > 0) & ~mm
        u = ((r | mm) & ~other).sum()
        out.append(float((r & mm).sum() / u) if u else 1.0)
    return out

rows = []
for t in range(0, cap.num_frames(), 5):
    p = json.loads((src / f"{t:06d}.json").read_text())[0]
    with torch.no_grad():
        v = sm(**easymocap_to_smplx({k: np.asarray(x) for k, x in p.items() if k != "id"}, sm)).vertices[0].numpy()
    bare = iou(v, t)
    rows.append((t, np.mean(bare), min(bare), np.mean(iou(v + off, t)) if t == 0 else np.nan))
    print(f"frame {t:3d}: bare body IoU mean {np.mean(bare):.3f}  min cam {min(bare):.3f}"
          + (f"   (with offsets {rows[-1][3]:.3f})" if t == 0 else ""), flush=True)
a = np.array(rows)
print(f"\nALL {len(a)} frames, bare EasyMocap body, no tracking: mean IoU {a[:,1].mean():.3f}, "
      f"worst frame {a[:,1].min():.3f}, worst camera {a[:,2].min():.3f}")
