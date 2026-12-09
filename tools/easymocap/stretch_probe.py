"""What 'stretch' does the tracker's guard measure for EasyMocap's own poses (known-good bodies)?
Run from the repo root with .venv (GPU not needed)."""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d.template.base import Template
from mv4d.template.smplx_person import SMPLXMotion, easymocap_to_smplx

cap = Capture("captures/Date01_Sub01_backpack_back")
tpl = Template.load(cap, 1)
m = SMPLXMotion(tpl)
f = tpl.faces
e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
L0 = np.linalg.norm(tpl.verts[e[:, 0]] - tpl.verts[e[:, 1]], axis=1)
print(f"edges {len(e)}, rest length: min {1000*L0.min():.3f} mm, median {1000*np.median(L0):.1f} mm, "
      f"{(L0 < 1e-3).sum()} edges < 1 mm")
def stretch(v):
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    r = np.abs(L / L0 - 1)
    return r.mean(), np.median(r), np.percentile(r, 99)
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
src = Path(json.loads(cap.objects_path.read_text())["objects"][0]["easymocap"])
for i in [1, 5, 9, 50]:
    p = json.loads((src / f"{i:06d}.json").read_text())[0]
    kw = easymocap_to_smplx({k: np.asarray(v) for k, v in p.items() if k != "id"}, sm)
    with torch.no_grad():
        q = m.init_params(); q["body_pose"] = kw["body_pose"][0]
        v = m.verts(q).numpy()
    mean, med, p99 = stretch(v)
    print(f"EasyMocap pose of frame {i:3d}: guard 'stretch' mean {mean:.3f}  median {med:.3f}  99% {p99:.3f}")
# offsets alone: how big, and do they collapse tiny edges?
off = tpl.data["offsets"]
print(f"offsets: median {1000*np.median(np.linalg.norm(off,axis=1)):.1f} mm, max {1000*np.linalg.norm(off,axis=1).max():.1f} mm")
# same poses WITHOUT the clothing offsets (bare SMPL-X body vs bare rest body)
m.offsets = torch.zeros_like(m.offsets)
with torch.no_grad():
    rest_bare = m.verts(m.init_params()).numpy()
L0 = np.linalg.norm(rest_bare[e[:, 0]] - rest_bare[e[:, 1]], axis=1)
for i in [1, 5, 9, 50]:
    p = json.loads((src / f"{i:06d}.json").read_text())[0]
    kw = easymocap_to_smplx({k: np.asarray(v) for k, v in p.items() if k != "id"}, sm)
    with torch.no_grad():
        q = m.init_params(); q["body_pose"] = kw["body_pose"][0]
        v = m.verts(q).numpy()
    mean, med, p99 = stretch(v)
    print(f"bare body, frame {i:3d}: stretch mean {mean:.3f}  median {med:.3f}  99% {p99:.3f}")
