"""Is EasyMocap's body in the same world as our measured person hull? (run from repo root, .venv-easymocap)"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx, cv2
from scipy.spatial import cKDTree

sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d.template.base import load_rest_hull_mesh

cap = Capture("captures/Date01_Sub01_backpack_back")
sm = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
T = lambda a: torch.tensor(np.asarray(a, np.float32)).view(1, -1)
for i in [0, 50, 100, 150]:
    p = json.loads(Path(f"{cap.root}/easymocap/output/smpl/{i:06d}.json").read_text())[0]
    with torch.no_grad():
        z = sm(betas=T(p["shapes"]))
        J0 = z.joints[0, 0].numpy()
        R = cv2.Rodrigues(np.asarray(p["Rh"][0], np.float64))[0].astype(np.float32)
        v = sm(betas=T(p["shapes"]), global_orient=T(p["Rh"]), transl=T(p["Th"]),
               body_pose=T(p["poses"])[:, 3:66]).vertices[0].numpy() + (R @ J0 - J0)
    hv, hf = load_rest_hull_mesh(cap, 1, i)
    d_body_to_hull = cKDTree(hv).query(v)[0]
    print(f"frame {i:3d}: body centre {v.mean(0).round(3)}  hull centre {hv.mean(0).round(3)}  "
          f"body->hull surface median {1000*np.median(d_body_to_hull):.0f} mm, 90% {1000*np.percentile(d_body_to_hull, 90):.0f} mm")
