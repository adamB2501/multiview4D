"""Does mv4d's SMPLXPersonAdapter read EasyMocap's SMPL-X output the way EasyMocap meant it?
Run with .venv-easymocap from third_party/EasyMocap. Compares vertices (mm) for a few frames:
  A  EasyMocap's own body model with the file's params (ground truth of the fit)
  B  what the adapter does now: smplx(global_orient=Rh, transl=Th, body_pose=poses[:63])
  C  body_pose=poses[3:66] (skip the 3 zeros EasyMocap stores for the root)
  D  C + translation correction for EasyMocap's Rh being applied about the origin, not the pelvis
"""
import json, sys
from pathlib import Path
import numpy as np, torch, smplx
from easymocap.smplmodel import load_model

out = Path(sys.argv[1])
models = sys.argv[2]
em = load_model(gender="neutral", model_type="smplx", model_path="data/smplx")
sm = smplx.create(models, model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
T = lambda a: torch.tensor(np.asarray(a, np.float32)).view(1, -1)
print("poses length:", len(json.loads((out / "000000.json").read_text())[0]["poses"][0]))
for i in [0, 50, 100, 150]:
    p = json.loads((out / f"{i:06d}.json").read_text())[0]
    A = em(return_verts=True, return_tensor=False, **{k: np.asarray(v) for k, v in p.items() if k != "id"})[0]
    poses = T(p["poses"])
    with torch.no_grad():
        B = sm(betas=T(p["shapes"]), global_orient=T(p["Rh"]), transl=T(p["Th"]), body_pose=poses[:, :63]).vertices[0].numpy()
        C = sm(betas=T(p["shapes"]), global_orient=T(p["Rh"]), transl=T(p["Th"]), body_pose=poses[:, 3:66]).vertices[0].numpy()
        z = sm(betas=T(p["shapes"]))
        J0 = z.joints[0, 0].numpy()                                  # pelvis at rest
        Rm = torch.from_numpy(np.asarray(__import__("cv2").Rodrigues(np.asarray(p["Rh"][0], np.float64))[0], np.float32)).numpy()
        D = C + (Rm @ J0 - J0)                                       # rotate about origin instead of pelvis
    e = lambda X: 1000 * np.linalg.norm(X - A, axis=1).mean()
    print(f"frame {i:3d}: centre {A.mean(0).round(3)}  error vs EasyMocap: B {e(B):7.1f} mm  C {e(C):7.1f} mm  D {e(D):7.1f} mm")
