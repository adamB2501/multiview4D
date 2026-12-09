"""
M6.4 - People: the SMPL-X body model fitted with EasyMocap.  (GPU / external tools;
NOT tested in the CPU build environment.)

SMPL-X is a standard 3D human body model: a fixed mesh (10,475 vertices) whose
shape is controlled by ~10 "beta" numbers and whose pose by joint rotations
(body, hands, face). Fitting it to the 4 views gives a complete body, including
parts no camera sees well, and a motion model with ~165 numbers per frame.

Steps
-----
1. Export the cameras for EasyMocap:   mv4d.calib.export.write_easymocap
2. Run EasyMocap's multi-view SMPL-X fitting on the synced frames (see its README:
   2D keypoints per view, then the "mv1p" fitting), once per person. It writes one
   JSON of SMPL-X parameters per frame; set this person's "easymocap" in
   objects.json to that output folder.
3. This adapter loads the rest-frame parameters, builds the body mesh with the
   `smplx` package (needs the SMPL-X model files, research licence, from
   smpl-x.is.tue.mpg.de), and adds per-vertex offsets for clothes and hair,
   fitted to the visual hull.
4. The tracker optimises the body pose per frame (SMPLXMotion), starting from
   EasyMocap's per-frame estimate.

Licences: SMPL-X model files are for non-commercial research only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..io import Capture
from .base import Template, TemplateAdapter, load_rest_hull_mesh


def load_easymocap_params(path: Path) -> dict:
    """One EasyMocap output file -> dict of numpy arrays (first person in the file)."""
    d = json.loads(Path(path).read_text())
    person = d[0] if isinstance(d, list) else d
    return {k: np.asarray(v, np.float32) for k, v in person.items() if k != "id"}


def easymocap_to_smplx(params: dict, model) -> dict:
    """EasyMocap's SMPL-X parameters -> keyword arguments of an `smplx` model, same vertices.

    EasyMocap stores 3 zeros for the root in front of the body pose (poses[3:66] is the body),
    and applies Rh about the ORIGIN, then adds Th; `smplx` rotates about the pelvis joint, so
    transl = Th + R(Rh) J0 - J0 with J0 the pelvis of the shaped body at rest."""
    import cv2
    t = lambda a: torch.tensor(np.asarray(a, np.float32)).view(1, -1)
    betas = t(params.get("shapes", np.zeros((1, 10))))
    rh = np.asarray(params.get("Rh", np.zeros((1, 3))), np.float64).reshape(3)
    with torch.no_grad():
        j0 = model(betas=betas).joints[0, 0].numpy().astype(np.float64)
    R = cv2.Rodrigues(rh)[0]
    th = np.asarray(params.get("Th", np.zeros((1, 3))), np.float64).reshape(3)
    poses = np.asarray(params.get("poses", np.zeros((1, 66))), np.float32).reshape(-1)
    return {"betas": betas, "global_orient": t(rh), "transl": t(th + R @ j0 - j0),
            "body_pose": t(poses[3:66])}


class SMPLXMotion:
    """Motion model: SMPL-X body pose per frame, plus a global rigid transform about the centre
    ("g_rot", "g_trans", the names the tracker's rigid-first fit and hull snap use). Shape,
    offsets and the rest frame's root placement are fixed. init_params() is the rest frame's
    pose, so it gives exactly the template's vertices."""
    kind = "smplx"

    def __init__(self, template: Template, model_dir: str = "models", device="cpu"):
        import smplx                                     # pip install smplx
        from ..track.motion import axis_angle_to_matrix
        self._aa2m = axis_angle_to_matrix
        self.device = device
        self.model = smplx.create(model_dir, model_type="smplx", gender="neutral", use_pca=False,
                                  num_betas=10).to(device)
        d = template.data
        t = lambda k: torch.tensor(np.asarray(d[k], np.float32), device=device).view(1, -1)
        self.betas = t("betas")
        self.orient, self.transl, self.rest_body_pose = t("global_orient"), t("transl"), t("body_pose")
        self.offsets = torch.tensor(d["offsets"], device=device)
        self.rest = torch.tensor(template.verts, device=device, dtype=torch.float32)
        self.centre = self.rest.mean(0)

    def init_params(self) -> dict:
        z = lambda: torch.zeros(3, device=self.device)
        return {"body_pose": self.rest_body_pose[0].clone(), "g_rot": z(), "g_trans": z()}

    def verts(self, p: dict) -> torch.Tensor:
        out = self.model(betas=self.betas, global_orient=self.orient, transl=self.transl,
                         body_pose=p["body_pose"].view(1, -1))
        v = out.vertices[0] + self.offsets
        Rg = self._aa2m(p["g_rot"])
        return (v - self.centre) @ Rg.T + self.centre + p["g_trans"]

    def regulariser(self, p: dict) -> torch.Tensor:
        # keep poses small (a proper pose prior such as VPoser can replace this)
        return 1e-3 * sum((v ** 2).sum() for k, v in p.items() if k.endswith("pose"))


class SMPLXPersonAdapter(TemplateAdapter):
    name = "smplx_person"

    # offset_iters=0: no clothing offsets. They are added in world space after posing, so they do not
    # turn with the limbs and every bent pose fails the tracker's stretch guard (EASYMOCAP_NOTES.md).
    # The bare body still matches the masks at IoU ~0.77 on every frame.
    def __init__(self, easymocap_dir: str, model_dir: str = "models", offset_iters: int = 0):
        self.easymocap_dir, self.model_dir, self.offset_iters = Path(easymocap_dir), model_dir, offset_iters

    def build(self, capture: Capture, obj: int, rest_frame: int) -> Template:
        import smplx
        files = sorted(self.easymocap_dir.glob("*.json"))
        params = load_easymocap_params(files[rest_frame])
        model = smplx.create(self.model_dir, model_type="smplx", gender="neutral", use_pca=False, num_betas=10)
        kw = easymocap_to_smplx(params, model)
        with torch.no_grad():
            out = model(**kw)
        v = out.vertices[0].numpy()
        f = model.faces.astype(np.int64)
        offsets = fit_offsets(v, f, *load_rest_hull_mesh(capture, obj, rest_frame), iters=self.offset_iters)
        return Template(v + offsets, f, motion="smplx", obj=obj, rest_frame=rest_frame, adapter=self.name,
                        data={"offsets": offsets, **{k: x.numpy() for k, x in kw.items()}})


def fit_offsets(v: np.ndarray, f: np.ndarray, hull_v: np.ndarray, hull_f: np.ndarray, iters: int = 200,
                max_offset: float = 0.05) -> np.ndarray:
    """Small per-vertex offsets (clothes, hair) that bring the body towards the hull surface,
    kept smooth with a Laplacian term."""
    from scipy.spatial import cKDTree
    from .base import uniform_laplacian
    L = uniform_laplacian(len(v), f)
    tree = cKDTree(hull_v)
    off = np.zeros_like(v)
    for _ in range(iters):
        cur = v + off
        _, j = tree.query(cur)
        grad = (cur - hull_v[j]) + 0.5 * (L.T @ (L @ off))      # data term + smoothness term
        off -= 0.1 * grad
        n = np.linalg.norm(off, axis=1, keepdims=True)
        off *= np.minimum(1, max_offset / np.maximum(n, 1e-9))
    return off.astype(np.float32)
