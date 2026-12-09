"""Frame 0: optimise the person like the tracker does, with and without the SMPL-X pose regulariser,
starting from EasyMocap's pose. Which term drags the IoU down? Run from repo root with .venv (GPU)."""
import sys
import numpy as np, torch
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d.template.base import Template
from mv4d.track.tracker import Tracker, TrackConfig

cap = Capture("captures/Date01_Sub01_backpack_back")
tpl = Template.load(cap, 1)

def run(label, **w):
    cfg = TrackConfig()
    for k, v in w.items():
        setattr(cfg.weights, k, v)
    tr = Tracker(cap, tpl, cfg, motion="smplx")
    p0 = tr.motion.init_params()
    print(f"{label:28s} start IoU {np.mean(tr.iou(tr.verts_np(p0), 0)):.3f}", end="  ", flush=True)
    p = tr.fit(p0, 0, None, None, deform=True)
    dp = float((p['body_pose'] - p0['body_pose']).abs().max())
    print(f"after fit {np.mean(tr.iou(tr.verts_np(p), 0)):.3f}   max joint change {np.degrees(dp):.0f} deg", flush=True)

print("weights:", TrackConfig().weights)
run("as is")
run("no pose regulariser", reg=0.0)
run("no 2D tracks", trk=0.0)
run("no depth points", pts=0.0)
run("no photo", photo=0.0)
