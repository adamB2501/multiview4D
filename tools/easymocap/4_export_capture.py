"""Export a MultiView4D capture to EasyMocap's dataset layout (run with the main .venv, from the repo root):

  <out>/images/<cam>/000000.jpg ...   synced frames (the same ones the pipeline used: frames_ud if it exists)
  <out>/intri.yml, <out>/extri.yml    cameras, via the repo's own mv4d.calib.export.write_easymocap

Usage: python easymocap_export.py captures/<seq> <out_dir>
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, ".")
from mv4d.io import Capture  # noqa: E402
from mv4d.calib.export import write_easymocap  # noqa: E402

cap, out = Capture(sys.argv[1]), Path(sys.argv[2])
cams = cap.cameras()
names = cap.camera_names()
assert [c.name for c in cams] == names, ([c.name for c in cams], names)
n = cap.num_frames()
for cam in names:
    d = out / "images" / cam
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        dst = d / f"{i:06d}.jpg"
        if not dst.exists():
            img = cv2.imread(str(cap.frame_path(cam, i)))
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
write_easymocap(cams, out)
print(f"{len(names)} cameras x {n} frames -> {out}  ({cap.frames_dir.name}, {cap.cameras_path.name})")
print("image size", cv2.imread(str(out / "images" / names[0] / "000000.jpg")).shape)
