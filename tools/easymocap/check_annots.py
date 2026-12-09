"""Per camera: frames with a person, people per frame, mean keypoint confidence."""
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]) / "annots"
for cam in sorted(root.iterdir()):
    files = sorted(cam.glob("*.json"))
    found, multi, conf = 0, 0, []
    for f in files:
        people = json.loads(f.read_text()).get("annots", [])
        if people:
            found += 1
            multi += len(people) > 1
            k = np.asarray(people[0]["keypoints"])
            conf.append(k[:, 2].mean())
    print(f"{cam.name}: {len(files)} files, person in {found}, >1 person in {multi}, "
          f"mean confidence {np.mean(conf):.2f}, joints {k.shape[0]}")
