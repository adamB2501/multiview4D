#!/usr/bin/env bash
# Run 5: person (bare SMPL-X) tracked WITHOUT the depth-points term (pts=0); backpack with default weights.
# Then appearance, export, eval via run_behave (fresh process, track marked done).
set -e
cd ~/multiview4D
CAP=captures/Date01_Sub01_backpack_back
for s in track appearance export eval; do
  [ -d "$CAP/$s" ] && mv "$CAP/$s" "$CAP/${s}_stopped_$(date +%H%M%S)" || true
done
echo "== run 5 (person bare SMPL-X, pts=0 for the person) starts $(date) ==" >> "$CAP/run_log.txt"
PYTHONUNBUFFERED=1 .venv/bin/python -W ignore - <<'EOF'
import json, sys
sys.path.insert(0, ".")
from mv4d.io import Capture
from mv4d import pipeline as P
from mv4d.track.energy import Weights
cap = Capture("captures/Date01_Sub01_backpack_back")
print("===== track =====", flush=True)
r1 = P.stage_track(cap, only=[1], weights=Weights(pts=0.0))   # person: no depth-points term
print(f"object 1: mean IoU {r1[1]['mean_iou']:.3f}, min {r1[1]['min_iou']:.3f}", flush=True)
r2 = P.stage_track(cap, only=[2])                             # backpack: unchanged
print(f"object 2: mean IoU {r2[2]['mean_iou']:.3f}, min {r2[2]['min_iou']:.3f}", flush=True)
p = cap.root / "progress.json" if hasattr(cap, "root") else None
EOF
.venv/bin/python - "$CAP/progress.json" <<'EOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d["done"] = [s for s in d["done"] if s not in ("track", "appearance", "export", "eval")] + ["track"]
json.dump(d, open(p, "w"), indent=2)
print("done:", d["done"])
EOF
export MV4D_HY3D_PYTHON="$PWD/.venv-hy3d/bin/python"
PYTHONUNBUFFERED=1 .venv/bin/python tools/run_behave.py --accept-licence
