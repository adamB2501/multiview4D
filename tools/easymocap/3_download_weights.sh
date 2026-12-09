#!/usr/bin/env bash
# Public detector weights for EasyMocap's yolo-hrnet keypoints (no account needed).
set -e
D=~/multiview4D/third_party/EasyMocap/data/models
mkdir -p "$D"
cd "$D"
if [ ! -s yolov4.weights ]; then
  echo "== yolov4.weights (AlexeyAB/darknet release, ~245 MB)"
  curl -L --retry 5 --retry-delay 5 -sS -o yolov4.weights.part \
    https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.weights
  mv yolov4.weights.part yolov4.weights
fi
if [ ! -s pose_hrnet_w48_384x288.pth ]; then
  echo "== pose_hrnet_w48_384x288.pth (HRNet authors' Google Drive, id from EasyMocap's myhrnet.py)"
  /home/youss/.local/bin/uvx gdown 11ezQ6a_MxIRtj26WqhH3V3-xPI3XqYAw -O pose_hrnet_w48_384x288.pth
fi
ls -la "$D"
sha256sum yolov4.weights pose_hrnet_w48_384x288.pth
