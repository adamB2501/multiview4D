#!/usr/bin/env bash
# 2D keypoints (YOLOv4 + HRNet-w48, body25) for every camera image.
set -e
cd ~/multiview4D/third_party/EasyMocap
../../.venv-easymocap/bin/python -W ignore apps/preprocess/extract_keypoints.py \
    ~/multiview4D/captures/Date01_Sub01_backpack_back/easymocap --mode yolo-hrnet
