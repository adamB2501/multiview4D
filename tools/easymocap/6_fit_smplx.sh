#!/usr/bin/env bash
# EasyMocap multi-view, one person, SMPL-X fit from body25 keypoints (YOLO + HRNet).
set -e
D=~/multiview4D/captures/Date01_Sub01_backpack_back/easymocap
cd ~/multiview4D/third_party/EasyMocap
time ../../.venv-easymocap/bin/python -W ignore apps/demo/mv1p.py "$D" --out "$D/output" --annot annots \
    --sub cam_00 cam_01 cam_02 cam_03 --body body25 --model smplx --gender neutral --undis \
    2>&1 | tr '\r' '\n' | grep -v '^\s*$' | tail -25
ls "$D/output"
ls "$D/output/smpl" | wc -l
cat "$D/output/smpl/000000.json" | head -c 1500
