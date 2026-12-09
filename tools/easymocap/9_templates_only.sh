#!/usr/bin/env bash
# Date01_Sub01_chairwood_hand: templates only. Person = EasyMocap SMPL-X (no tracking), chair = rigid template.
set -e
cd ~/multiview4D
SEQ=Date01_Sub01_chairwood_hand
CAP=captures/$SEQ
S=/mnt/c/Users/youss/AppData/Local/Temp/claude/s/578920118767/scratchpad
mkdir -p $CAP
# 1. import, masks, choose_templates, measure only (later stages marked done so run_behave stops there)
[ -f $CAP/progress.json ] || echo '{"done": ["static", "template", "tracks2d", "track", "appearance", "export", "eval"]}' > $CAP/progress.json
export MV4D_HY3D_PYTHON="$PWD/.venv-hy3d/bin/python"
PYTHONUNBUFFERED=1 .venv/bin/python tools/run_behave.py --accept-licence --seq chairwood_hand
echo "===== easymocap ====="
# 2. EasyMocap: export, keypoints, SMPL-X fit
.venv/bin/python $S/easymocap_export.py $CAP $CAP/easymocap
( cd third_party/EasyMocap && ../../.venv-easymocap/bin/python -W ignore apps/preprocess/extract_keypoints.py \
    ~/multiview4D/$CAP/easymocap --mode yolo-hrnet 2>&1 | tr '\r' '\n' | grep -v '^\s*$' | tail -2 )
.venv/bin/python $S/check_annots.py $CAP/easymocap
( cd third_party/EasyMocap && ../../.venv-easymocap/bin/python -W ignore apps/demo/mv1p.py ~/multiview4D/$CAP/easymocap \
    --out ~/multiview4D/$CAP/easymocap/output --annot annots --sub cam_00 cam_01 cam_02 cam_03 \
    --body body25 --model smplx --gender neutral --undis 2>&1 | tr '\r' '\n' | grep -E 'Optimize|Error|Trace' )
echo "===== template ====="
# 3. person -> SMPL-X from EasyMocap, chair -> rigid (as chosen); build both templates
PYTHONUNBUFFERED=1 .venv/bin/python -W ignore $S/chair_templates.py $CAP
echo "ALL DONE"
