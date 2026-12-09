#!/usr/bin/env bash
# Waits for chair_run.sh to finish, then tracks the chair only (two processes: CoTracker, then tracker).
cd ~/multiview4D
until grep -q '^EXIT=' /tmp/mv4d_run.log 2>/dev/null; do sleep 15; done
grep -q '^ALL DONE' /tmp/mv4d_run.log || { echo "templates step failed, chair not tracked"; exit 1; }
set -e
CAP=captures/Date01_Sub01_chairwood_hand
S=/mnt/c/Users/youss/AppData/Local/Temp/claude/s/578920118767/scratchpad
{
  echo "===== tracks2d (chair) ====="
  PYTHONUNBUFFERED=1 .venv/bin/python -W ignore $S/chair_track.py $CAP tracks2d
  PYTHONUNBUFFERED=1 .venv/bin/python -W ignore $S/chair_track.py $CAP track
  echo "CHAIR DONE"
} > /tmp/mv4d_run2.log 2>&1
