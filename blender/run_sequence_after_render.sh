#!/bin/bash
# Wait for run_full_render.sh, then render the tumble sequence. Launch from the project root:
#   setsid nohup bash blender/run_sequence_after_render.sh > data/sequence.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
while pgrep -f "[r]un_full_render.sh" > /dev/null; do sleep 30; done
echo "START $(date -Is)"
.venv/bin/python blender/render_sequence.py
echo "SEQUENCE DONE $(date -Is)"
