#!/bin/bash
# Render the full dataset. Safe to rerun: existing images are skipped.
# Launch from the project root so it survives the session:
#   setsid nohup bash blender/run_full_render.sh > data/render.log 2>&1 < /dev/null &
set -e
cd "$(dirname "$0")/.."
echo "START $(date -Is)"
.venv/bin/python blender/render_dataset.py --split train --count 5000 --engine cycles
echo "TRAIN DONE $(date -Is)"
.venv/bin/python blender/render_dataset.py --split val --count 1000 --engine cycles
echo "ALL DONE $(date -Is)"
