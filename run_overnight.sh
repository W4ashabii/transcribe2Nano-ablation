#!/usr/bin/env bash
# Overnight ablation chain: waits for the running pipeline, then runs
#   whisper baseline -> projector+decoder -> mel cache -> all components (full FT)
# Each step is logged; a failure does not stop the following steps.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs

while pgrep -f "run_pipeline.sh" >/dev/null; do sleep 60; done

{
  echo "=== $(date): whisper baseline ==="
  .venv/bin/python whisper_baseline.py

  echo "=== $(date): ablation A: projector + decoder ==="
  RUN_DIR=runs/proj_decoder TRAIN_PROJECTOR=1 EPOCHS=8 PATIENCE=2 .venv/bin/python train_decoder.py
  .venv/bin/python eval_asr.py runs/proj_decoder

  echo "=== $(date): cache mel features ==="
  .venv/bin/python cache_mel.py

  echo "=== $(date): ablation B: all components (full FT) ==="
  .venv/bin/python train_encoder.py
  .venv/bin/python eval_asr.py runs/all_components

  echo "=== $(date): overnight chain finished ==="
} > runs/overnight.log 2>&1
