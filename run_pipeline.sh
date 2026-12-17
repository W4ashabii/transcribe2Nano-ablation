#!/usr/bin/env bash
# End-to-end chain: (re)cache encoder features -> decoder fine-tune -> FLEURS test eval.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
exec > >(tee -a runs/pipeline.log) 2>&1

echo "=== $(date): cache encoder features ==="
.venv/bin/python cache_encoder.py

echo "=== $(date): cache Nepalivoice encoder features ==="
.venv/bin/python cache_nepalivoice.py

echo "=== $(date): train decoder ==="
.venv/bin/python train_decoder.py

echo "=== $(date): evaluate on FLEURS test ==="
.venv/bin/python eval_asr.py runs/decoder_only

echo "=== $(date): chain finished ==="
