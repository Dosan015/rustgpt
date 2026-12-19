#!/usr/bin/env bash
# The 23M-parameter Kazakh base model (8 layers, D=448, T=512) on the iGPU: train_l8.sh with
# other settings, so the same commands: start | stop | log | status (no install).
# 8000 steps of 8 x 512 tokens ≈ one pass over data/kk/mix/train-130m.txt ≈ 3.5 hours.
set -euo pipefail
case "${1:-run}" in install|uninstall) echo "not supported here: the service belongs to train_l8.sh" >&2; exit 2 ;; esac
export DATA=data/kk/mix/train-130m.txt MODEL=models/kk-25m
export LAYERS=8 EMBD=448 HEADS=7 BLOCK=512 DROPOUT=0 TOKENIZER=unigram PRETOKENIZER=words VOCAB=4096
export SELF="$0"
export BATCH=8 ACCUM=1 STEPS=8000 LR=1.5e-3 MIN_LR=1.5e-4 WARMUP=200 SEED=1
export EVAL_EVERY=500 SAVE_EVERY=100 LOG_EVERY=50 BATTERY_STOP="${BATTERY_STOP:-20}"
exec "$(dirname "${BASH_SOURCE[0]}")/train_l8.sh" "$@"
