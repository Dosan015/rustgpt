#!/bin/sh
# bf16 tuning: rustgpt bf16 and PyTorch variants interleaved, ROUNDS rounds, free clocks.
cd "$(dirname "$0")"
PY=$HOME/torch-bench/venv/bin/python
CUR=./rust-step/target/release/rust-step
mkdir -p results
for r in $(seq 1 "${ROUNDS:-2}"); do
  for c in cur-bf16 c c+fused pure c+max cur-bf16 pure+fused c+fused+max pure+fused+max; do
    case $c in
      cur-*) out=$($CUR bench bf16 100 20) ;;
      *) out=$($PY bench.py bench "$c" 100 20 2>/dev/null) ;;
    esac
    echo "round=$r config=$c $(echo "$out" | grep RESULT)" | tee -a results/bench_bf16.txt
  done
done
