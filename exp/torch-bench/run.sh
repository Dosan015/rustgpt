#!/bin/sh
# Interleaved: every configuration once per round, ROUNDS rounds; free clocks.
# Output: results/bench.txt (RESULT lines tagged with the round and the configuration).
cd "$(dirname "$0")"
PY=$HOME/torch-bench/venv/bin/python
CUR=./rust-step/target/release/rust-step
MAIN=$HOME/rustgpt-main/exp/torch-bench/rust-step/target/release/rust-step
mkdir -p results
for r in $(seq 1 "${ROUNDS:-2}"); do
  for c in main-f32 cur-f32 torch-a torch-b main-bf16 cur-bf16 torch-c; do
    case $c in
      main-*) out=$($MAIN bench ${c#main-} 100 20) ;;
      cur-*) out=$($CUR bench ${c#cur-} 100 20) ;;
      torch-*) out=$($PY bench.py bench ${c#torch-} 100 20 2>/dev/null) ;;
    esac
    echo "round=$r config=$c $(echo "$out" | grep RESULT)" | tee -a results/bench.txt
  done
done
