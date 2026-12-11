#!/usr/bin/env bash
# nsys comparison of rustgpt-gpu and torch.compile on one GPU (forward + backward, sozkz50 shape).
#
#   scripts/profile/run.sh [OUT_DIR]          # default prof/ (git-ignored)
#
# Needs: nsys (`sudo apt install cuda-nsight-systems-13-2`), a venv with torch at $TORCH_VENV
# (default ~/torch-venv), one free GPU. SHAPE can be overridden: BATCH LAYERS EMBD T VOCAB.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-prof}
PY=${TORCH_VENV:-$HOME/torch-venv}/bin/python
read -r B L D T V <<<"${SHAPE:-16 8 576 1024 16384}"
NSYS="nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true"
mkdir -p "$OUT"

cargo build --release -p rust-cuda --example model_bench

# 1. Timings without the profiler (interleaved, best of two each).
for round in 1 2; do
  target/release/examples/model_bench "$B" "$L" "$D" "$T" "$V" bf16 | tee -a "$OUT/timing.txt"
  "$PY" scripts/profile/torch_bench.py --batch "$B" --layers "$L" --embd "$D" --block "$T" --vocab "$V" --mode compile | tee -a "$OUT/timing.txt"
  "$PY" scripts/profile/torch_bench.py --batch "$B" --layers "$L" --embd "$D" --block "$T" --vocab "$V" --mode eager | tee -a "$OUT/timing.txt"
done

# 2. Profiles. model_bench runs 1 warm-up + 10 steps; the warm-up is skipped by the marker.
$NSYS -o "$OUT/rust" target/release/examples/model_bench "$B" "$L" "$D" "$T" "$V" bf16
for mode in compile eager; do
  $NSYS --capture-range=cudaProfilerApi --capture-range-end=stop -o "$OUT/torch_$mode" \
    "$PY" scripts/profile/torch_bench.py --batch "$B" --layers "$L" --embd "$D" --block "$T" --vocab "$V" --mode "$mode"
done
for f in rust torch_compile torch_eager; do
  nsys export --type sqlite --force-overwrite=true -o "$OUT/$f.sqlite" "$OUT/$f.nsys-rep"
done

# 3. What Inductor generated (fused kernels, saved activations).
TORCH_LOGS=output_code,aot_graphs "$PY" scripts/profile/torch_bench.py --batch "$B" --layers "$L" --embd "$D" \
  --block "$T" --vocab "$V" --mode compile --steps 1 --warmup 1 >"$OUT/inductor.txt" 2>&1 || true

python3 scripts/profile/nsys_compare.py "rust=$OUT/rust.sqlite:marker=^embedding\$,skip=1" \
  "compile=$OUT/torch_compile.sqlite:steps=10" "eager=$OUT/torch_eager.sqlite:steps=10" | tee "$OUT/compare.txt"
