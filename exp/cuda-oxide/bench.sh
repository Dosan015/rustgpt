#!/usr/bin/env bash
# Runs the matmul benchmarks one after another on GPU 0 and writes $OUT/*.tsv
# (default results/latest). Needs the setup from setup-oxide.sh.
#   bash exp/cuda-oxide/bench.sh [N ...]          OUT=results/run3 bash exp/cuda-oxide/bench.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
SIZES=${*:-256 512 1024 2048 4096 8192}
OUT=$(realpath -m "${OUT:-results/latest}")
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv > "$OUT/gpu.csv"
nvidia-smi --query-compute-apps=pid,name --format=csv,noheader > "$OUT/other-gpu-processes.txt"
(cd oxide-matmul && cargo oxide build --arch sm_89 >/dev/null && ./target/release/oxide-matmul check > "$OUT/check.tsv" && ./target/release/oxide-matmul bench $SIZES > "$OUT/oxide.tsv")
(cd current-bench && cargo build --release -q && ./target/release/current-bench $SIZES > "$OUT/current.tsv" 2> "$OUT/current-check.txt")
(cd cublas-bench && nvcc -O3 -arch=sm_89 -o sgemm_bench sgemm_bench.cu -lcublas && ./sgemm_bench $SIZES > "$OUT/cublas.tsv" 2> "$OUT/cublas-check.txt")
cat "$OUT/oxide.tsv" "$OUT/current.tsv" "$OUT/cublas.tsv"
# Optional: the oxide kernels without slice bounds checks (cuda-oxide --unchecked-indexing).
if [ "${UNCHECKED:-0}" = 1 ]; then
  (cd oxide-matmul && cargo oxide build --arch sm_89 --unchecked-indexing >/dev/null && ./target/release/oxide-matmul check >/dev/null \
    && ./target/release/oxide-matmul bench $SIZES | sed 's/^oxide-/unchecked-/' > "$OUT/oxide-unchecked.tsv" && cargo oxide build --arch sm_89 >/dev/null)
  cat "$OUT/oxide-unchecked.tsv"
fi
