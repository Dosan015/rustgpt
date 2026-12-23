#!/usr/bin/env bash
# rust-cuda on a Colab Tesla T4 (sm_75): environment, build, GPU tests and a short f32 training
# run. Run from the repository root (/content/src):  bash scripts/colab_t4.sh
# Every step runs even if an earlier one failed (no `set -e`); a PASS/FAIL table ends the run.
# Logs go to $LOG_DIR (default /content/colab_t4_logs).
#
# The T4 has no cp.async or bf16 tensor cores: rustgpt-gpu chooses f32 there (gemm.cu, unfused
# attention); --precision bf16|fp8 must be refused with "... requires sm_80+ (this GPU: sm_75)".

cd "$(dirname "$0")/.." || exit 1
LOG_DIR=${LOG_DIR:-/content/colab_t4_logs}
OUT=${OUT:-/content/colab_t4_run}
STEPS=${STEPS:-200}
mkdir -p "$LOG_DIR" "$OUT"
# Colab keeps the real libcuda here; NVRTC (libnvrtc.so.13) comes from the CUDA toolkit
export LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

declare -a NAMES RESULTS
step() { # step NAME COMMAND...: runs COMMAND, tees its output to LOG_DIR/NAME.log
    local name=$1; shift
    echo; echo "=== $name: $*"
    local start=$SECONDS
    "$@" 2>&1 | tee "$LOG_DIR/$name.log"
    local rc=${PIPESTATUS[0]}
    NAMES+=("$name"); RESULTS+=("$([ "$rc" = 0 ] && echo PASS || echo "FAIL ($rc)") $((SECONDS - start)) s")
}

# 1. environment
env_info() {
    nvidia-smi
    nvcc --version || echo "(nvcc not on PATH: not needed, kernels are compiled by NVRTC)"
    ldconfig -p | grep -i nvrtc
    cargo --version && rustc --version
}
step env env_info

# 2. build
step build cargo build --release

# 3. GPU tests (sm_80+ tests print why they skip)
step test env RUST_CUDA_REQUIRED=1 cargo test --release -p rust-cuda

# 4. short f32 training run. data/ is not in git: the corpus is the repository's own text
# (SPEC.md, the explainer in Kazakh and English, README.md), about 0.5M characters.
CORPUS="$OUT/corpus.txt"
cat SPEC.md docs/ai/src/kk.md docs/ai/src/en.md README.md > "$CORPUS"
rm -rf "$OUT/smoke"
smoke() {
    ./target/release/rustgpt-gpu train --data "$CORPUS" --cache off --out "$OUT/smoke" \
        --arch llama --layers 4 --heads 4 --embd 256 --block 256 --batch 16 \
        --steps "$STEPS" --warmup 20 --lr 1e-3 --min-lr 1e-4 --dropout 0 \
        --eval-interval 100 --log 20 --save-interval 0 --precision f32
}
# expected on a T4: "device: Tesla T4 (sm_75), precision: f32, GEMM: gemm.cu, attention: unfused ..."
step smoke smoke

# 5. sm_80+ paths must refuse cleanly (this step passes when bf16 is refused)
refuse_bf16() {
    local log
    log=$(./target/release/rustgpt-gpu train --data "$CORPUS" --cache off --out "$OUT/bf16" \
        --arch llama --layers 1 --heads 4 --embd 256 --block 64 --steps 1 --precision bf16 2>&1)
    echo "$log"
    rm -rf "$OUT/bf16"
    grep -q "requires sm_80+ (this GPU: sm_75)" <<< "$log"
}
step refuse-bf16 refuse_bf16

echo; echo "=== summary (logs in $LOG_DIR)"
for i in "${!NAMES[@]}"; do printf '  %-12s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}"; done
grep -h "^device:\|^products:" "$LOG_DIR/smoke.log" 2>/dev/null | sed 's/^/  /'
grep -h "^step" "$LOG_DIR/smoke.log" 2>/dev/null | tail -2 | sed 's/^/  /'
