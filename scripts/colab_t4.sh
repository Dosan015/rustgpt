#!/usr/bin/env bash
# rust-cuda on a Colab Tesla T4 (sm_75): environment, build, GPU tests and a short f32 training
# run. Run from the repository root (/content/src):  bash scripts/colab_t4.sh
# Every step runs even if an earlier one failed (no `set -e`); a PASS/FAIL table ends the run.
# Logs go to $LOG_DIR (default /content/colab_t4_logs); the whole run is also written to
# colab_t4.log there and, when Google Drive is mounted, to $DRIVE_LOG
# (default /content/drive/MyDrive/rustgpt-checkpoint/colab_t4.log).
#
# The T4 has no cp.async or bf16 tensor cores: rustgpt-gpu chooses f32 there (gemm.cu, unfused
# attention); --precision bf16|fp8 must be refused with "... requires sm_80+ (this GPU: sm_75)".

cd "$(dirname "$0")/.." || exit 1
LOG_DIR=${LOG_DIR:-/content/colab_t4_logs}
OUT=${OUT:-/content/colab_t4_run}
STEPS=${STEPS:-200}
mkdir -p "$LOG_DIR" "$OUT"
# the whole run (every step and the summary) into one log, and a copy on Drive if it is mounted
DRIVE_LOG=${DRIVE_LOG:-/content/drive/MyDrive/rustgpt-checkpoint/colab_t4.log}
LOGS=("$LOG_DIR/colab_t4.log")
if [ -d /content/drive/MyDrive ] && mkdir -p "$(dirname "$DRIVE_LOG")"; then
    LOGS+=("$DRIVE_LOG")
else
    echo "(Google Drive is not mounted: the log stays in $LOG_DIR)"
fi
exec > >(tee "${LOGS[@]}") 2>&1
TEE_PID=$!
echo "colab_t4.sh $(date -u '+%Y-%m-%d %H:%M:%S UTC'), commit $(git rev-parse --short HEAD 2>/dev/null || echo '?'), logs: ${LOGS[*]}"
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

# 3. GPU tests. --no-fail-fast: a failing test file does not keep the others from running.
# --show-output prints what passing tests wrote, so the tests that skipped (sm_80+/sm_89+
# kernels, a second GPU) can be counted by their "skipped ..." line.
step test env RUST_CUDA_REQUIRED=1 cargo test --release -p rust-cuda --no-fail-fast -- --show-output

# passed / failed / skipped per test file, from the test log. "skipped" = passing tests that
# printed a "skipped" line (the whole test, or some of its cases, did not run on this GPU).
test_summary() {
    python3 - "$LOG_DIR/test.log" <<'PY'
import re, sys
files, cur, section, block = [], None, None, None
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    m = re.match(r"\s*(Running|Doc-tests) (?:unittests )?(\S+)", line)
    if m:
        name = m.group(2)
        name = "doc-tests" if m.group(1) == "Doc-tests" else re.sub(r"^(tests|src)/", "", name)
        cur = {"name": name, "result": None, "skipped": set(), "reasons": set()}
        files.append(cur); section = block = None
        continue
    if cur is None:
        continue
    if line in ("successes:", "failures:"):
        section, block = line[:-1], None
        continue
    m = re.match(r"---- (\S+) stdout ----", line)
    if m:
        block = m.group(1)
        continue
    if section == "successes" and block and line.startswith("skipped"):
        cur["skipped"].add(block)
        cur["reasons"].add(re.sub(r"^skipped( on [^:]*)?: ", "", line))
    m = re.match(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", line)
    if m:
        cur["result"] = tuple(int(x) for x in m.groups())
print(f"  {'test file':<28} {'passed':>6} {'failed':>6} {'skipped':>7} {'ignored':>7}")
total = [0, 0, 0, 0]
for f in files:
    if f["result"] is None:
        print(f"  {f['name']:<28} did not finish (build error or crash: see test.log)")
        continue
    passed, failed, ignored = f["result"]
    skipped = len(f["skipped"])
    row = [passed - skipped, failed, skipped, ignored]
    total = [a + b for a, b in zip(total, row)]
    print(f"  {f['name']:<28} {row[0]:>6} {row[1]:>6} {row[2]:>7} {row[3]:>7}")
    for r in sorted(f["reasons"]):
        print(f"      skipped: {r}")
print(f"  {'total':<28} {total[0]:>6} {total[1]:>6} {total[2]:>7} {total[3]:>7}")
PY
}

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

# 6. a clean stop and --resume through the command line: a run of $SR_STEPS steps gets a STOP
# file once step $SR_STOP has been logged (it stops after the step it is in then), is resumed,
# and its weights.bin must equal, byte for byte, those of the same run without a stop
SR_STEPS=${SR_STEPS:-100}
SR_STOP=${SR_STOP:-50}
stop_resume() {
    local flags=(--data "$CORPUS" --cache off --arch llama --layers 2 --heads 4 --embd 256
        --block 128 --batch 8 --steps "$SR_STEPS" --warmup 10 --lr 1e-3 --min-lr 1e-4
        --dropout 0.1 --eval-interval 25 --log 1 --save-interval 0 --precision f32)
    local full="$OUT/sr-full" part="$OUT/sr-part" log="$OUT/sr-part.log"
    rm -rf "$full" "$part"
    ./target/release/rustgpt-gpu train "${flags[@]}" --out "$full" > "$OUT/sr-full.log" 2>&1 \
        || { cat "$OUT/sr-full.log"; echo "the run without a stop failed"; return 1; }
    tail -2 "$OUT/sr-full.log"
    mkdir -p "$part"
    ./target/release/rustgpt-gpu train "${flags[@]}" --out "$part" > "$log" 2>&1 &
    local pid=$!
    # step numbers start at 0: "step  49" means 50 steps are done
    until grep -qE "^step +$((SR_STOP - 1)) " "$log" 2>/dev/null || ! kill -0 "$pid" 2>/dev/null; do sleep 0.02; done
    touch "$part/STOP"
    wait "$pid" || { cat "$log"; echo "the stopped run failed"; return 1; }
    grep "^STOP" "$log" || { tail -3 "$log"; echo "the run ended before STOP took effect (lower SR_STOP or raise SR_STEPS)"; return 1; }
    [ -f "$part/train_state.bin" ] || { echo "no train_state.bin after STOP"; return 1; }
    ./target/release/rustgpt-gpu train --resume "$part" --data "$CORPUS" --cache off --log 25 --precision f32 \
        || { echo "--resume failed"; return 1; }
    for f in weights.bin config.json vocab.json; do
        cmp "$full/$f" "$part/$f" || { echo "$f differs: the resumed run is not bit-identical"; return 1; }
    done
    echo "stopped and resumed run: weights.bin, config.json, vocab.json equal the uninterrupted run's"
}
step stop-resume stop_resume

echo; echo "=== summary (logs in $LOG_DIR)"
for i in "${!NAMES[@]}"; do printf '  %-12s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}"; done
grep -h "^device:\|^products:" "$LOG_DIR/smoke.log" 2>/dev/null | sed 's/^/  /'
grep -h "^step" "$LOG_DIR/smoke.log" 2>/dev/null | tail -2 | sed 's/^/  /'
grep -h "^STOP" "$LOG_DIR/stop-resume.log" 2>/dev/null | sed 's/^/  /'
echo; echo "=== tests per file (RUST_CUDA_REQUIRED=1, $LOG_DIR/test.log)"
test_summary
[ "${#LOGS[@]}" -gt 1 ] && echo && echo "log copied to $DRIVE_LOG"
# let tee write the last lines before the script ends
exec >&- 2>&-
wait "$TEE_PID" 2>/dev/null
