#!/usr/bin/env bash
# P0-5 A/B (SPEC §5h): does SFT replay keep kk-25m's base knowledge? Four SFT runs of models/kk-25m
# on data/kk/chat/chat-train.jsonl on the iGPU (rustgpt-vk), replay 0 and 0.25 of
# data/kk/mix/train-130m.txt (the base corpus), seeds 1 and 2, in the order r0-s1, r25-s1, r0-s2,
# r25-s2 (so a first comparison exists after two runs). Each run is kk-25m-chat's recipe
# (5000 steps, B8, lr 5e-4 → 5e-5, warm-up 100) and takes ≈ 2.2 h.
#
#   scripts/replay_ab.sh start    run (or continue) the runs in the background; Ctrl-C-safe, resumable
#   scripts/replay_ab.sh stop     clean stop (the STOP file); `start` continues from the last save
#   scripts/replay_ab.sh status   which runs are done, the last log lines
#   scripts/replay_ab.sh log      follow the current log
#   scripts/replay_ab.sh eval     score the finished runs (held-out nats/char + chat_gain) → models/replay-ab/results.txt
#
# BATTERY_STOP=N (default 15) stops cleanly when a discharging battery reaches N percent (0 = off).
# BACKEND=gpu trains with rustgpt-gpu (CUDA: Colab T4, Brev) instead of rustgpt-vk, e.g. on the VM:
#   scripts/t4.sh bg replayab 'BACKEND=gpu DIR=$OUT BASE=/content/models/kk-25m CHAT=/content/data/chat-train.jsonl
#       REPLAY=/content/data/train-130m.txt bash scripts/replay_ab.sh run'
# (`run` is the foreground form of `start`). AB_RUNS="r25-s1" STEPS=200 makes a short trial.
# All four runs must use one device kind: the comparison is between them.
set -euo pipefail
# the whole body is read before it runs: editing this file during a run cannot break it
{
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE="${BASE:-models/kk-25m}"
CHAT="${CHAT:-data/kk/chat/chat-train.jsonl}"
VAL="${VAL:-data/kk/chat/chat-val.jsonl}"
REPLAY="${REPLAY:-data/kk/mix/train-130m.txt}"
DIR="${DIR:-models/replay-ab}"
STEPS="${STEPS:-5000}"
BATTERY_STOP="${BATTERY_STOP:-15}"
read -r -a RUNS <<< "${AB_RUNS:-r0-s1 r25-s1 r0-s2 r25-s2}"
BACKEND="${BACKEND:-vk}"
case "$BACKEND" in
    vk) BIN="$ROOT/target/release/rustgpt-vk"; CRATE=rust-vulkan ;;
    gpu) BIN="$ROOT/target/release/rustgpt-gpu"; CRATE=rust-cuda ;;
    *) echo "BACKEND must be vk or gpu, got $BACKEND" >&2; exit 2 ;;
esac
LOCK="$DIR/.lock"
RESULTS="$DIR/results.txt"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$DIR/ab.log"; }
# finished: weights without a resumable state, or a log that ends the run (a pulled copy can keep a stale
# mid-run train_state.bin, since the sync never deletes)
done_run() { [[ -f "$DIR/$1/weights.bin" ]] && { [[ ! -f "$DIR/$1/train_state.bin" ]] || grep -q '^done in' "$DIR/$1.log" 2>/dev/null; }; }
current() { local r; for r in "${RUNS[@]}"; do done_run "$r" || { echo "$r"; return; }; done; }

battery_guard() {
    local b model="$1"
    while sleep 30; do
        for b in /sys/class/power_supply/BAT*; do
            [[ -r "$b/capacity" && "$(cat "$b/status")" == Discharging ]] || continue
            if [[ "$(cat "$b/capacity")" -le "$BATTERY_STOP" && -d "$model" ]]; then
                say "battery at $(cat "$b/capacity")%: stopping; plug in and run start again"
                touch "$model/STOP"
                return
            fi
        done
    done
}

run_all() {
    mkdir -p "$DIR"
    exec 9>"$LOCK"
    flock -n 9 || { echo "already running ($LOCK)"; exit 0; }
    cargo build --offline --release -q -p "$CRATE" --bin "$(basename "$BIN")"
    local r
    for r in "${RUNS[@]}"; do
        done_run "$r" && continue
        local model="$DIR/$r" ratio="${r%%-*}" seed="${r##*-s}" args code=0 guard=""
        rm -f "$model/STOP"
        local replay=()
        [[ "$ratio" == r0 ]] || replay=(--replay "$REPLAY" --replay-ratio "0.${ratio#r}")
        if [[ -f "$model/train_state.bin" ]]; then
            say "continuing $r"
            args=(sft --resume "$model" --data "$CHAT" --log 50 "${replay[@]}")
        else
            say "starting $r: replay ${replay[*]:-none}, seed $seed, $STEPS steps"
            args=(sft --model "$BASE" --data "$CHAT" --out "$model" --steps "$STEPS" --batch 8 --lr 5e-4
                --min-lr 5e-5 --warmup 100 --seed "$seed" --save-interval "${SAVE_EVERY:-250}" --log 50 "${replay[@]}")
        fi
        if [[ "$BATTERY_STOP" -gt 0 ]]; then battery_guard "$model" 9>&- & guard=$!; fi
        "$BIN" "${args[@]}" >> "$DIR/$r.log" 2>&1 || code=$?
        [[ -z "$guard" ]] || kill "$guard" 2>/dev/null || true
        say "$r stopped (exit code $code)"
        [[ "$code" == 0 ]] || exit "$code"
        done_run "$r" || exit 0   # STOP: leave the rest for the next start
    done
    say "all runs finished"
}

score() {
    cargo build --offline --release -q -p rust-gpt --bin rustgpt --example chat_gain
    local models=("$BASE") r f
    for r in "${RUNS[@]}"; do done_run "$r" && models+=("$DIR/$r"); done
    {
        echo "== $(date '+%F %T') held-out nats/char (rustgpt eval --text)"
        for m in "${models[@]}"; do
            for f in data/kk/eval/wiki-unseen-v3.txt data/kk/eval/wiki-tail-v3.txt data/kk/eval/web-unseen-v3.txt; do
                echo "-- $m $f"
                ./target/release/rustgpt eval --model "$m" --text "$f" 2>&1 | tail -n 3
            done
        done
        echo "== chat_gain --all $VAL 400"
        ./target/release/examples/chat_gain --all "$VAL" 400 "${models[@]:1}" 2>&1
    } | tee -a "$RESULTS"
}

case "${1:-}" in
    start) mkdir -p "$DIR"; nohup "$0" run >/dev/null 2>&1 & echo "started (log: $DIR/ab.log, runs: $DIR/<run>.log)" ;;
    run) run_all ;;
    stop) r="$(current)"; [[ -n "$r" ]] && { mkdir -p "$DIR/$r"; touch "$DIR/$r/STOP"; echo "STOP → $DIR/$r"; } ;;
    status) for r in "${RUNS[@]}"; do if done_run "$r"; then echo "$r done"; elif [[ -f "$DIR/$r.log" ]]; then echo "$r: $(grep '^step' "$DIR/$r.log" | tail -n 1)"; else echo "$r waiting"; fi; done
            flock -n "$LOCK" true 2>/dev/null && echo "not running" || echo "running" ;;
    log) r="$(current)"; tail -f "$DIR/${r:-r25-s2}.log" ;;
    eval) score ;;
    *) sed -n '2,15p' "$0"; exit 2 ;;
esac
exit
}
