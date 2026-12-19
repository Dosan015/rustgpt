#!/usr/bin/env bash
# L8: trains a ~50M Llama on Kazakh text in many sittings. Run it whenever the machine is
# on: it starts the run once, and afterwards always continues it from the last checkpoint
# (train_state.bin is written atomically, so switching off loses at most SAVE_EVERY steps).
#
#   scripts/train_l8.sh            start or continue (in the foreground; Ctrl-C is safe)
#   scripts/train_l8.sh start      the same in the background: the terminal may be closed
#   scripts/train_l8.sh stop       stop a background (or foreground) run; continue later
#   scripts/train_l8.sh log        follow the log (Ctrl-C leaves the log, not the training)
#   scripts/train_l8.sh status     progress, the last log lines, whether it is running
#   scripts/train_l8.sh install    start it automatically at every login (systemd --user)
#   scripts/train_l8.sh uninstall  stop starting it automatically
#
# BACKEND=vk (default) trains on the laptop's GPU with rustgpt-vk (≈ 5× the CPU), BACKEND=cpu
# with rustgpt. Both read and write the same checkpoint, so a run can switch between them.
#
# Settings below can be overridden from the environment (e.g. MODEL=... STEPS=...). The
# schedule (STEPS, LR, BATCH, ACCUM, ...) is fixed when the run starts: changing it later has
# no effect, since a resumed run uses the settings saved in train_state.bin.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATA="${DATA:-data/kazakh_full.txt}"
MODEL="${MODEL:-models/l8-llama-50m}"
LOG="${LOG:-$MODEL.log}"
THREADS="${THREADS:-2}"
BACKEND="${BACKEND:-vk}"

# model: 12 layers, D=512, 8 heads, T=512, 8K BPE ≈ 46M parameters (SPEC «L8 сынағы»)
LAYERS="${LAYERS:-12}"
EMBD="${EMBD:-512}"
HEADS="${HEADS:-8}"
BLOCK="${BLOCK:-512}"
VOCAB="${VOCAB:-8192}"
TOKENIZER="${TOKENIZER:-bpe}"
PRETOKENIZER="${PRETOKENIZER:-space}"   # words needs TOKENIZER=byte-bpe or unigram
DROPOUT="${DROPOUT:-0.1}"
# one step = BATCH × ACCUM sequences = 8192 tokens; ≈ 2700 steps per epoch of ≈ 22M tokens,
# 10800 steps ≈ 4 epochs ≈ 110 hours at ≈ 215 tokens/s on the CPU, ≈ 23 hours at ≈ 1100 on the iGPU
BATCH="${BATCH:-2}"
ACCUM="${ACCUM:-8}"
STEPS="${STEPS:-10800}"
LR="${LR:-6e-4}"
MIN_LR="${MIN_LR:-6e-5}"
WARMUP="${WARMUP:-200}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SAVE_EVERY="${SAVE_EVERY:-25}"   # ≈ 15 minutes
LOG_EVERY="${LOG_EVERY:-5}"
SEED="${SEED:-1}"
BATTERY_STOP="${BATTERY_STOP:-0}"   # vk: stop cleanly when the battery discharges to this percentage (0 = off)

case "$BACKEND" in
    vk) BIN="$ROOT/target/release/rustgpt-vk"; CRATE=rust-vulkan ;;
    cpu) BIN="$ROOT/target/release/rustgpt"; CRATE=rust-gpt ;;
    *) echo "BACKEND must be vk or cpu, got $BACKEND" >&2; exit 2 ;;
esac
LOCK="$MODEL.lock"
UNIT="rustgpt-l8.service"
UNIT_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$UNIT"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
say() { echo "[$(stamp)] $*" | tee -a "$LOG"; }

status() {
    if [[ -f "$MODEL/train_state.bin" ]]; then
        echo "run in progress: $MODEL"
    elif [[ -f "$MODEL/weights.bin" ]]; then
        echo "run finished: $MODEL"
    else
        echo "not started: $MODEL"
    fi
    if running; then echo "training is running now"; else echo "training is not running"; fi
    if [[ -f "$LOG" ]]; then
        local last
        last=$(grep -E '^step ' "$LOG" | tail -1 || true)
        [[ -n "$last" ]] && awk -v s="$STEPS" '{printf "last step %d of %d (%.1f%%)\n", $2, s, 100 * ($2 + 1) / s}' <<<"$last"
        echo "--- last lines of $LOG"
        tail -n 8 "$LOG"
        echo "--- validation"
        grep -E '^step .* val ' "$LOG" | tail -n 5 | awk '{print $1, $2, "val", $6}'
    fi
}

install() {
    mkdir -p "$(dirname "$UNIT_FILE")"
    cat >"$UNIT_FILE" <<EOF
[Unit]
Description=RustGPT L8: continue training the Kazakh Llama

[Service]
Type=simple
WorkingDirectory=$ROOT
ExecStart=$ROOT/scripts/train_l8.sh
Nice=10
# a checkpoint is atomic: a stop (shutdown, systemctl --user stop) loses at most SAVE_EVERY steps
KillSignal=SIGTERM
TimeoutStopSec=10
Restart=on-failure
RestartSec=60

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable "$UNIT"
    echo "installed $UNIT_FILE: training starts at every login."
    echo "start now:   systemctl --user start $UNIT"
    echo "stop now:    systemctl --user stop $UNIT"
    echo "to start at boot without logging in: loginctl enable-linger $USER"
}

running() { [[ -f "$LOCK" ]] && ! flock -n "$LOCK" true; }

start() {
    if running; then echo "training is already running"; exit 0; fi
    mkdir -p "$(dirname "$MODEL")"
    # setsid + nohup: the run survives closing the terminal; its output goes to $LOG
    setsid nohup "$ROOT/scripts/train_l8.sh" run >/dev/null 2>&1 < /dev/null &
    sleep 2
    if running; then
        echo "training runs in the background. Follow: ${SELF:-$0} log   Stop: ${SELF:-$0} stop"
    else
        echo "training did not start; see $LOG"; tail -n 5 "$LOG" 2>/dev/null; exit 1
    fi
}

stop() {
    if ! running; then echo "training is not running"; exit 0; fi
    # rustgpt-vk checks STOP after every step: it saves the state and exits (nothing lost)
    if [[ "$BACKEND" == vk && -d "$MODEL" ]]; then
        touch "$MODEL/STOP"
        for _ in $(seq 60); do running || break; sleep 1; done
        if ! running; then rm -f "$MODEL/STOP"; echo "stopped. Continue with: ${SELF:-$0} start"; return; fi
        rm -f "$MODEL/STOP"
    fi
    # otherwise (rustgpt, which has no STOP file) stop the process that holds the lock
    local pids
    pids=$(fuser "$LOCK" 2>/dev/null || true)
    kill -TERM $pids 2>/dev/null || true
    for _ in $(seq 20); do running || break; sleep 0.5; done
    if running; then echo "still running (pids $pids)"; exit 1; fi
    echo "stopped. Continue with: ${SELF:-$0} start"
}

uninstall() {
    systemctl --user disable --now "$UNIT" 2>/dev/null || true
    rm -f "$UNIT_FILE"
    systemctl --user daemon-reload
    echo "removed $UNIT (the model and its checkpoint are kept)"
}

# asks for a clean stop (the STOP file) when a discharging battery reaches BATTERY_STOP percent
battery_guard() {
    local b
    while sleep 30; do
        for b in /sys/class/power_supply/BAT* /sys/class/power_supply/BMBT; do
            [[ -r "$b/capacity" && "$(cat "$b/status")" == Discharging ]] || continue
            if [[ "$(cat "$b/capacity")" -le "$BATTERY_STOP" && -d "$MODEL" ]]; then
                say "battery at $(cat "$b/capacity")%: stopping; plug in and continue with start"
                touch "$MODEL/STOP"
                return
            fi
        done
    done
}

run() {
    mkdir -p "$(dirname "$MODEL")"
    exec 9>"$LOCK"
    if ! flock -n 9; then
        echo "training is already running ($LOCK)"
        exit 0
    fi
    if [[ -f "$MODEL/weights.bin" && ! -f "$MODEL/train_state.bin" ]]; then
        say "the run is finished: $MODEL (nothing to do)"
        exit 0
    fi
    [[ -f "$DATA" ]] || { say "corpus $DATA not found"; exit 1; }
    # no external crates: the build works offline; it is a no-op when nothing changed
    cargo build --offline --release -q -p "$CRATE" --bin "$(basename "$BIN")"
    rm -f "$MODEL/STOP"   # a stale request from an earlier stop would end the run at once

    local args
    if [[ -f "$MODEL/train_state.bin" ]]; then
        say "continuing $MODEL ($BACKEND)"
        args=(train --resume "$MODEL" --data "$DATA" --log "$LOG_EVERY")
    else
        say "starting $MODEL ($BACKEND): $LAYERS layers, D=$EMBD, T=$BLOCK, vocab $VOCAB, $STEPS steps of $BATCH x $ACCUM sequences"
        args=(train --data "$DATA" --out "$MODEL" --arch llama --tokenizer "$TOKENIZER" --vocab-size "$VOCAB"
            --layers "$LAYERS" --embd "$EMBD" --heads "$HEADS" --block "$BLOCK" --dropout "$DROPOUT"
            --batch "$BATCH" --grad-accum "$ACCUM" --steps "$STEPS" --lr "$LR" --min-lr "$MIN_LR"
            --warmup "$WARMUP" --eval-interval "$EVAL_EVERY" --save-interval "$SAVE_EVERY"
            --log "$LOG_EVERY" --seed "$SEED")
        [[ "$PRETOKENIZER" == space ]] || args+=(--pretokenizer "$PRETOKENIZER")
    fi
    local code=0
    [[ "$BACKEND" == cpu ]] && args+=(--threads "$THREADS")
    local guard=""
    if [[ "$BACKEND" == vk && "$BATTERY_STOP" -gt 0 ]]; then battery_guard 9>&- & guard=$!; fi
    "$BIN" "${args[@]}" 2>&1 | tee -a "$LOG" || code=$?
    [[ -z "$guard" ]] || kill "$guard" 2>/dev/null || true
    say "$(basename "$BIN") stopped (exit code $code)"
    exit "$code"
}

case "${1:-run}" in
    run) run ;;
    start) start ;;
    stop) stop ;;
    log) touch "$LOG"; tail -n 20 -f "$LOG" ;;
    status) status ;;
    install) install ;;
    uninstall) uninstall ;;
    *) echo "usage: $0 [run|start|stop|log|status|install|uninstall]" >&2; exit 2 ;;
esac
