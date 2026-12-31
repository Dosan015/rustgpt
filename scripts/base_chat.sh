#!/usr/bin/env bash
# Chat SFT of the scaling study's best base (SPEC §5f «Масштаб заңы»: 9.9M, 8 epochs, dropout 0.1) for 5000 and 10000 steps,
# with --replay of the base corpus, then: chat_gain on held-out conversations, base forgetting (wiki/web nats/char) and
# sample replies. On the T4 VM (cwd /content/src):
#   scripts/t4.sh bg basechat 'DIR=$OUT BASE=/content/runs/dropout/out/do-S4-e8-p0.1 CHAT=/content/data/chat-train.jsonl
#       VAL=/content/data/chat-val.jsonl REPLAY=/content/data/train-40m.txt WIKI=/content/data/val.txt WEB=/content/data/web-val.txt
#       bash scripts/base_chat.sh'
# STEPS="5000 10000" by default; a finished run (weights.bin and "done in" in its log) is skipped.
set -euo pipefail
{
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${DIR:?}" "${BASE:?}" "${CHAT:?}" "${VAL:?}" "${REPLAY:?}" "${WIKI:?}" "${WEB:?}"
BIN="$ROOT/target/release/rustgpt-gpu"
CPU="$ROOT/target/release/rustgpt"
read -r -a STEPS <<< "${STEPS:-5000 10000}"
mkdir -p "$DIR"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$DIR/basechat.log"; }
nats() { "$BIN" eval --model "$1" --text "$2" 2>&1 < /dev/null | grep -o '[0-9.]* nats/char' | tail -n 1 | cut -d' ' -f1; }

models=()
for s in "${STEPS[@]}"; do
    m="$DIR/chat-$s"
    models+=("$m")
    if [[ -f "$m/weights.bin" ]] && grep -q '^done in' "$m.log" 2>/dev/null; then say "chat-$s done before"; continue; fi
    say "start chat-$s"
    "$BIN" sft --model "$BASE" --data "$CHAT" --out "$m" --steps "$s" --batch 16 --lr 5e-4 --min-lr 5e-5 --warmup 100 --seed 1 \
        --log 100 --save-interval 0 --replay "$REPLAY" --replay-ratio 0.25 --precision f32 > "$m.log" 2>&1 < /dev/null
    say "chat-$s: $(grep '^done in' "$m.log")"
done

cargo build --release -q -p rust-gpt --example chat_gain
{
    echo "== base forgetting (nats/char): model wiki web"
    for m in "$BASE" "${models[@]}"; do echo "$m $(nats "$m" "$WIKI") $(nats "$m" "$WEB")"; done
    echo "== chat_gain --all $VAL 400"
    ./target/release/examples/chat_gain --all "$VAL" 400 "${models[@]}" 2>&1
    for m in "${models[@]}"; do
        echo "== replies: $m (temperature 0.7, top-p 0.9, seed 1)"
        printf '%s\n' "Сәлем! Қалың қалай?" "Қазақстанның астанасы қай қала?" "Абай Құнанбайұлы кім болған?" \
            "Денсаулықты сақтау үшін не істеу керек?" "Маған қысқа өлең жазып берші." "/exit" \
            | "$CPU" chat --model "$m" --temperature 0.7 --top-p 0.9 --seed 1 2>&1 | tail -n +1
    done
} | tee "$DIR/results.txt"
say "finished"
exit
}
