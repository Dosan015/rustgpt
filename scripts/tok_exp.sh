#!/usr/bin/env bash
# Tokenizer experiments with a tiny model that trains in minutes on the phone.
#
#   scripts/tok_exp.sh NAME [extra rustgpt train flags...]
#   scripts/tok_exp.sh NAME --tokenizer byte-bpe --vocab-size 2048 --pretokenizer words
#   SEED=2 scripts/tok_exp.sh NAME-s2 --tokenizer byte-bpe --vocab-size 2048
#   scripts/tok_exp.sh show            the results table
#
# Every run trains on the same text (TRAIN) with the same model and schedule, then scores the
# held-out articles (VAL, never seen by the tokenizer or the model) with `rustgpt eval --text`.
# Compare runs by nats/char: unlike the loss per token it does not depend on the tokenizer.
# Data: python3 scripts/kkwiki_extract.py <dump> data/kk/ && python3 scripts/kk_split.py
# data/kk/kkwiki_full.jsonl data/kk/  (SPEC §5f). Settings can be overridden from the
# environment; the tokenizer flags (--tokenizer, --vocab-size, --pretokenizer) must be given
# as arguments. A flag given both here and in the defaults is an error (rustgpt refuses it):
# change the defaults through the environment instead.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TRAIN="${TRAIN:-data/kk/train-20m.txt}"
VAL="${VAL:-data/kk/val.txt}"
OUT="${OUT:-data/kk/exp}"
THREADS="${THREADS:-4}"

ARCH="${ARCH:-llama}"
LAYERS="${LAYERS:-4}"
EMBD="${EMBD:-128}"
HEADS="${HEADS:-4}"
BLOCK="${BLOCK:-128}"
BATCH="${BATCH:-16}"
STEPS="${STEPS:-600}"
LR="${LR:-3e-3}"
MIN_LR="${MIN_LR:-3e-4}"
WARMUP="${WARMUP:-50}"
SEED="${SEED:-1}"

RESULTS="$OUT/results.tsv"
BIN="$ROOT/target/release/rustgpt"

if [[ "${1:-}" == "show" ]]; then
    column -t -s $'\t' "$RESULTS"
    exit 0
fi
if [[ $# -lt 1 || "$1" == -* ]]; then
    sed -n '2,17p' "$0"
    exit 1
fi
NAME="$1"
shift
MODEL="$OUT/$NAME"
mkdir -p "$OUT"
[[ -e "$MODEL" ]] && { echo "$MODEL exists: choose another NAME or remove it" >&2; exit 1; }
[[ -f "$TRAIN" && -f "$VAL" ]] || { echo "missing $TRAIN or $VAL (see the comment at the top)" >&2; exit 1; }

cargo build -q --release -p rust-gpt --bin rustgpt

LOG="$MODEL.log"
start=$(date +%s)
"$BIN" train --threads "$THREADS" --data "$TRAIN" --out "$MODEL" --arch "$ARCH" \
    --layers "$LAYERS" --embd "$EMBD" --heads "$HEADS" --block "$BLOCK" --dropout 0 \
    --batch "$BATCH" --steps "$STEPS" --lr "$LR" --min-lr "$MIN_LR" --warmup "$WARMUP" \
    --seed "$SEED" --eval-interval "$STEPS" --log 50 --save-interval 0 "$@" 2>&1 | tee "$LOG"
train_s=$(( $(date +%s) - start ))
[[ -f "$MODEL/weights.bin" ]] || { echo "training failed (see $LOG)" >&2; exit 1; }
"$BIN" eval --threads "$THREADS" --model "$MODEL" --text "$VAL" 2>&1 | tee -a "$LOG"

# the last match of a pattern in the log ("" if none)
last() { grep -o "$1" "$LOG" | tail -1 || true; }
params=$(last '[0-9]* parameters' | cut -d' ' -f1)
vocab=$(last '(vocab [0-9]*)' | tr -dc 0-9)
val_tok=$(last 'val [0-9.]*[0-9]' | cut -d' ' -f2)
npc=$(last '[0-9.]* nats/char' | cut -d' ' -f1)
cpt=$(last '[0-9.]* chars/token' | cut -d' ' -f1)
[[ -f "$RESULTS" ]] || printf 'date\tname\tnats/char\tchars/token\tval/token\tvocab\tparams\ttrain_s\tsteps\tseed\tflags\n' > "$RESULTS"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %H:%M')" "$NAME" "$npc" "$cpt" "$val_tok" "$vocab" "$params" "$train_s" \
    "$STEPS" "$SEED" "$ARCH L$LAYERS D$EMBD T$BLOCK B$BATCH lr$LR $*" >> "$RESULTS"
echo "→ $NAME: $npc nats/char, $cpt chars/token ($RESULTS)"
