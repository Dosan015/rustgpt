#!/usr/bin/env bash
# Scaling study on small Llama models (SPEC §5f «Масштаб заңы»): one corpus, one tokenizer, five sizes,
# several token budgets; every run has its own cosine schedule and is scored by held-out nats/char.
#
#   bash scripts/scaling.sh trial    200 steps of every size: loss falls? tokens/s? (time estimate)
#   bash scripts/scaling.sh lr       S2 and S4, lr 1e-3 / 2e-3 / 4e-3, ¼ epoch (S4 also 5e-4, S5 5e-4 / 1e-3)
#   bash scripts/scaling.sh n        S1–S5 one epoch (S2, S4 also seed 2)
#   bash scripts/scaling.sh d        S2 ⅛ ¼ ½ 2 4 epochs, S4 2 4 epochs (nd: n, then d)
#   bash scripts/scaling.sh e        S2 8 and 16 epochs, S4 8 epochs
#   bash scripts/scaling.sh dropout  S4 4 and 8 epochs with dropout 0.1 (names do-*: left out of the fits)
#   bash scripts/scaling.sh list STAGE   print the runs of a stage
#
# On the T4 VM (cwd /content/src):
#   scripts/t4.sh bg scaling 'DIR=$OUT DATA=/content/data/train-40m.txt WIKI=/content/data/val.txt
#       WEB=/content/data/web-val.txt bash scripts/scaling.sh trial'
# Runs append one row each to $DIR/results.tsv; a run already there is skipped, an unfinished one starts
# again, or continues from its last checkpoint (runs of ≥ 6000 steps save every 3000). Model weights are removed after scoring unless KEEP=1.
# Learning rates of the n/d stages: LR_S1 … LR_S5 (default from the lr stage, see SPEC).
set -euo pipefail
{
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATA="${DATA:-data/kk/mix/train-40m.txt}"
WIKI="${WIKI:-data/kk/val.txt}"
WEB="${WEB:-data/kk/web/val.txt}"
DIR="${DIR:-models/scaling}"
BIN="${BIN:-$ROOT/target/release/rustgpt-gpu}"
PRECISION="${PRECISION:-f32}"
KEEP="${KEEP:-0}"
EPOCH_TOKENS="${EPOCH_TOKENS:-12280000}"   # train-40m.txt, unigram 4096 words (data/kk/mix/RUN.txt)
BATCH=16
BLOCK=256
STEP_TOKENS=$((BATCH * BLOCK))
RESULTS="$DIR/results.tsv"

# size → layers, width, heads (head width 64)
shape() {
    case "$1" in
        S1) echo "2 128 2" ;; S2) echo "4 192 3" ;; S3) echo "6 256 4" ;; S4) echo "8 320 5" ;; S5) echo "8 448 7" ;;
        *) echo "unknown size $1" >&2; exit 2 ;;
    esac
}
lr_of() { local v="LR_$1"; echo "${!v:-3e-3}"; }

# a run: NAME SIZE EPOCHS LR SEED [STEPS|-] [DROPOUT]
runs() {
    local s e lr
    case "$1" in
        trial) for s in S1 S2 S3 S4 S5; do echo "trial-$s $s 0 3e-3 1 200"; done ;;
        lr) for s in S2 S4; do for lr in 1e-3 2e-3 4e-3; do echo "lr-$s-$lr $s 0.25 $lr 1"; done; done
            echo "lr-S4-5e-4 S4 0.25 5e-4 1"; for lr in 5e-4 1e-3; do echo "lr-S5-$lr S5 0.25 $lr 1"; done ;;
        n) for s in S1 S2 S3 S4 S5; do echo "n-$s-s1 $s 1 $(lr_of $s) 1"; done
           for s in S2 S4; do echo "n-$s-s2 $s 1 $(lr_of $s) 2"; done ;;
        d) for e in 0.125 0.25 0.5 2 4; do echo "d-S2-e$e S2 $e $(lr_of S2) 1"; done
           for e in 2 4; do echo "d-S4-e$e S4 $e $(lr_of S4) 1"; done ;;
        e) echo "e-S2-e8 S2 8 $(lr_of S2) 1"; echo "e-S4-e8 S4 8 $(lr_of S4) 1"; echo "e-S2-e16 S2 16 $(lr_of S2) 1" ;;
        dropout) for e in 4 8; do echo "do-S4-e$e-p0.1 S4 $e $(lr_of S4) 1 - 0.1"; done ;;
        *) echo "stage must be trial, lr, n, d, e or dropout" >&2; exit 2 ;;
    esac
}

say() { echo "[$(date '+%F %T')] $*" | tee -a "$DIR/scaling.log"; }
nats() { "$BIN" eval --model "$1" --text "$2" 2>&1 < /dev/null | grep -o '[0-9.]* nats/char' | tail -n 1 | cut -d' ' -f1; }

one() {
    local name="$1" size="$2" epochs="$3" lr="$4" seed="$5" steps="${6:-}" dropout="${7:-0}"
    [[ "$steps" != - ]] || steps=""
    grep -q "^$name	" "$RESULTS" 2>/dev/null && { say "$name already scored"; return; }
    read -r layers embd heads <<< "$(shape "$size")"
    [[ -n "$steps" ]] || steps=$(awk -v e="$epochs" -v t="$EPOCH_TOKENS" -v s="$STEP_TOKENS" 'BEGIN { printf "%d", e * t / s + 0.5 }')
    local model="$DIR/$name" log="$DIR/$name.log" eval_every=$(( steps / 4 > 0 ? steps / 4 : 1 ))
    local min_lr; min_lr=$(awk -v l="$lr" 'BEGIN { printf "%g", l / 10 }')
    # runs of ≥ 6000 steps save every 3000 steps and continue from there after a lost VM
    local save=0; (( steps >= 6000 )) && save=3000
    local t0=$SECONDS
    if [[ -f "$model/train_state.bin" ]]; then
        say "continue $name from its last save"
        "$BIN" train --resume "$model" --data "$DATA" >> "$log" 2>&1 < /dev/null
    else
        rm -rf "$model"
        say "start $name: $size L$layers D$embd, $steps steps, lr $lr, seed $seed, dropout $dropout"
        "$BIN" train --data "$DATA" --out "$model" --arch llama --layers "$layers" --embd "$embd" --heads "$heads" \
            --block "$BLOCK" --batch "$BATCH" --dropout "$dropout" --tokenizer unigram --pretokenizer words --vocab-size 4096 \
            --steps "$steps" --lr "$lr" --min-lr "$min_lr" --warmup 100 --seed "$seed" --eval-interval "$eval_every" \
            --save-interval "$save" --log 100 --precision "$PRECISION" > "$log" 2>&1 < /dev/null
    fi
    local wall=$((SECONDS - t0))
    local params val toks wiki web
    params=$(grep -o 'model: [0-9]* parameters' "$log" | head -n 1 | grep -o '[0-9]*')
    val=$(grep '^done in' "$log" | grep -o 'val [0-9.]*' | cut -d' ' -f2)
    # median of the logged rates after the first 10% (the first steps and eval steps are slow)
    toks=$(grep '^step' "$log" | grep -v ' val ' | awk '{ for (i = 1; i < NF; i++) if ($(i+1) == "tok/s") print $i }' \
        | sort -n | awk '{ a[NR] = $1 } END { print (NR ? a[int((NR + 1) / 2)] : 0) }')
    wiki=$(nats "$model" "$WIKI")
    web=$(nats "$model" "$WEB")
    [[ -f "$RESULTS" ]] || printf 'name\tsize\tlayers\tembd\tparams\tlr\tepochs\tsteps\ttokens\tseed\tval\twiki\tweb\ttok_s\twall_s\n' > "$RESULTS"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$size" "$layers" "$embd" "$params" "$lr" \
        "$epochs" "$steps" "$((steps * STEP_TOKENS))" "$seed" "$val" "$wiki" "$web" "$toks" "$wall" >> "$RESULTS"
    say "done $name: val $val, wiki $wiki, web $web, $toks tok/s, ${wall}s"
    [[ "$KEEP" == 1 ]] || rm -f "$model/weights.bin" "$model/train_state.bin"
}

stage="${1:-}"
case "$stage" in
    list) runs "${2:?stage}" ;;
    trial|lr|n|d|nd|e|dropout)
        mkdir -p "$DIR"
        [[ -x "$BIN" ]] || { echo "missing $BIN (build rust-cuda first)" >&2; exit 2; }
        for st in $([[ "$stage" == nd ]] && echo "n d" || echo "$stage"); do
            while read -r name size epochs lr seed steps dropout; do one "$name" "$size" "$epochs" "$lr" "$seed" "$steps" "$dropout"; done < <(runs "$st")
        done
        say "stage $stage finished" ;;
    *) sed -n '2,18p' "$0"; exit 2 ;;
esac
exit
}
