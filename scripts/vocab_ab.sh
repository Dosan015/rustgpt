#!/usr/bin/env bash
# Tokenizer A/B on the 50M-character structured corpus (scripts/build_corpus.py) with the Nano
# model on the iGPU. Every variant reads the same characters exactly once, so the number of
# steps depends on its token count.
#
#   scripts/vocab_ab.sh tokenizers          train and cache the tokenizers, print token counts
#   scripts/vocab_ab.sh run NAME [SEED]     train one variant and score it (E0 A B C D)
#   scripts/vocab_ab.sh all NAME[:SEED]...  several runs one after another, skipping finished ones
#   scripts/vocab_ab.sh show                the results table
#
#   E0  4096, no special tokens, no chat (train-plain.txt)    A  4096    B  4096, 512 phrases
#   C   8192                                                  D  8192, 1024 phrases
#
# Stop a run: touch data/kk/v2/ab/NAME-sSEED/STOP (the same command continues it).
# STEPS=100 OUT=... gives a quick check. Compare nats/char, never the loss per token.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DIR=data/kk/v2
OUT="${OUT:-$DIR/ab}"
TSV="$OUT/results.tsv"
MODEL="--arch llama --layers 6 --embd 256 --heads 4 --block 256 --dropout 0"

variant() { # sets DATA and TOK
    DATA=$DIR/train.jsonl
    local base="--tokenizer unigram --pretokenizer words"
    case "$1" in
        E0) DATA=$DIR/train-plain.txt; TOK="$base --vocab-size 4096" ;;
        A) TOK="$base --vocab-size 4096 --special on" ;;
        B) TOK="$base --vocab-size 4096 --special on --phrases 512" ;;
        C) TOK="$base --vocab-size 8192 --special on" ;;
        D) TOK="$base --vocab-size 8192 --special on --phrases 1024" ;;
        *) echo "unknown variant $1 (E0 A B C D)" >&2; exit 2 ;;
    esac
}

build() { cargo build -q --release -p rust-gpt --bin rustgpt --example chat_gain -p rust-vulkan --bin rustgpt-vk; }

count() { # "chars tokens vocab", through the cache (one step of a tiny model on the CPU)
    local tmp; tmp=$(mktemp -d)
    target/release/rustgpt train --data "$DATA" $TOK --arch llama --layers 1 --embd 8 --heads 1 --block 8 \
        --steps 1 --batch 1 --save-interval 0 --out "$tmp/m" | sed -n 's/^corpus: \([0-9]*\) chars → \([0-9]*\) tokens (vocab \([0-9]*\)).*/\1 \2 \3/p'
    rm -r "$tmp"
}

run() {
    local name=$1 seed=${2:-1} id="$1-s${2:-1}"
    variant "$name"
    mkdir -p "$OUT"
    if [[ -f "$TSV" ]] && cut -f1 "$TSV" | grep -qx "$id"; then echo "$id: done already"; return; fi
    local dir="$OUT/$id" log="$OUT/$id.log" chars tokens vocab
    read -r chars tokens vocab < <(count)
    local steps=${STEPS:-$((tokens * 9 / 10 / 2048))}
    echo "== $id: $tokens tokens, vocab $vocab, $steps steps"
    if [[ -f "$dir/train_state.bin" ]]; then
        target/release/rustgpt-vk train --resume "$dir" --data "$DATA" >> "$log" 2>&1
    elif [[ ! -f "$dir/weights.bin" ]]; then
        target/release/rustgpt-vk train --data "$DATA" $TOK $MODEL --batch 8 --steps "$steps" --lr 3e-3 --min-lr 3e-4 \
            --warmup 200 --seed "$seed" --eval-interval 1000 --log 50 --save-interval 500 --out "$dir" > "$log" 2>&1
    fi
    if [[ -f "$dir/train_state.bin" ]]; then echo "$id: stopped, run again to continue"; exit 0; fi
    local wiki web chat=- gain=- speed
    target/release/rustgpt eval --model "$dir" --text data/kk/val.txt > "$dir.wiki" &
    target/release/rustgpt eval --model "$dir" --text data/kk/web/val.txt > "$dir.web" &
    wait
    wiki=$(grep -o '[0-9.]* nats/char' "$dir.wiki" | cut -d' ' -f1); web=$(grep -o '[0-9.]* nats/char' "$dir.web" | cut -d' ' -f1)
    if [[ "$name" != E0 ]]; then
        target/release/examples/chat_gain --all $DIR/chat-val.jsonl 400 "$dir" > "$dir.chat"
        chat=$(awk '/nats\/char/ {print $3}' "$dir.chat"); gain=$(awk '/nats\/char/ {print $7}' "$dir.chat")
    fi
    speed=$(grep -o '[0-9]* tok/s' "$log" | cut -d' ' -f1 | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    [[ -f "$TSV" ]] || printf 'run\twiki\tweb\tchat\tchat_gain\tchars/token\tvocab\tsteps\ttok/s\n' > "$TSV"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$wiki" "$web" "$chat" "$gain" "$(awk "BEGIN {printf \"%.3f\", $chars / $tokens}")" "$vocab" "$steps" "$speed" >> "$TSV"
    tail -1 "$TSV"
}

case "${1:-}" in
    tokenizers) build; for v in E0 A B C D; do variant $v; echo "$v $(count)"; done ;;
    run) build; run "${2:?variant}" "${3:-1}" ;;
    all) build; shift; for r in "$@"; do run "${r%%:*}" "$([[ $r == *:* ]] && echo "${r##*:}" || echo 1)"; done ;;
    show) column -t -s $'\t' "$TSV" ;;
    *) sed -n '2,19p' "$0" ;;
esac
