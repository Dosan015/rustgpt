#!/usr/bin/env python3
"""Fixed train/validation texts for tokenizer and small-model experiments (standard library only).

    python3 scripts/kk_split.py data/kk/kkwiki_full.jsonl data/kk/ --train-chars 20000000 --val-chars 400000

Articles (from scripts/kkwiki_extract.py) are ordered by a hash of their title, so both files
mix all topics and the split never depends on the dump's article order. An article goes to
validation when its hash is 0 mod --val-every; the rest feed training. Each file takes whole
articles until it holds the requested number of characters. Articles are separated by a blank
line (`rustgpt eval --text` reads them back as separate documents).

Writes <outdir>/train-<N>.txt and <outdir>/val.txt and prints their sizes.
"""

import argparse
import hashlib
import json


def key(title):
    return int.from_bytes(hashlib.sha256(title.encode("utf-8")).digest()[:8], "little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("outdir")
    ap.add_argument("--train-chars", type=int, default=20_000_000)
    ap.add_argument("--val-chars", type=int, default=400_000)
    ap.add_argument("--val-every", type=int, default=50)
    a = ap.parse_args()

    articles = []
    with open(a.jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = r["text"].strip("\n")
            if text:
                articles.append((key(r["title"]), text))
    articles.sort()

    train, val = [], []
    n_train = n_val = 0
    for h, text in articles:
        if h % a.val_every == 0:
            if n_val < a.val_chars:
                val.append(text)
                n_val += len(text)
        elif n_train < a.train_chars:
            train.append(text)
            n_train += len(text)

    name = f"train-{a.train_chars // 1_000_000}m.txt" if a.train_chars % 1_000_000 == 0 else f"train-{a.train_chars}.txt"
    for fname, docs, n in ((name, train, n_train), ("val.txt", val, n_val)):
        with open(f"{a.outdir.rstrip('/')}/{fname}", "w", encoding="utf-8") as f:
            f.write("\n\n".join(docs) + "\n")
        print(f"{fname}: {len(docs)} articles, {n} chars")


if __name__ == "__main__":
    main()
