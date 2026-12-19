#!/usr/bin/env python3
"""Drop documents of a .txt corpus that repeat text of other files (standard library only).

    python3 scripts/clean_corpus.py IN.txt OUT.txt --exclude VAL.txt [VAL2.txt ...] [--max-chars N]

Documents are separated by blank lines. A document that shares any 13-word sequence with an
--exclude file is dropped, so a held-out text stays unseen and corpora can be joined without
duplicates; exact repeats within IN are dropped too. The documents are written in an order
fixed by a hash of their text (a prefix of the output mixes the whole input), up to
--max-chars. Same sequence rule as the contamination filter of scripts/fineweb_kk.py.
"""
import argparse
import hashlib
import os
import re

WORD = re.compile(r"\w+")
N = 13


def docs(path):
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")
    return [d.strip("\n") for d in text.split("\n\n") if d.strip()]


def grams(doc):
    w = WORD.findall(doc.lower())
    return (hash(tuple(w[i:i + N])) for i in range(len(w) - N + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--exclude", nargs="+", required=True)
    ap.add_argument("--max-chars", type=int, default=0, help="0 = everything")
    a = ap.parse_args()
    banned = {g for path in a.exclude for d in docs(path) for g in grams(d)}
    keyed = sorted({hashlib.sha256(d.encode("utf-8")).digest(): d for d in docs(a.input)}.items())
    chars = kept = dropped = 0
    with open(a.output + ".tmp", "w", encoding="utf-8") as f:
        for _, d in keyed:
            if a.max_chars and chars >= a.max_chars:
                break
            if any(g in banned for g in grams(d)):
                dropped += 1
                continue
            f.write(d + "\n\n")
            chars += len(d)
            kept += 1
    os.replace(a.output + ".tmp", a.output)
    print(f"{a.output}: {kept} documents kept, {dropped} dropped as repeats, {chars} chars")


if __name__ == "__main__":
    main()
