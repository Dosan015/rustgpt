#!/usr/bin/env python3
"""Mix two .txt corpora (documents separated by blank lines) into one of the same size.

    python3 scripts/mix_corpus.py A.txt B.txt OUT.txt [STRIDE]

Takes every STRIDE-th document of each input (default 2: about half of each, spread over the
whole file; 1 takes all),
then interleaves them so that at every point the output holds A and B in equal shares of
characters: the validation tail that `rustgpt train` cuts off is mixed too. Deterministic.
"""
import sys


def docs(path):
    with open(path, encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")
    return [d.strip("\n") for d in text.split("\n\n") if d.strip("\n")]


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    stride = int(sys.argv[4]) if len(sys.argv) == 5 else 2
    a = docs(sys.argv[1])[::stride]
    b = docs(sys.argv[2])[::stride]
    out, i, j, ca, cb = [], 0, 0, 0, 0
    while i < len(a) or j < len(b):
        if j >= len(b) or (i < len(a) and ca <= cb):
            out.append(a[i]); ca += len(a[i]); i += 1
        else:
            out.append(b[j]); cb += len(b[j]); j += 1
    tmp = sys.argv[3] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n\n".join(out) + "\n")
    import os
    os.replace(tmp, sys.argv[3])
    print(f"{sys.argv[3]}: {len(a)} + {len(b)} documents, {ca} + {cb} chars")


if __name__ == "__main__":
    main()
