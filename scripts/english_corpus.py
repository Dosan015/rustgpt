#!/usr/bin/env python3
"""Small, readable English corpora from Hugging Face, the size of data/kk/mix/train-40m.txt.

    python3 scripts/english_corpus.py stories TRAIN.txt VALID.txt data/en/stories
    python3 scripts/english_corpus.py simplewiki SIMPLE.parquet data/en/simplewiki   # needs pyarrow

stories:    roneneldan/TinyStories, TinyStoriesV2-GPT4-{train,valid}.txt (CDLA-Sharing-1.0);
            the first 50 MB of the training file are enough (curl -r 0-49999999).
simplewiki: wikimedia/wikipedia, 20231101.simple/train-00000-of-00001.parquet (CC-BY-SA).

Output: train.txt (--max-chars), val.txt (--val-chars) and sample.txt; documents are separated by a
blank line, blank lines inside a document are squeezed. Exact duplicates are dropped, and so is any
training document that shares a 13-word sequence with val.txt. Wikipedia: the end sections
(references, links) and non-sentence lines are cut, articles under 300 characters are dropped, the
title comes first, and the order is by the sha256 of the title.
"""

import argparse
import hashlib
import os
import re

N = 13
QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "\u00a0": " ", "—": "-", "–": "-"})
END_SECTIONS = {"references", "other websites", "related pages", "notes", "sources", "further reading",
                "external links", "see also", "bibliography", "gallery", "footnotes", "citations"}


def tidy(text):
    lines = (re.sub(r"[ \t]+", " ", l).strip() for l in text.translate(QUOTES).splitlines())
    return "\n".join(l for l in lines if l)


def stories(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        parts = f.read().split("<|endoftext|>")
    for part in parts[:-1]:  # the last one may be cut by the range request
        text = tidy(part)
        if len(text) >= 200 and text[-1] in '.!?"':
            yield text


def simplewiki(path):
    import pyarrow.parquet as pq
    rows = pq.read_table(path, columns=["title", "text"]).to_pylist()
    rows.sort(key=lambda r: hashlib.sha256(r["title"].encode()).digest())
    for row in rows:
        lines = []
        for line in tidy(row["text"]).splitlines():
            if line.lower().rstrip(":") in END_SECTIONS:
                break
            if len(line) >= 40 and line[-1] in '.!?")':
                lines.append(line)
        text = "\n".join(lines)
        if len(text) >= 300 and "disambiguation" not in row["title"].lower():
            yield tidy(row["title"]) + "\n" + text


def ngrams(text):
    words = re.findall(r"\w+", text.lower())
    return {hash(tuple(words[i:i + N])) for i in range(len(words) - N + 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["stories", "simplewiki"])
    p.add_argument("inputs", nargs="+")
    p.add_argument("outdir")
    p.add_argument("--max-chars", type=int, default=40_060_000)
    p.add_argument("--val-chars", type=int, default=400_000)
    a = p.parse_args()
    if a.kind == "stories":
        if len(a.inputs) != 2:
            p.error("stories needs TRAIN.txt and VALID.txt")
        train_docs, val_docs = stories(a.inputs[0]), stories(a.inputs[1])
    else:
        train_docs = val_docs = simplewiki(a.inputs[0])  # one stream: val first, the rest is train

    seen, banned, counts = set(), set(), {}
    os.makedirs(a.outdir, exist_ok=True)
    for name, docs, limit in (("val", val_docs, a.val_chars), ("train", train_docs, a.max_chars)):
        size = kept = dups = shared = 0
        samples = []
        with open(os.path.join(a.outdir, name + ".txt"), "w", encoding="utf-8") as out:
            for text in docs:
                key = hashlib.sha256(text.encode()).digest()
                if key in seen:
                    dups += 1
                    continue
                seen.add(key)
                grams = ngrams(text)
                if name == "val":
                    banned |= grams
                elif not banned.isdisjoint(grams):
                    shared += 1
                    continue
                out.write(text + "\n\n")
                size += len(text) + 2
                kept += 1
                if name == "train" and kept % 2000 == 1:
                    samples.append(text)
                if size >= limit:
                    break
        print(f"{name}: {kept} documents, {size} characters; dropped {dups} duplicates, {shared} sharing {N} words with val")
        if name == "train":
            with open(os.path.join(a.outdir, "sample.txt"), "w", encoding="utf-8") as out:
                out.write("\n\n----\n\n".join(samples) + "\n")


if __name__ == "__main__":
    main()
