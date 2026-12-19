#!/usr/bin/env python3
"""Build the structured Kazakh corpus for `rustgpt train --special` (standard library only).

    python3 scripts/build_corpus.py data/kk/v2

Writes train.jsonl, one document per line: {"source": "wiki"|"web", "text": ...} or
{"source": "chat", "messages": [...]}; chat-val.jsonl, conversations whose question and reply
are not in the corpus; and train-plain.txt, the wiki and web documents alone, separated by
blank lines (a control without special tokens).

Conversations come from the first 85% (by characters) of the chat file only: `rustgpt sft`
validates on the last 10% and the chat_gain example reads the last 9%. Text is normalised for
Kazakh: Latin look-alikes inside Cyrillic words become Cyrillic, invisible characters go, and
sentences glued together by machine translation ("ма?Біз") are separated. Documents sharing a
13-word sequence with a held-out file are dropped (scripts/clean_corpus.py). Deterministic.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean_corpus import WORD, N, docs  # noqa: E402

# Latin letters drawn like Cyrillic ones (and the Latin schwa, often typed for ә)
LATIN = str.maketrans("aeopcxyiAEOPCXYIBHKMTəƏ", "аеорсхуіАЕОРСХУІВНКМТәӘ")
LOOKALIKE = set(map(chr, LATIN))
LETTERS = re.compile(r"[^\W\d_]+")
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060\ufeff\ue000-\uf8ff]")
# a sentence end after a word of two or more lower-case letters, then a capital: not "А.Құнанбаев"
GLUED = re.compile(r"(?<=[а-яёәіңғүұқөһ]{2})([.?!])(?=[А-ЯЁӘІҢҒҮҰҚӨҺ][а-яёәіңғүұқөһ ])")


def cyrillic(c):
    return "\u0400" <= c <= "\u04ff"


def fix_word(m):
    w = m.group()
    latin = [c for c in w if not cyrillic(c)]
    # only words with more Cyrillic than Latin letters whose Latin ones are all look-alikes
    if latin and 2 * len(latin) < len(w) and all(c in LOOKALIKE for c in latin):
        return w.translate(LATIN)
    return "ә" if w == "ə" else w


def normalise(text):
    text = INVISIBLE.sub("", unicodedata.normalize("NFC", text)).replace("\u00a0", " ")
    return LETTERS.sub(fix_word, text).strip()


def grams(doc):
    w = WORD.findall(doc.lower())
    return [" ".join(w[i:i + N]) for i in range(len(w) - N + 1)]


def key(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def collect(path, banned, seen, limit, stats):
    """Clean documents in hash order, up to `limit` characters."""
    out, chars = [], 0
    for d in sorted(docs(path), key=key):
        if chars >= limit:
            break
        t = normalise(d)
        h = key(t)
        if not t or h in seen:
            stats["repeats"] += 1
        elif any(g in banned for g in grams(t)):
            stats["held-out overlap"] += 1
        else:
            seen.add(h)
            stats["words fixed"] += t != d
            out.append(t)
            chars += len(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--wiki", default="data/kazakh_full.txt")
    ap.add_argument("--web", default="data/kk/web-fedora/train.txt")
    ap.add_argument("--chat", default="data/kk/chat/chat.jsonl")
    ap.add_argument("--val", nargs="+", default=["data/kk/val.txt", "data/kk/web/val.txt"])
    ap.add_argument("--chars", nargs=3, type=int, default=[20_000_000, 20_000_000, 10_000_000], metavar=("WIKI", "WEB", "CHAT"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    banned = {g for p in a.val for d in docs(p) for t in (d, normalise(d)) for g in grams(t)}
    stats = dict.fromkeys(["repeats", "held-out overlap", "words fixed"], 0)
    seen = set()
    parts = {"wiki": collect(a.wiki, banned, seen, a.chars[0], stats), "web": collect(a.web, banned, seen, a.chars[1], stats)}

    with open(a.chat, encoding="utf-8") as f:
        raw = [json.loads(line)["messages"] for line in f if line.strip()]
    size = lambda c: sum(len(m["content"]) for m in c)
    total, at, train, held = sum(map(size, raw)), 0, [], []
    clean = lambda c: [{"role": m["role"], "content": GLUED.sub(r"\1 ", normalise(m["content"]))} for m in c]
    for c in raw:
        (train if at < 0.85 * total else held if at >= 0.91 * total else []).append(c)
        at += size(c)
    # evenly spread over the first 85%
    stride = max(1, round(sum(map(size, train)) / a.chars[2] * 100))
    chosen, chars, glued = [], 0, 0
    for i in sorted(range(len(train)), key=lambda i: (i * 100 % stride, i)):
        if chars >= a.chars[2]:
            break
        c = clean(train[i])
        if all(m["content"] for m in c):
            chosen.append(c)
            chars += size(c)
            glued += c != train[i]
    parts["chat"] = chosen
    texts = {m["content"] for c in chosen for m in c}
    val = [c for c in map(clean, held) if all(m["content"] and m["content"] not in texts for m in c)]

    # interleave: always the source that is furthest behind its share
    length = {"wiki": len, "web": len, "chat": size}
    share = {k: max(1, sum(map(length[k], v))) for k, v in parts.items()}
    done, at = dict.fromkeys(parts, 0), dict.fromkeys(parts, 0)
    with open(f"{a.outdir}/train.jsonl.tmp", "w", encoding="utf-8") as f, open(f"{a.outdir}/train-plain.txt.tmp", "w", encoding="utf-8") as plain:
        while True:
            left = [k for k in parts if at[k] < len(parts[k])]
            if not left:
                break
            k = min(left, key=lambda k: done[k] / share[k])
            d = parts[k][at[k]]
            at[k] += 1
            done[k] += length[k](d)
            f.write(json.dumps({"source": k, "messages" if k == "chat" else "text": d}, ensure_ascii=False) + "\n")
            if k != "chat":
                plain.write(d + "\n\n")
    with open(f"{a.outdir}/chat-val.jsonl", "w", encoding="utf-8") as f:
        for c in val:
            f.write(json.dumps({"messages": c}, ensure_ascii=False) + "\n")
    for name in ("train.jsonl", "train-plain.txt"):
        os.replace(f"{a.outdir}/{name}.tmp", f"{a.outdir}/{name}")
    for k in parts:
        print(f"{k}: {at[k]} documents, {done[k]} chars")
    print(f"changed by normalising: {stats['words fixed']} texts, {glued} conversations; dropped: {stats['repeats']} repeats, {stats['held-out overlap']} overlapping a held-out text")
    print(f"chat-val: {len(val)} of {len(held)} conversations")


if __name__ == "__main__":
    main()
