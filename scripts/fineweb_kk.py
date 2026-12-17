#!/usr/bin/env python3
"""Kazakh web text from FineWeb-2 (`kaz_Cyrl`, ODC-By), streamed and filtered (needs pyarrow).

    pkg install python-pyarrow            # Termux; elsewhere: pip install pyarrow requests
    python3 scripts/fineweb_kk.py data/kk/web --max-chars 500000000 --exclude data/kk/val.txt

The two parquet files (6.8 GB) are never downloaded whole: the footer and then one row group
(1000 documents, ≈ 2 MB of compressed text) at a time are fetched with HTTP range requests,
and only the `text` and `url` columns. Row groups of both files are visited in a fixed order
(sha256 of "file/group"), so any prefix of the output mixes the whole crawl.

Filters, in order:
- lines: a line with ≥ 40 letters is dropped when it is mostly Latin or has almost no
  Kazakh-only letters among its Cyrillic ones (Russian); any line seen 4 times before (a
  count-min sketch of hashed lines) is dropped as boilerplate;
- documents: what is left must hold ≥ 300 characters, ≥ 70% of the document's characters and
  ≥ 6% Kazakh-only letters among the Cyrillic ones and < 3 gambling/adult spam words;
  exact duplicates (after the line filter) are dropped;
- contamination: a document sharing any 13-word sequence with an --exclude file (the held-out
  Wikipedia articles) is dropped, so `eval --text` stays clean.

One document in 1000 (by a hash of its URL) goes to <outdir>/val.txt (up to --val-chars),
the rest to <outdir>/train.txt; documents are separated by a blank line, blank lines inside a
document are squeezed. The run can be stopped at any time (Ctrl-C, or a STOP file in outdir)
and continues where it stopped: <outdir>/state.json records the finished row groups and the
output sizes, and unfinished output is cut back to them.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

import pyarrow.parquet as pq
import requests

BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/kaz_Cyrl/train/"
FILES = ["000_00000.parquet", "001_00000.parquet"]
KK_ONLY = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
WORD = re.compile(r"\w+")
# machine-translated SEO spam (gambling, adult) that slips through the language filters
SPAM = re.compile(r"казино|ойын автомат|слот|букмекер|покер|рулетк|порно|секс|эроти|вулкан ойын|ставк", re.IGNORECASE)


class HttpFile:
    """A read-only, seekable file over HTTP range requests (what ParquetFile needs)."""

    def __init__(self, url, session):
        self.session = session
        r = session.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url, self.size, self.pos, self.closed = r.url, int(r.headers["Content-Length"]), 0, False
        self.fetched = 0

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for attempt in range(8):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
                r.raise_for_status()
                if len(r.content) != n:
                    raise IOError(f"short read: {len(r.content)} of {n}")
                break
            except (requests.RequestException, IOError) as e:
                if attempt == 7:
                    raise
                wait = 2 ** attempt
                print(f"  retry in {wait} s: {e}", file=sys.stderr)
                time.sleep(wait)
        self.pos += n
        self.fetched += n
        return r.content

    def close(self):
        self.closed = True


class Sketch:
    """Count-min sketch of line hashes (2 rows of 2^25 one-byte counters, 64 MB)."""

    BITS = 25

    def __init__(self):
        self.rows = [bytearray(1 << self.BITS), bytearray(1 << self.BITS)]

    def seen(self, line):
        """How often the line was seen before (an upper bound); counts it."""
        h = hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest()
        mask = (1 << self.BITS) - 1
        idx = (int.from_bytes(h[:4], "little") & mask, int.from_bytes(h[4:], "little") & mask)
        count = min(self.rows[0][idx[0]], self.rows[1][idx[1]])
        for row, i in zip(self.rows, idx):
            if row[i] < 255:
                row[i] += 1
        return count

    def save(self, path):
        with open(path + ".tmp", "wb") as f:
            f.write(self.rows[0])
            f.write(self.rows[1])
        os.replace(path + ".tmp", path)

    def load(self, path):
        with open(path, "rb") as f:
            data = f.read()
        half = 1 << self.BITS
        self.rows = [bytearray(data[:half]), bytearray(data[half:])]


def letters(s):
    cyr = lat = kk = 0
    for c in s:
        if "Ѐ" <= c <= "ӿ":
            cyr += 1
            kk += c in KK_ONLY
        elif c.isascii() and c.isalpha():
            lat += 1
    return cyr, lat, kk


def keep_line(line):
    cyr, lat, kk = letters(line)
    if cyr + lat < 40:
        return True
    return lat <= cyr and kk >= 0.02 * cyr


def shingles(text, n=13):
    words = WORD.findall(text.lower())
    return {hash(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}


def clean(text, sketch):
    """The document after the line filters, or None if it is rejected."""
    lines = [l.strip() for l in text.split("\n")]
    out = []
    for line in lines:
        if not line:
            continue
        if not keep_line(line):
            continue
        if sketch.seen(line) >= 4:
            continue
        out.append(line)
    doc = "\n".join(out)
    if len(doc) < 300 or len(doc) < 0.7 * len(text.strip()):
        return None
    cyr, _, kk = letters(doc)
    if kk < 0.06 * max(cyr, 1):
        return None
    if len(SPAM.findall(doc)) >= 3:
        return None
    return doc


def order():
    groups = []
    for name in FILES:
        groups += [(name, g) for g in range(row_groups[name])]
    return sorted(groups, key=lambda fg: hashlib.sha256(f"{fg[0]}/{fg[1]}".encode()).digest())


def main():
    global row_groups
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--max-chars", type=int, default=500_000_000, help="stop when train.txt holds this many characters")
    ap.add_argument("--val-chars", type=int, default=400_000)
    ap.add_argument("--exclude", action="append", default=[], help="text whose 13-word sequences must not appear (repeatable)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    state_path = os.path.join(a.outdir, "state.json")
    sketch_path = os.path.join(a.outdir, "lines.sketch")
    train_path, val_path = os.path.join(a.outdir, "train.txt"), os.path.join(a.outdir, "val.txt")
    stop_path = os.path.join(a.outdir, "STOP")

    session = requests.Session()
    files = {name: HttpFile(BASE + name, session) for name in FILES}
    parquet = {name: pq.ParquetFile(f) for name, f in files.items()}
    row_groups = {name: p.metadata.num_row_groups for name, p in parquet.items()}

    state = {"done": [], "train_bytes": 0, "val_bytes": 0, "train_chars": 0, "val_chars": 0, "docs": {}}
    sketch = Sketch()
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)
        sketch.load(sketch_path)
    for path, key in ((train_path, "train_bytes"), (val_path, "val_bytes")):
        with open(path, "ab") as f:
            f.truncate(state[key])
    done = set(state["done"])
    digests = set()
    if state["done"]:
        # rebuild the exact-duplicate set from what was written
        for path in (train_path, val_path):
            with open(path, encoding="utf-8") as f:
                for doc in f.read().split("\n\n"):
                    if doc:
                        digests.add(hashlib.blake2b(doc.encode("utf-8"), digest_size=8).digest())

    banned = set()
    for path in a.exclude:
        with open(path, encoding="utf-8") as f:
            banned |= shingles(f.read())
    print(f"{len(banned)} excluded 13-word sequences; {len(done)} row groups done, "
          f"train {state['train_chars'] / 1e6:.1f}M chars", flush=True)

    counts = state["docs"]
    start = time.time()
    fetched0 = 0
    for name, g in order():
        if state["train_chars"] >= a.max_chars:
            print("reached --max-chars")
            break
        if os.path.exists(stop_path):
            os.remove(stop_path)
            print("STOP file: stopping")
            break
        if f"{name}/{g}" in done:
            continue
        table = parquet[name].read_row_group(g, columns=["text", "url"]).to_pylist()
        train, val = [], []
        for row in table:
            counts["seen"] = counts.get("seen", 0) + 1
            doc = clean(row["text"], sketch)
            if doc is None:
                counts["filtered"] = counts.get("filtered", 0) + 1
                continue
            d = hashlib.blake2b(doc.encode("utf-8"), digest_size=8).digest()
            if d in digests:
                counts["duplicate"] = counts.get("duplicate", 0) + 1
                continue
            if banned and not banned.isdisjoint(shingles(doc)):
                counts["excluded"] = counts.get("excluded", 0) + 1
                continue
            digests.add(d)
            to_val = int.from_bytes(hashlib.sha256(row["url"].encode()).digest()[:8], "little") % 1000 == 0
            if to_val and state["val_chars"] + sum(map(len, val)) < a.val_chars:
                val.append(doc)
            else:
                train.append(doc)
            counts["kept"] = counts.get("kept", 0) + 1
        for docs, path, key in ((train, train_path, "train"), (val, val_path, "val")):
            if docs:
                data = "".join(doc + "\n\n" for doc in docs)
                with open(path, "ab") as f:
                    f.write(data.encode("utf-8"))
                state[key + "_bytes"] += len(data.encode("utf-8"))
                state[key + "_chars"] += len(data)
        state["done"].append(f"{name}/{g}")
        sketch.save(sketch_path)
        with open(state_path + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(state_path + ".tmp", state_path)
        fetched = sum(f.fetched for f in files.values())
        if len(state["done"]) % 10 == 0:
            el = time.time() - start
            print(f"{len(state['done'])} groups  train {state['train_chars'] / 1e6:.1f}M chars  val {state['val_chars'] / 1e3:.0f}K  "
                  f"docs {counts}  {fetched / 1e6:.0f} MB fetched  {el:.0f} s", flush=True)
    print(f"done: train {state['train_chars'] / 1e6:.1f}M chars ({state['train_bytes'] / 1e9:.2f} GB), "
          f"val {state['val_chars'] / 1e3:.0f}K chars, docs {counts}")


if __name__ == "__main__":
    main()
