"""Training data for the bf16 quality run: bytes (ids 0..255 of the 8192 vocabulary) of the
.py files of the system's Python 3.12 standard library, sorted by path; every 20th file is
validation. Writes DIR/steps.u32 (STEPS × 16 windows of 513 tokens, numpy seed 0) and
DIR/val.u32 (64 evenly spaced windows)."""
import os, sys
import numpy as np
out, steps = sys.argv[1], int(sys.argv[2])
files = sorted(os.path.join(r, f) for r, _, fs in os.walk("/usr/lib/python3.12") for f in fs if f.endswith(".py"))
train, val = [], []
for i, f in enumerate(files):
    (val if i % 20 == 0 else train).append(open(f, "rb").read())
train, val = np.frombuffer(b"".join(train), np.uint8), np.frombuffer(b"".join(val), np.uint8)
print(f"{len(files)} files, train {train.size} bytes, val {val.size} bytes")
rng = np.random.default_rng(0)
starts = rng.integers(0, train.size - 513, size=(steps, 16))
win = np.lib.stride_tricks.sliding_window_view(train, 513)
win[starts.ravel()].astype("<u4").tofile(f"{out}/steps.u32")
vs = np.linspace(0, val.size - 513, 64).astype(np.int64)
np.lib.stride_tricks.sliding_window_view(val, 513)[vs].astype("<u4").tofile(f"{out}/val.u32")
