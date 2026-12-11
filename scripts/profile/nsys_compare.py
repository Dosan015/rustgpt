#!/usr/bin/env python3
"""Compare the GPU kernels of two nsys profiles per training step (std only).

Each argument is `LABEL=FILE.sqlite[:OPTIONS]` (`nsys export --type sqlite -o X.sqlite X.nsys-rep`).
OPTIONS, separated by commas:
  steps=N       divide the whole capture by N steps (a capture of exactly the measured steps);
  marker=REGEX  a step starts at each kernel whose name matches REGEX (e.g. rustgpt-gpu's
                `^embedding$`); kernels before the first marker are ignored;
  skip=N        with a marker: drop the first N steps (warm-up, allocation);
  group=N       with a marker: N marked windows make one step (grad-accum micro-batches).

    python3 nsys_compare.py 'rust=rust.sqlite:marker=^embedding$,skip=1' 'torch=torch.sqlite:steps=10'

Prints, per step: kernel time by category, GPU span and idle time, memcpy/memset time, the
largest kernels of each profile and the Triton kernels' fused operations (from their names).
"""
import re
import sqlite3
import sys
from collections import defaultdict

# Ordered: the first match wins. Names are matched in lower case.
CATEGORIES = [
    ("split-K reduce", r"gemm_reduce|splitk|split_k"),
    ("GEMM", r"gemm|xmma|cutlass|s16816|s1688|triton_tem_|_mm_|^ampere_|^sm\d\d_"),
    ("attention", r"flash|fmha|attention|sdpa"),
    ("optimizer + clip", r"adam|multi_tensor|foreach|sum_squares|lpnorm|grad_round"),
    ("cross-entropy", r"cross_entropy|log_softmax|nll_loss|softmax"),
    ("embedding", r"embedding|index_select|indexselect|indexing_backward|scatter|gather"),
    ("norm", r"rms|norm|rsqrt"),
    ("casts / copies", r"to_bf16|widen|_to_copy|copy|convert|cast"),
    ("pointwise", r"silu|swiglu|dropout|add|rope|scale|axpy|mul|elementwise|vectorized|unrolled|fill|bernoulli|philox|triton_"),
]


def category(name):
    low = name.lower()
    for label, pattern in CATEGORIES:
        if re.search(pattern, low):
            return label
    return "other"


def table_exists(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


class Profile:
    def __init__(self, spec):
        label, rest = spec.split("=", 1)
        path, _, opts = rest.partition(":")
        self.label = label
        o = dict(kv.split("=", 1) for kv in opts.split(",") if kv)
        db = sqlite3.connect(path)
        kernels = db.execute(
            "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.shortName ORDER BY k.start").fetchall()
        if not kernels:
            sys.exit(f"{path}: no kernels")
        copies = []
        for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
            if table_exists(db, table):
                copies += [(s, e, kind) for s, e in db.execute(f"SELECT start, end FROM {table}")]

        if "marker" in o:
            marker = re.compile(o["marker"])
            starts = [k[0] for k in kernels if marker.search(k[2])]
            skip, group = int(o.get("skip", 0)), int(o.get("group", 1))
            starts = starts[skip:]
            if len(starts) < group:
                sys.exit(f"{path}: {len(starts)} marked windows after skip={skip}, need at least {group}")
            windows = len(starts) - len(starts) % group
            lo = starts[0]
            hi = starts[windows] if windows < len(starts) else max(k[1] for k in kernels)
            self.steps = windows / group
        else:
            lo, hi = kernels[0][0], max(k[1] for k in kernels)
            self.steps = float(o.get("steps", 1))
        self.kernels = [k for k in kernels if lo <= k[0] < hi]
        self.copies = [c for c in copies if lo <= c[0] < hi]
        self.span = (hi - lo) / 1e6 / self.steps  # ms per step

        # Busy time: union of kernel and copy intervals (one device, one or more streams).
        busy, end = 0, lo
        for s, e in sorted([(k[0], k[1]) for k in self.kernels] + [(c[0], c[1]) for c in self.copies]):
            if e > end:
                busy += e - max(s, end)
                end = e
        self.busy = busy / 1e6 / self.steps

        self.by_cat = defaultdict(float)
        self.by_name = defaultdict(lambda: [0.0, 0])
        for s, e, name in self.kernels:
            ms = (e - s) / 1e6 / self.steps
            self.by_cat[category(name)] += ms
            self.by_name[name][0] += ms
            self.by_name[name][1] += 1
        self.copy_ms = defaultdict(float)
        for s, e, kind in self.copies:
            self.copy_ms[kind] += (e - s) / 1e6 / self.steps
        self.kernel_ms = sum(self.by_cat.values())
        self.launches = len(self.kernels) / self.steps


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ps = [Profile(a) for a in sys.argv[1:]]
    w = 18
    head = "".join(f"{p.label:>{w}}" for p in ps)
    print(f"per step (ms); steps measured: " + ", ".join(f"{p.label} {p.steps:g}" for p in ps))
    print(f"{'':<22}{head}")
    cats = [c for c, _ in CATEGORIES] + ["other"]
    for c in cats:
        if any(p.by_cat.get(c) for p in ps):
            print(f"{c:<22}" + "".join(f"{p.by_cat.get(c, 0.0):>{w}.2f}" for p in ps))
    rows = [("kernels total", lambda p: p.kernel_ms), ("memcpy", lambda p: p.copy_ms["memcpy"]),
            ("memset", lambda p: p.copy_ms["memset"]), ("GPU busy", lambda p: p.busy),
            ("GPU span (wall)", lambda p: p.span), ("idle", lambda p: p.span - p.busy)]
    print("-" * (22 + w * len(ps)))
    for label, f in rows:
        print(f"{label:<22}" + "".join(f"{f(p):>{w}.2f}" for p in ps))
    print(f"{'launches':<22}" + "".join(f"{p.launches:>{w}.0f}" for p in ps))

    for p in ps:
        print(f"\n{p.label}: largest kernels (ms/step, calls/step, µs/call, category)")
        for name, (ms, calls) in sorted(p.by_name.items(), key=lambda kv: -kv[1][0])[:25]:
            per = calls / p.steps
            print(f"  {ms:8.3f} {per:6.1f} {ms * 1e3 / per:9.1f}  {category(name):<16} {name[:90]}")
        triton = [(n, v) for n, v in p.by_name.items() if n.startswith("triton_")]
        if triton:
            print(f"{p.label}: Triton kernels and the ops each one fuses")
            for name, (ms, calls) in sorted(triton, key=lambda kv: -kv[1][0])[:25]:
                ops = re.sub(r"^triton_[a-z]+_fused_?", "", name)
                ops = re.sub(r"_\d+$", "", ops)
                print(f"  {ms:8.3f}  {ops[:100]}")


if __name__ == "__main__":
    main()
