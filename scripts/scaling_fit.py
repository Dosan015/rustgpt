#!/usr/bin/env python3
"""Fit scaling laws to scripts/scaling.sh results (SPEC §5f «Масштаб заңы»). numpy only.

    python3 scripts/scaling_fit.py RESULTS.tsv [--column wiki|web|val] [--vocab 4096]
    python3 scripts/scaling_fit.py --selftest

Dropout runs (do-*) are left out. N = parameters without the embedding and output tables (total − 2·V·D), D = trained tokens.
Fits (least squares on the loss, exponents on a grid, linear coefficients solved exactly):
    L(N)   = E + A / N^alpha            on the one-epoch runs, mean over seeds
    L(N,D) = E + A / N^alpha + B / D^beta   on every non-trial run (D counts repeated tokens)
"""
import argparse
import csv
import sys

import numpy as np


def nonembedding(params, embd, vocab):
    return params - 2 * vocab * embd


def fit_terms(columns, y):
    """Least squares y ≈ X·c with X = [1, columns...]; returns (coefficients, residual sum of squares)."""
    x = np.column_stack([np.ones_like(y)] + columns)
    c, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ c
    return c, float(r @ r)


def fit_n(n, y):
    best = None
    for alpha in np.linspace(0.02, 1.5, 1481):
        c, rss = fit_terms([n ** -alpha], y)
        if c[1] > 0 and (best is None or rss < best[0]):
            best = (rss, alpha, c[0], c[1])
    return best


def fit_nd(n, d, y):
    best = None
    for alpha in np.linspace(0.02, 1.5, 149):
        for beta in np.linspace(0.02, 1.5, 149):
            c, rss = fit_terms([n ** -alpha, d ** -beta], y)
            if c[1] > 0 and c[2] > 0 and (best is None or rss < best[0]):
                best = (rss, alpha, beta, c[0], c[1], c[2])
    return best


def load(path, column, vocab):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["name"].startswith(("trial-", "do-")) or not r.get(column):
                continue
            rows.append({
                "name": r["name"], "size": r["size"], "epochs": float(r["epochs"]), "seed": r["seed"],
                "n": float(nonembedding(int(r["params"]), int(r["embd"]), vocab)), "d": float(r["tokens"]),
                "loss": float(r[column]), "lr": r["lr"],
            })
    return rows


def report(rows, column):
    print(f"column: {column}, {len(rows)} runs")
    print("name\tN\tD\tloss")
    for r in sorted(rows, key=lambda r: (r["n"], r["d"], r["name"])):
        print(f"{r['name']}\t{r['n']:.3e}\t{r['d']:.3e}\t{r['loss']:.4f}")
    one = {}
    for r in rows:
        if r["epochs"] == 1.0 and not r["name"].startswith("lr-"):
            one.setdefault(r["n"], []).append(r["loss"])
    seeds = [v for v in one.values() if len(v) > 1]
    if seeds:
        print("seed spread (max − min):", ", ".join(f"{max(v) - min(v):.4f}" for v in seeds))
    if len(one) >= 3:
        n = np.array(sorted(one))
        y = np.array([np.mean(one[k]) for k in n])
        rss, alpha, e, a = fit_n(n, y)
        print(f"L(N) = {e:.4f} + {a:.4g} / N^{alpha:.3f}   (rms {np.sqrt(rss / len(n)):.4f}, {len(n)} sizes)")
        for k in (n[-1] * 2, n[-1] * 4):
            print(f"  predicted at N = {k:.2e}: {e + a * k ** -alpha:.4f}")
    runs = [r for r in rows if not r["name"].startswith("lr-")]
    if len(runs) >= 5 and len({r["d"] for r in runs}) >= 3:
        n = np.array([r["n"] for r in runs])
        d = np.array([r["d"] for r in runs])
        y = np.array([r["loss"] for r in runs])
        rss, alpha, beta, e, a, b = fit_nd(n, d, y)
        print(f"L(N,D) = {e:.4f} + {a:.4g} / N^{alpha:.3f} + {b:.4g} / D^{beta:.3f}   (rms {np.sqrt(rss / len(y)):.4f}, {len(y)} runs)")


def selftest():
    rng = np.random.default_rng(1)
    n = np.array([4e5, 1.8e6, 4.7e6, 9.8e6, 1.9e7] * 3)
    d = np.repeat([3e6, 1.2e7, 4.8e7], 5)
    y = 1.0 + 40 / n ** 0.3 + 200 / d ** 0.35 + rng.normal(0, 0.002, n.size)
    _, alpha, beta, e, *_ = fit_nd(n, d, y)
    assert abs(alpha - 0.3) < 0.05 and abs(beta - 0.35) < 0.05 and abs(e - 1.0) < 0.1, (alpha, beta, e)
    m = np.array([4e5, 1.8e6, 4.7e6, 9.8e6, 1.9e7])
    _, a1, e1, _ = fit_n(m, 1.2 + 30 / m ** 0.4)
    assert abs(a1 - 0.4) < 0.01 and abs(e1 - 1.2) < 0.01, (a1, e1)
    print(f"selftest ok: alpha {alpha:.3f} beta {beta:.3f} E {e:.3f}; L(N) alpha {a1:.3f} E {e1:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="?")
    p.add_argument("--column", default="wiki", choices=["wiki", "web", "val"])
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.results:
        p.error("give RESULTS.tsv or --selftest")
    report(load(a.results, a.column, a.vocab), a.column)


if __name__ == "__main__":
    sys.exit(main())
