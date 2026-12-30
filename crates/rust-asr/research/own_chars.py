# RESEARCH 3.17: does the binary forbid tokens with characters outside config.json's text_config.lang.0.own? Dev-50 only.
#   python3 own_chars.py chars        characters outside the list in the texts of REF, the binary and ours
#   python3 own_chars.py run PART     greedy and beam 4 with the tokens forbidden (cached encoder outputs)
#   python3 own_chars.py report
# renorm: forbidden logits are -inf before the softmax; drop: the softmax is over all tokens, forbidden ones are no candidates.
import collections, json, os, sys
import numpy as np
argv = sys.argv; sys.argv = ['gap.py', 'x', '50']
import gap as G
name = os.path.basename; cfg = json.load(open(G.Z.MODEL + '/config.json'))
OWN = set(cfg['text_config']['lang.0.own'])
BAN = np.array([i > 0 and not set(t.replace('▁', ' ')) <= OWN for i, t in enumerate(G.Z.TOK)])
def ours():
    d = {}
    for i in '01': d.update(json.load(open(f'{G.OUT}/dev50_ref_{i}.json')))
    return d
def boot(ref, a, b, n=10000):  # WER(a) - WER(b) in points, 95% interval over sentences
    x = np.array([(G.errs(ref[k], a[k])[0] - G.errs(ref[k], b[k])[0], G.errs(ref[k], a[k])[1]) for k in ref])
    s = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].sum(1); d = 100 * s[:, 0] / s[:, 1]
    return 100 * x[:, 0].sum() / x[:, 1].sum(), *np.percentile(d, [2.5, 97.5])
if argv[1] == 'chars':
    print(BAN.sum(), 'tokens forbidden:', [G.Z.TOK[i] for i in np.flatnonzero(BAN)][:70])
    o = ours(); T = {'REF': [r for p, r in G.dev(50)], 'binary beam 1': G.binary(1).values(), 'binary beam 4': G.binary(4).values()}
    T['binary test-20'] = [l.rstrip('\n').split('\t')[1] for l in open(G.R.CACHE + '/bin_test20_beam4.tsv', encoding='utf-8')]
    for m in ('greedy', 'beam'): T['ours ' + m] = [G.text(v[m]) for v in o.values()]
    for k, v in T.items(): print(f'{k}: {len(v)} texts, outside the list:', dict(collections.Counter(c for t in v for c in t if c not in OWN)))
elif argv[1] == 'run':
    G.Wo32 = G.Wo32.astype('float64'); bo, lse = G.bo, G.lse; masked = np.where(BAN, -1e9, bo); out = {}
    def lse_drop(x):  # beam_search computes lo - lse(lo): forbid in place after the sum is taken
        s = lse(x)
        if len(x) == len(BAN): x[BAN] = -1e9
        return s
    for p, r in G.dev(50)[int(argv[2])::2]:
        e = G.enc(p); G.bo = masked; d = dict(greedy=G.greedy(e), renorm=G.beam_search(e))
        G.bo, G.lse = bo, lse_drop; d['drop'] = G.beam_search(e); G.lse = lse
        out[name(p)] = {k: [int(i) for i in v] for k, v in d.items()}; print(len(out), flush=True)
    G.save('own_chars_' + argv[2], out)
else:
    ref = {name(p): r for p, r in G.dev(50)}; o = ours(); new = {}
    for i in '01': new.update(json.load(open(f'{G.OUT}/own_chars_{i}.json')))
    b = {1: G.binary(1), 4: G.binary(4)}
    rows = [('greedy', 1, {k: v['greedy'] for k, v in o.items()}), ('greedy, forbidden', 1, {k: v['greedy'] for k, v in new.items()}), ('beam 4', 4, {k: v['beam'] for k, v in o.items()}),
            ('beam 4, renorm', 4, {k: v['renorm'] for k, v in new.items()}), ('beam 4, drop', 4, {k: v['drop'] for k, v in new.items()})]
    # control: the search is free, forbidden tokens are only left out of the finished text
    for w, m in ((1, 'greedy'), (4, 'beam')): rows.append((m + ', filtered afterwards', w, {k: [i for i in v[m] if not BAN[i]] for k, v in o.items()}))
    base = {}
    for n, w, ids in rows:
        h = {k: G.text(ids[k]) for k in ref}; base.setdefault(w, h); c = lambda a, raw=False: G.corpus([(a[k], h[k]) for k in ref], raw)
        print(f"{n}: vs REF {c(ref):.2f}% | vs binary {c(b[w]):.2f}%, cased+punct {c(b[w], True):.2f}% | exact text of the binary {sum(h[k] == b[w][k] for k in ref)}/50 | "
              f"end-quote {sum(v.endswith(chr(34)) for v in h.values())} empty {sum(not v for v in h.values())} | changed {sum(h[k] != base[w][k] for k in ref)} "
              f"(words {sum(G.R.norm_text(h[k]) != G.R.norm_text(base[w][k]) for k in ref)}) | " + "minus base %.2f [%.2f, %.2f] | minus binary %.2f [%.2f, %.2f]" % (boot(ref, h, base[w]) + boot(ref, h, b[w])))
        if base[w] is not h:
            for k in ref:
                if G.R.norm_text(h[k]) != G.R.norm_text(base[w][k]): print('   ', k, '\n      was', base[w][k], '\n      now', h[k], '\n      bin', b[w][k])
