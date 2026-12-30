# RESEARCH 3.13: (3) agree ceiling = our greedy text forced through our own decoder; (4) the steps of the binary's path where our argmax differs.
import sys, os, json
sys.argv = ['gap.py', 'x', '50']
import gap as G, decgrid as D, numpy as np
v = json.load(open(G.OUT + '/decgrid.json'))[0]['v']; print('v', v, flush=True)
files = G.dev(50); b1 = G.binary(1); bins = [G.toks(b1[os.path.basename(p)]) for p, r in files]
eps = [D.Z.lin(G.enc(p, G.ENC_OLD), 'joiner.encoder_proj') for p, r in files]
ys = [G.toks(G.text(D.greedy(ep, v))) for ep in eps]
data = list(zip(eps, ys)); print('ceiling (own text)', D.evaluate(data, [D.align(ep, y, v) for ep, y in data], v), flush=True)
data = list(zip(eps, bins)); paths = [D.align(ep, y, v) for ep, y in data]; print('binary path', D.evaluate(data, paths, v), flush=True)
TOK = D.Z.TOK; print('id 12 =', repr(TOK[12]))
cls = {}; ex = []
for (ep, y), path in zip(data, paths):
    dp = D.Z.lin(D.states(y, v), 'joiner.decoder_proj')
    dots = [i for i, t in enumerate(y) if '.' in TOK[t]]; last = dots[-1] if dots else len(y)
    for t, u, k, j in path:
        lo, _ = D.joiner(ep[t][None], dp[u][None]); lo = lo[0]; a = int(lo.argmax())
        if a == k: continue
        c = 'a: ours "' if a == 12 else 'b: bin blank, ours token' if k == 0 else 'c: bin token, ours blank' if a == 0 else 'd: both tokens, different'
        pos = 'first 6' if u < 6 else 'after last .' if u > last else 'middle'
        cls.setdefault(c, {}).setdefault(pos, 0); cls[c][pos] += 1
        if c.startswith('d'): ex.append((''.join(TOK[x] for x in y[max(0, u - 6):u]).replace('▁', ' '), TOK[k], TOK[a], float(lo[a] - lo[k])))
print('| class | first 6 | middle | after last . | total |'); print('|---|---|---|---|---|')
for c in sorted(cls):
    r = cls[c]; print(f"| {c} | {r.get('first 6', 0)} | {r.get('middle', 0)} | {r.get('after last .', 0)} | {sum(r.values())} |")
print('\n| context | binary | ours | logit ours - binary |'); print('|---|---|---|---|')
for e in ex[:15]: print(f'| …{e[0]} | `{e[1]}` | `{e[2]}` | {e[3]:.2f} |')
print('d total', len(ex))
