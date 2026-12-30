# RESEARCH 3.12, steps 2, 4, 5 on the PyTorch port (zap_torch.py), dev-50, joiner x 1. python3 stat.py CMD [N] [ARG]:
#   grad        d(REF LL/token)/dg at g = 1 for every gain site, per sentence -> mean, SE, t; sorted by |t|
#   fd SITES    REF LL/token at g = 0.9 / 1.0 / 1.1 for the listed sites (comma separated)
#   input       fbank / feature variants: REF LL/token and greedy WER
#   opt         formula variants (step 5): REF LL/token and greedy WER
import os, sys, json, time
import numpy as np, torch
import zap_torch as T, gap as G, feats
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
OUT = G.OUT
FB = {}
def fbank(p, **kw):
    k = (p, tuple(sorted(kw.items())))
    if k not in FB: FB[k] = feats.fbank(feats.wav16(p), **{a: b for a, b in kw.items() if a not in ('tail', 'shift')})
    f = FB[k]
    if kw.get('tail'): f = np.concatenate([f, np.full((kw['tail'], f.shape[1]), -23.03)])
    return f + kw.get('shift', 0.0)

def ref_ll(p, r, fb=None):
    e = T.encoder(T.embed(fbank(p, **(fb or {})))); y = G.toks(r)
    return T.ll(e, y) / len(y), e

def greedy(e, max_sym=3):
    # = gap.greedy with joiner x 1 (argmax is scale-free) on the torch model
    y = []; d = T.decoder(y)[-1]; t = sym = 0
    ep = T.lin(e, 'joiner.encoder_proj') * T.g('joiner.encoder_proj')
    while t < len(e):
        hid = torch.tanh(ep[t] + d); k = int(T.lin(hid, 'joiner.output_linear').argmax())
        dur = T.DURS[int(T.lin(hid, 'joiner.duration_linear').argmax())]
        if k != 0: y.append(k); sym += 1; d = T.decoder(y)[-1]
        if k == 0 and dur == 0: dur = 1
        if dur == 0 and sym >= max_sym: dur = 1
        if dur > 0: sym = 0
        t += dur
    return G.text(y)

def evaluate(fb=None, wer=True):
    ls, hyp = [], []
    with torch.no_grad():
        for p, r in G.dev(N):
            l, e = ref_ll(p, r, fb); ls.append(float(l))
            if wer: hyp.append(greedy(e))
    w = G.corpus([(r, h) for (p, r), h in zip(G.dev(N), hyp)]) if wer else None
    return float(np.mean(ls)), w, ls

def cmd_grad():
    if len(sys.argv) > 3: T.OPT.update(json.loads(sys.argv[3]))  # e.g. '{"order": "conv2_first"}'
    tag = ('_' + '_'.join(f'{k}-{v}' for k, v in T.OPT.items())) if T.OPT else ''
    rows = []
    for i, (p, r) in enumerate(G.dev(N)):
        t0 = time.time()
        for v in T.GAINS.values(): v.grad = None
        l, _ = ref_ll(p, r); l.backward()
        rows.append({k: float(v.grad) if v.grad is not None else 0.0 for k, v in T.GAINS.items()} | {'_ll': float(l)})
        print(i, f'{float(l):.4f}', f'{time.time() - t0:.0f} s', flush=True)
        G.save('stat_grad_rows' + tag, rows)
    keys = [k for k in rows[0] if k != '_ll']; out = []
    for k in keys:
        x = np.array([r[k] for r in rows]); se = x.std(ddof=1) / np.sqrt(len(x))
        out.append(dict(site=k, deriv=float(x.mean()), se=float(se), t=float(x.mean() / se) if se > 0 else 0.0))
    out.sort(key=lambda r: -abs(r['t'])); G.save('stat_grad' + tag, out)
    print(f"REF LL/token {np.mean([r['_ll'] for r in rows]):.4f}")
    for r in out: print(f"{r['site']:28s} dLL/dg {r['deriv']:+.4f} ± {r['se']:.4f}  t {r['t']:+.1f}")

def cmd_fd():
    res = {}
    for site in sys.argv[3].split(','):
        T.g(site); res[site] = {}
        for v in [0.9, 1.0, 1.1]:
            with torch.no_grad(): T.GAINS[site].fill_(v)
            m, w, ls = evaluate(wer=False); res[site][v] = dict(ll=m, per=ls)
        with torch.no_grad(): T.GAINS[site].fill_(1.0)
        d = np.array(res[site][1.1]['per']) - np.array(res[site][0.9]['per'])
        print(f"{site}: LL 0.9 {res[site][0.9]['ll']:.4f} 1.0 {res[site][1.0]['ll']:.4f} 1.1 {res[site][1.1]['ll']:.4f}; "
              f"(LL1.1 - LL0.9)/0.2 {d.mean() / 0.2:+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)) / 0.2:.4f}", flush=True)
        G.save('stat_fd_' + sys.argv[3].replace(',', '_')[:60], res)

INPUT = [('base', {}), ('high_freq 0', dict(high=0.0)), ('low_freq 0', dict(low=0.0)), ('snip_edges', dict(snip=True)),
         ('hann', dict(window='hann')), ('preemph 0', dict(preemph=0.0)), ('floor 1e-10', dict(floor=1e-10)),
         ('tail 30 x -23.03', dict(tail=30)), ('shift -1', dict(shift=-1.0)), ('shift -0.5', dict(shift=-0.5)),
         ('shift +0.5', dict(shift=0.5)), ('shift +1', dict(shift=1.0))]
def cmd_input():
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    for name, fb in INPUT:
        if only and name not in only: continue
        t0 = time.time(); m, w, ls = evaluate(fb)
        print(f'{name}: REF LL/token {m:.4f}, greedy WER {w:.1f}% ({time.time() - t0:.0f} s)', flush=True)
        G.save('stat_input_' + name.replace(' ', '_'), dict(ll=m, wer=w, per=ls))

OPTS = [('base', {}), ('convnext SwashL', dict(cnx_act='swashL')), ('conv2 in pre_relu', dict(conv2_in='pre_relu')),
        ('conv2 in emb', dict(conv2_in='emb')), ('GLU ba', dict(glu='ba')), ('pre_relu + ba', dict(conv2_in='pre_relu', glu='ba')),
        ('emb + ba', dict(conv2_in='emb', glu='ba')), ('lang_dec before conv2', dict(lang_dec='before_conv2')),
        ('lang_dec after decoder_proj', dict(lang_dec='after_proj')), ('conv2 dw taps reversed', dict(dw_rev=True)),
        ('conv2 GLU silu', dict(glu_act='silu')), ('conv2 no gate', dict(glu_act='one'))]
def cmd_opt():
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    for name, o in OPTS:
        if only and name not in only: continue
        T.OPT.clear(); T.OPT.update(o); t0 = time.time(); m, w, ls = evaluate()
        print(f'{name}: REF LL/token {m:.4f}, greedy WER {w:.1f}% ({time.time() - t0:.0f} s)', flush=True)
        G.save('stat_opt_' + name.replace(' ', '_'), dict(ll=m, wer=w, per=ls))
    T.OPT.clear()

BISECT = {'base': [], 'gate0': ['dec.conv2_branch'], 'langdec0': ['dec.lang_dec'], 'langemb0': ['lang_embed'],
          'wm0': [f'{k}.s{s}' for k in ('attn_wm', 'conv_wm') for s in range(4)]}
def cmd_bisect():
    # step 3: our greedy text with the same tensors zeroed as in the patched .tzf copies (tzfpatch.py)
    for name, sites in BISECT.items():
        for k in sites: T.g(k)
        with torch.no_grad():
            for k in sites: T.GAINS[k].fill_(0.0)
            hyp = [greedy(T.encoder(T.embed(fbank(p)))) for p, r in G.dev(N)]
            for k in sites: T.GAINS[k].fill_(1.0)
        G.save('stat_bisect_' + name, dict(hyp=hyp, files=[os.path.basename(p) for p, r in G.dev(N)]))
        print(name, G.corpus([(r, h) for (p, r), h in zip(G.dev(N), hyp)]), flush=True)

if __name__ == '__main__':
    globals()['cmd_' + sys.argv[1]]()
