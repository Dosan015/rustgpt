# RESEARCH 3.14: greedy text of our port, full context, with the change VAR made in the weights (the same tensors as in
# tzfpatch.py's .tzf copies), for one or more decoder variants. Report: ablate_report.py.
#   VAR=base|q4|gate0|langemb0|wm0 (all stacks)|rs0..rs3|wmst0..wmst3: python3 ablate.py [N] ; DG_VARS = JSON list of decgrid variants
# q4: every matrix the .tzf does not hold as f32 is rounded to int4, symmetric per row, scale max|w| / 7.
import json, os, sys, time
import numpy as np
import zapformer_ref as Z
W = Z.W; VAR = os.environ['VAR']; N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
ENC = dict(chunk=-1, left=-1)
BEST = dict(place='post_mixed', glu='ab', act='wavenet', lang='out', pad='sos_thru')
VS = json.loads(os.environ.get('DG_VARS', 'null')) or [BEST]
DEC_ONLY = ('base', 'gate0')  # the encoder does not change: use the unpatched cache
def quantised(n):
    # tzfcheck.py: 1-D tensors, convolutions, rel_pos, lang_* and duration_linear are f32 in the .tzf; simple_* is unused
    return W[n].ndim == 2 and not n.startswith(('lang_', 'simple_')) and n != 'joiner.duration_linear.weight'
if VAR == 'q4':
    ns = [n for n in W if quantised(n)]; err = []
    for n in ns:
        w = W[n]; s = np.abs(w).max(1, keepdims=True) / 7; s[s == 0] = 1; q = np.clip(np.rint(w / s), -7, 7) * s
        err.append(np.sqrt(((q - w) ** 2).sum() / (w * w).sum())); W[n] = q
    print(f'q4: {len(ns)} matrices, {sum(W[n].size for n in ns)} weights, relative RMS error mean {np.mean(err):.3f} max {max(err):.3f} ({ns[int(np.argmax(err))]})')
elif VAR != 'base':
    ns = {'gate0': ['decoder.conv2_gate.g'], 'langemb0': ['lang_embed.weight'], 'wm0': [n for n in W if n.endswith('weighted_mean.weights')]}.get(VAR)
    if ns is None:
        s = VAR[-1]; ns = [f'encoder.encoders.{s}.residual_scales'] if VAR[:2] == 'rs' else [n for n in W if n.startswith(f'encoder.encoders.{s}.') and n.endswith('weighted_mean.weights')]
    for n in ns: W[n] = W[n] * 0
    print(VAR, len(ns), 'tensors zeroed')
sys.argv = ['gap.py', 'x', str(N)]
import gap as G, decgrid as D
eo = ENC if VAR in DEC_ONLY else {**ENC, 'ver': VAR}  # 'ver' only names the cache file
files = G.dev(N); t0 = time.time(); eps = []; diff = []
for p, r in files:
    e = G.enc(p, eo); eps.append(Z.lin(e, 'joiner.encoder_proj'))
    if VAR not in DEC_ONLY:
        b = G.enc(p, ENC); diff.append(np.sqrt(((e - b) ** 2).mean() / (b * b).mean()))
        print(os.path.basename(p), f'enc_out relative change {diff[-1]:.3f} ({time.time() - t0:.0f} s)', flush=True)
        assert diff[-1] > 0, 'no effect: stale cache?'
for v in VS:
    hyp = [G.text(D.greedy(ep, v)) for ep in eps]; tag = VAR if v == BEST else VAR + '_' + '_'.join(v.values())
    if N == 50: G.save('abl_' + tag, dict(v=v, enc_change=float(np.mean(diff)) if diff else 0.0, hyp={os.path.basename(p): h for (p, r), h in zip(files, hyp)}))
    print(tag, f'done ({time.time() - t0:.0f} s)', hyp[:1], flush=True)
