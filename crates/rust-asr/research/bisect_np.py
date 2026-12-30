# RESEARCH 3.12 step 3, our side in numpy (phone): greedy text with the same tensors zeroed as in tzfpatch.py's copies.
import sys, os, json
sys.argv = ['gap.py', 'x', '50']
import gap as G, numpy as np
name = os.environ['VAR']; dec, enc = dict(G.DEC_OLD), dict(G.ENC_OLD)
if name == 'gate0': dec['conv2'] = 'off'
if name == 'langdec0': dec['lang_dec'] = 'none'
if name == 'langemb0': enc['lang_embed'] = False
if name == 'wm0':
    for k in G.W:
        if k.endswith('weighted_mean.weights'): G.W[k] = G.W[k] * 0
    enc['wm0'] = True  # only the cache key
hyp = [G.text(G.greedy(G.enc(p, enc), dec)) for p, r in G.dev()]
G.save('bisect_np_' + name, dict(hyp=hyp, files=[os.path.basename(p) for p, r in G.dev()]))
print(name, G.corpus([(r, h) for (p, r), h in zip(G.dev(), hyp)]))
