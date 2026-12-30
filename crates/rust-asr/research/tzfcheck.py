# RESEARCH 3.12 step 1: does the binary's .tzf hold the same model as model.safetensors? Search the f32 bytes of
# unquantised scalars/vectors of the checkpoint in the .tzf file (exact byte match, then f16 and bf16 forms).
import os, sys, numpy as np, st
M = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
TZF = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/ext/tinyasr/models/kk-ky.tzf')
W = st.load(M + '/model.safetensors'); B = open(TZF, 'rb').read()
def find(name):
    v = np.asarray(W[name], np.float32).reshape(-1)
    out = {}
    for kind, b in [('f32', v.tobytes()), ('f16', v.astype(np.float16).tobytes()),
                    ('bf16', (v.view(np.uint32) >> 16).astype(np.uint16).tobytes())]:
        k = b[:64]; out[kind] = B.count(k) if len(k) >= 4 else 0
        if out[kind]: out['at_' + kind] = B.find(k)
    return v.size, out
names = [n for n in W if any(s in n for s in ['out_norm', 'conv2_gate', 'residual_scales', 'input_scale', 'ballast',
         'norm.scale', 'norm.offset', 'norm.eps', 'lang_embed', 'lang_dec', 'weighted_mean', 'bias'])]
hit = miss = 0
for n in sorted(names):
    size, r = find(n); ok = any(r.get(k) for k in ['f32', 'f16', 'bf16'])
    hit += ok; miss += not ok
    if not ok or 'encoders.0.layers.0' in n or 'out_norm' in n or 'gate' in n or 'lang' in n or 'residual_scales' in n:
        print(f'{n} [{size}] {r} {np.asarray(W[n]).reshape(-1)[:3]}')
print('found', hit, 'missing', miss, 'of', len(names))
full = 0
for n in sorted(names):
    v = np.asarray(W[n], np.float32).reshape(-1).tobytes(); i = B.find(v[:64])
    full += i >= 0 and B[i:i + len(v)] == v
print('whole tensor equal:', full)
# the quantised matrices: how many bytes remain for them (f32 checkpoint 275 MB, .tzf 42 MB)
print('tzf bytes', len(B))
