# RESEARCH 3.12 step 3, 3.14: a copy of the .tzf with unquantised tensors set to 0 (found by their exact f32 bytes).
import sys, os, numpy as np, st
M = os.path.expanduser('~/ext/tinyasr-kk'); SRC = os.path.expanduser('~/ext/tinyasr/models/kk-ky.tzf')
W = st.load(M + '/model.safetensors'); B = bytearray(open(SRC, 'rb').read())
VAR = {'gate0': ['decoder.conv2_gate.g'], 'langdec0': ['lang_dec.weight'], 'langemb0': ['lang_embed.weight'],
       'wm0': [n for n in W if n.endswith('weighted_mean.weights')]}
for s in range(4):  # 3.14: one stack without its contribution (rs), one stack without its weighted means (wm)
    VAR[f'rs{s}'] = [f'encoder.encoders.{s}.residual_scales']
    VAR[f'wmst{s}'] = [n for n in W if n.startswith(f'encoder.encoders.{s}.') and n.endswith('weighted_mean.weights')]
name = sys.argv[1]; out = sys.argv[2]
for n in VAR[name]:
    v = np.asarray(W[n], np.float32).reshape(-1).tobytes(); i = bytes(B).find(v)
    assert i >= 0 and bytes(B).find(v, i + 1) < 0, n
    B[i:i + len(v)] = bytes(len(v))
open(out, 'wb').write(B); print(name, len(VAR[name]), 'tensors zeroed')
