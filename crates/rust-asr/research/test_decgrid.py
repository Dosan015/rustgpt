# decgrid.py on a random model with a planted decoder: the grid must return the planted variant. No checkpoint needed.
import json, os, sys, tempfile
import numpy as np
from collections import Counter
rng = np.random.default_rng(0); V = 60; d = tempfile.mkdtemp()
N = lambda *s, k=1.0: (k * rng.standard_normal(s)).astype(np.float32)
T = {'decoder.embedding.weight': N(V, 512, k=.7), 'decoder.conv.weight': N(512, 4, 3, k=.35), 'decoder.conv2_in.weight': N(512, 512, k=.3), 'decoder.conv2_in.bias': N(512, k=.5),
     'decoder.conv2_dw.weight': N(512, 1, 4, k=.7), 'decoder.conv2_dw.bias': N(512, k=.3), 'decoder.conv2_out.weight': N(512, 256, k=.7), 'decoder.conv2_gate.g': np.array(-.0074, np.float32),
     'lang_dec.weight': N(2, 512, k=.5), 'joiner.encoder_proj.weight': N(512, 512, k=.05), 'joiner.encoder_proj.bias': N(512, k=.1), 'joiner.decoder_proj.weight': N(512, 512, k=.04),
     'joiner.decoder_proj.bias': N(512, k=.1), 'joiner.output_linear.weight': N(V, 512, k=.5), 'joiner.output_linear.bias': N(V), 'joiner.duration_linear.weight': N(5, 512, k=.2), 'joiner.duration_linear.bias': N(5)}
h, off = {}, 0
for k, v in T.items(): h[k] = dict(dtype='F32', shape=list(v.shape), data_offsets=[off, off + v.nbytes]); off += v.nbytes
h = json.dumps(h).encode()
with open(d + '/model.safetensors', 'wb') as f: f.write(len(h).to_bytes(8, 'little') + h + b''.join(v.tobytes() for v in T.values()))
json.dump([str(i) for i in range(V)], open(d + '/tokens.json', 'w'))
json.dump({'runtime_config': {f'{k}.{i}': 1 for k in ('encoder_dim', 'num_encoder_layers', 'downsampling_factor') for i in range(4)}}, open(d + '/config.json', 'w'))
os.makedirs(d + '/tokenizer'); open(d + '/tokenizer/tokenizer.vocab', 'w').write('a\t0\n')
os.environ['ASR_MODEL'] = d
import decgrid as D, rnnt as R
y = list(rng.integers(1, V, 12))
same = lambda v, o: float(np.abs(D.states(y, v) - R.dec_states(y, o)).max())
B = dict(start='blank', lang_dec='out')
for v, o in ((D.BASE, B), ({**D.BASE, 'place': 'first'}, {**B, 'order': 'conv2_first'}), ({**D.BASE, 'glu': 'ba'}, {**B, 'glu': 'ba'}), ({**D.BASE, 'place': 'post_late'}, {**B, 'conv2_in': 'pre_relu', 'relu_late': True})):
    e = same(v, o); print(f'same as rnnt.py: {e:.1e} {v}'); assert e < 1e-9
print(len(D.variants()), 'variants')
for plant in (dict(place='post_late', glu='ab', act='glu', lang='pre_relu', pad='sos_dw'), dict(place='par', glu='ba', act='wavenet', lang='emb', pad='sos_thru'), dict(place='first', glu='ab', act='glu', lang='out', pad='sos_dw')):
    data = []
    for _ in range(8):
        ep = D.Z.lin(rng.standard_normal((60, 512)) * 2, 'joiner.encoder_proj'); data.append((ep, D.greedy(ep, plant)))
    rows = D.search(data, log=lambda s: None); b = next(r for r in rows if r['v'] == D.BASE)
    pr = next(i for i, r in enumerate(rows) if r['v'] == plant)
    print('planted', plant, 'rank', pr + 1, 'agree', round(rows[pr]['agree'], 3), '| 2nd', round(rows[1]['agree'], 3), '| base', round(b['agree'], 3), 'tokens', sum(len(y) for _, y in data), flush=True)
    assert pr < 3 and all(rows[0]['v'][k] == plant[k] for k in ('place', 'glu', 'act', 'lang'))  # the two sos_* pads differ only in the first steps
