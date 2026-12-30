# Fixtures for model_test.rs from the numpy f64 port in research/ (RESEARCH.md 3.15).
#   python3 gen_asr_fixture.py tiny              writes tiny_asr/ here: a random model and its values (in the repository)
#   python3 gen_asr_fixture.py real WAV OUT [S]  the checkpoint in $ASR_MODEL on the first S (3) seconds of WAV (not in the repository); prints the text
# trace.safetensors: "audio", then the output of every module under the name of its weights, "fbank", "embed", "stack.S",
# "encoder", "decoder" (states after each prefix of "tokens"), "joiner.tokens"/"joiner.durations" (u = 0..; frame u·7 % T).
import json, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + '/../../research')
MODE = sys.argv[1]; OUT = sys.argv[3] if MODE == 'real' else None; TINY = HERE + '/tiny_asr'

def save(path, d):
    h, o = {}, 0; d = {k: np.asarray(v, np.float32) for k, v in d.items()}
    for k, v in d.items(): h[k] = dict(dtype='F32', shape=list(v.shape), data_offsets=[o, o + v.nbytes]); o += v.nbytes
    j = json.dumps(h).encode(); j += b' ' * (-len(j) % 8)
    with open(path, 'wb') as f: f.write(struct.pack('<Q', len(j)) + j); [f.write(v.tobytes()) for v in d.values()]

def tiny():
    os.makedirs(TINY, exist_ok=True); r = np.random.default_rng(7); w = {}
    D, L, DS = [8, 12, 16, 12], [2, 1, 2, 1], [1, 2, 4, 2]; H, Q, P, V = 2, 4, 2, 4; J, VOC = 16, 24
    def n(name, *s, std=None): w[name] = r.normal(0, std or (1 / np.sqrt(np.prod(s[1:])) if len(s) > 1 else 0.1), s)
    def lin(name, i, o, bias=True): n(name + '.weight', o, i); bias and n(name + '.bias', o)
    c = 'encoder_embed.'
    for k, s in (('conv.0', (2, 1, 3, 3)), ('conv.3', (3, 2, 3, 3)), ('conv.5', (4, 3, 3, 3)), ('convnext.depthwise_conv', (4, 1, 7, 7)),
                 ('convnext.pointwise_conv1', (12, 4, 1, 1)), ('convnext.pointwise_conv2', (4, 12, 1, 1))): n(c + k + '.weight', *s); n(c + k + '.bias', s[0])
    lin(c + 'out', 4 * 19, D[0]); w[c + 'out.weight'] *= 3; n('lang_embed.weight', 3, D[0]); n('lang_dec.weight', 3, J)
    for s in range(4):
        e = f'encoder.encoders.{s}.'; d = D[s]; n(e + 'proj.weight', d, D[0] * DS[s], std=0.35); w[e + 'input_scale'] = np.array([1.3])
        w[e + 'residual_scales'] = np.r_[-0.5, r.normal(0, 0.1, L[s] - 1), 0.6]
        for l in range(L[s]):
            p = f'{e}layers.{l}.'; a = p + 'self_attn.'
            for f in ('feed_forward1.', 'feed_forward2.') if s != 2 else ('feed_forward1.',): lin(p + f + 'in_proj', d, 2 * d); lin(p + f + 'out_proj', 2 * d, d)
            lin(a + 'qkp_in_proj', d, H * (2 * Q + P)); w[a + 'qkp_in_proj.weight'] *= 3; lin(a + 'vg_in_proj', d, 3 * H * V); lin(a + 'out_proj', H * V, d)
            n(a + 'rel_pos.weight', H, P, 128, std=0.3); n(a + 'weighted_mean.weights', H * V, std=0.5)
            w[a + 'in_norm.scale'] = np.array(0.9); w[a + 'in_norm.eps'] = np.array(0.1)
            if s != 2:
                m = p + 'conv_module.'; lin(m + 'in_proj', d, 2 * d); lin(m + 'out_proj', d, d); n(m + 'depthwise_conv.weight', d, 1, 31); n(m + 'weighted_mean.weights', d, std=0.5)
            for k, v in dict(scale=0.7, offset=0.3, ballast_rms=0.6, ballast_frames=[0.02, -1.5][l % 2]).items(): w[p + 'norm.' + k] = np.array(v)
    w['encoder.out_norm.scale'] = np.array(1.2); w['encoder.out_norm.eps'] = np.array(0.2)
    n('decoder.embedding.weight', VOC, J, std=0.5); n('decoder.conv.weight', J, 4, 3); lin('decoder.conv2_in', J, J)
    n('decoder.conv2_dw.weight', J, 1, 4); n('decoder.conv2_dw.bias', J); lin('decoder.conv2_out', J // 2, J, False); w['decoder.conv2_gate.g'] = np.array(-0.8)
    lin('joiner.encoder_proj', 2 * D[0], J); lin('joiner.decoder_proj', J, J); w['joiner.encoder_proj.weight'] *= 4
    lin('joiner.output_linear', J, VOC); w['joiner.output_linear.weight'] *= 4; lin('joiner.duration_linear', J, 5); w['joiner.duration_linear.weight'] *= 4
    save(TINY + '/model.safetensors', w)
    rc = {f'{k}.{s}': v[s] if isinstance(v, list) else v for k, v in dict(encoder_dim=D, num_encoder_layers=L, downsampling_factor=DS, num_heads=H, query_head_dim=Q,
          value_head_dim=V, pos_head_dim=P, cnn_module_kernel=[31, 31, 0, 31]).items() for s in range(4)}
    json.dump(dict(architecture='zapformer', runtime_config=dict(n_stacks=4, output_downsampling_factor=2, context=6, dec_conv2_k=4, n_langs=2, shared=VOC, **rc),
                   text_config={'lang.0': 'kk', 'lang.1': 'ky'}), open(TINY + '/config.json', 'w'), indent=1)
    json.dump(['<blk>', '<sos/eos>', '<unk>', '▁', '.', '"'] + ['▁' * (i % 3 == 0) + 'абвгдеёжзийклмнопр'[i] for i in range(VOC - 6)], open(TINY + '/tokens.json', 'w'), ensure_ascii=False)
    t = np.arange(16000 * 1.5) / 16000; return 0.2 * np.sin(2 * np.pi * (300 + 900 * t) * t) * (1 + np.sin(9 * t)) + r.normal(0, 0.02, len(t))

audio = tiny() if MODE == 'tiny' else None
if MODE == 'tiny': os.environ['ASR_MODEL'] = TINY
os.environ['ASR_CACHE'] = os.environ.get('TMPDIR', '/tmp') + '/asr-fixture-cache'
# score.py reads the tokenizer (not needed here) and the tiny model has none
import types; sys.modules['score'] = types.SimpleNamespace(tokenize=None)
import zapformer_ref as Z, feats
if audio is None: audio = feats.wav16(sys.argv[2])[:int(16000 * float(sys.argv[4] if len(sys.argv) > 4 else 3))]
audio = np.asarray(audio, np.float32); T = {'audio': audio}
def wrap(fn, key=lambda p: p):
    f = getattr(Z, fn)
    def g(*a, **k):
        y = f(*a, **k); name = next(x for x in a if isinstance(x, str)); T[key(name).rstrip('.')] = y; return y
    setattr(Z, fn, g)
wrap('conv2d'); wrap('ff'); wrap('attention'); wrap('conv_module'); wrap('seq_norm'); wrap('rms_norm')
el, tr = Z.enc_layer, []
def layer(x, s, l, mask=None): y = el(x, s, l, mask); T[f'encoder.encoders.{s}.layers.{l}'] = y; return y
Z.enc_layer = layer
T['fbank'] = feats.fbank(audio.astype(np.float64)); T['embed'] = Z.embed(T['fbank']); enc = Z.encoder(T['embed'], dict(on_stack=lambda s, x: T.update({f'stack.{s}': x}))); T['encoder'] = enc
sys.argv = ['gap.py', 'x', '0']
import gap as G
y = G.greedy(enc); b = G.beam_search(enc); toks = (y + [5, 4, 3, 9, 8, 7, 6, 2])[:12] if MODE == 'tiny' else y
T['tokens'] = toks; T['greedy'], T['beam4'] = (y, b) if y and b else ([-1], [-1])
st = np.stack([G.R.decoder(toks[:u], {}) for u in range(len(toks) + 1)]); T['decoder'] = st
f = np.arange(len(st)) * 7 % len(enc); hid = np.tanh(Z.lin(enc[f], 'joiner.encoder_proj') + Z.lin(st, 'joiner.decoder_proj'))
T['joiner.tokens'], T['joiner.durations'] = Z.lin(hid, 'joiner.output_linear'), Z.lin(hid, 'joiner.duration_linear')
if MODE == 'tiny': T.pop('encoder_embed.conv.0')
save(TINY + '/trace.safetensors' if MODE == 'tiny' else OUT, T)
print(len(T), 'tensors; frames', len(enc), 'greedy', y, G.text(y), '| beam4', b, G.text(b))
print({k: float(np.sqrt((np.asarray(v) ** 2).mean()).round(3)) for k, v in T.items() if k.count('.') <= 2})
