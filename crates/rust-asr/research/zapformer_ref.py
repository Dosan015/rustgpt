# Zapformer encoder in numpy, written from icefall's zapformer recipe (k2-fsa/icefall PR #2082, Apache-2.0:
# egs/librispeech/ASR/zapformer/{subsampling,zapformer,zapformer_modules}.py, commit a9f72760). Same interface as
# proto.py (embed, encoder, lin, am_decode, run), so eqmatch.py and score.py can use it in proto's place.
# Checked against the PyTorch original by test_zapformer_ref.py.
#
# Not in icefall, still hypotheses: lang_embed (options lang_embed, lang_scale), decoder conv2, lang_dec, TDT.
import json, math, os
import numpy as np, st
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
W = {k: v.astype(np.float64) for k, v in st.load(MODEL + '/model.safetensors').items()}
TOK = json.load(open(MODEL + '/tokens.json'))
CFG = json.load(open(MODEL + '/config.json'))['runtime_config']
DIMS = [CFG[f'encoder_dim.{i}'] for i in range(4)]
LAYERS = [CFG[f'num_encoder_layers.{i}'] for i in range(4)]
DS = [CFG[f'downsampling_factor.{i}'] for i in range(4)]
H, DQ, DP, DV = (CFG[k + '.0'] for k in ('num_heads', 'query_head_dim', 'pos_head_dim', 'value_head_dim'))  # 4, 48, 4, 64; equal in all stacks

def sigmoid(x): return 1 / (1 + np.exp(-x))
def silu(x): return x * sigmoid(x)
def swash(x): return 0.25 * np.logaddexp(0, 4 * x - 1) - 0.08 * x - 0.07831542175
def scalar(name): return float(W[name].reshape(-1)[0])

def lin(x, name):
    y = x @ W[name + '.weight'].T
    return y + W[name + '.bias'] if name + '.bias' in W else y

def conv2d(x, name, stride=(1, 1), pad=((0, 0), (0, 0)), depthwise=False):
    # x [C, T, F]; pad ((before, after) in time, (before, after) in frequency)
    w, b = W[name + '.weight'], W[name + '.bias']
    x = np.pad(x, ((0, 0), pad[0], pad[1]))
    kt, kf = w.shape[2:]
    To, Fo = (x.shape[1] - kt) // stride[0] + 1, (x.shape[2] - kf) // stride[1] + 1
    out = np.zeros((w.shape[0], To, Fo))
    for i in range(kt):
        for j in range(kf):
            v = x[:, i:i + stride[0] * To:stride[0], j:j + stride[1] * Fo:stride[1]]
            out += w[:, 0, i, j][:, None, None] * v if depthwise else np.tensordot(w[:, :, i, j], v, 1)
    return out + b[:, None, None]

def embed(f, o={}):
    # f [T, 80] -> [(T - 7) // 2, 256]
    c = 'encoder_embed.convnext.'
    x = swash(conv2d(f[None], 'encoder_embed.conv.0', pad=((0, 0), (1, 1))))
    x = swash(conv2d(x, 'encoder_embed.conv.3', stride=(2, 2)))
    x = swash(conv2d(x, 'encoder_embed.conv.5', stride=(1, 2)))
    # icefall pads (6, 0) for a causal model; RESEARCH.md F7 (centre tap largest) suggests (3, 3): test both
    y = conv2d(x, c + 'depthwise_conv', pad=((6, 0) if o.get('embed_causal', False) else (3, 3), (3, 3)), depthwise=True)
    x = x + conv2d(swash(conv2d(y, c + 'pointwise_conv1')), c + 'pointwise_conv2')
    return o.get('embed_scale', 0.15) * lin(x.transpose(1, 0, 2).reshape(x.shape[1], -1), 'encoder_embed.out')

def rms_norm(x, p):  # eps is squared
    return x * scalar(p + 'scale') / np.sqrt((x * x).mean(-1, keepdims=True) + scalar(p + 'eps') ** 2)

def seq_norm(x, p):
    # RMS over channels and all frames so far, plus 100 * ballast_frames virtual frames of RMS ballast_rms
    n = 100 * abs(scalar(p + 'ballast_frames'))
    stats = np.cumsum((x * x).mean(-1)) + n * scalar(p + 'ballast_rms') ** 2
    r = np.sqrt((n + np.arange(1, len(x) + 1)) / stats)[:, None]
    return x * (scalar(p + 'scale') * r + scalar(p + 'offset'))

def cum_mean(x, p):
    return np.cumsum(x, 0) / np.arange(1, len(x) + 1)[:, None] * W[p + 'weighted_mean.weights']

BASIS = {}
def rel_basis(T, nf=64, low=0.001):
    # t = source - target from -(T - 1) to T - 1: [2T - 1, 2 nf], cosine parts then sine parts
    if T not in BASIS:
        C = math.pi * (np.exp(np.linspace(math.log(low), math.log(1 + low), nf)) - low); C[0] = 0
        d = np.diff(C); L, R = np.r_[d[:1], d], np.r_[d, d[-1:]]
        t = np.arange(-(T - 1), T, dtype=np.float64)[:, None]
        t2 = np.where(t == 0, 1, t * t); s = 0.5 * (L + R)
        a, r, l = C * t, (C - R) * t, (C + L) * t
        re = np.where(t == 0, s, (np.cos(a) - np.cos(r)) / (R * t2) + (np.cos(a) - np.cos(l)) / (L * t2))
        im = np.where(t == 0, 0, (np.sin(a) - np.sin(r)) / (R * t2) + (np.sin(a) - np.sin(l)) / (L * t2))
        BASIS[T] = np.concatenate([re / s, im / s], 1)
    return BASIS[T]

def attention(x_qkp, x_vg, p, mask):
    T = len(x_qkp)
    y = lin(rms_norm(x_qkp, p + 'in_norm.'), p + 'qkp_in_proj')
    q, k, pos = np.split(y, [H * DQ, 2 * H * DQ], 1)
    q, k, pos = q.reshape(T, H, DQ), k.reshape(T, H, DQ), pos.reshape(T, H, DP)
    s = np.einsum('ihd,jhd->hij', q, k, optimize=True) * DQ ** -0.5
    table = np.einsum('ihd,hdt->hit', pos, W[p + 'rel_pos.weight'] @ rel_basis(T).T, optimize=True)
    i = np.arange(T)
    s += table[:, i[:, None], i[None] - i[:, None] + T - 1]
    if mask is not None: s = np.where(mask, -1000.0, s)
    a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    v, g_in, g_out = np.split(lin(x_vg, p + 'vg_in_proj'), 3, 1)  # no norm on this input
    v = v * sigmoid(g_in)
    out = np.einsum('hij,jhd->ihd', a, v.reshape(T, H, DV), optimize=True).reshape(T, -1)
    return lin((out + cum_mean(v, p)) * sigmoid(g_out), p + 'out_proj')

CONV_IN = 3.0  # conv input scale (gap.py sets it for the RESEARCH 3.11 check)
def conv_module(x, p):
    x, g = np.split(lin(CONV_IN * x, p + 'in_proj'), 2, 1)
    w = W[p + 'depthwise_conv.weight'][:, 0]; K = w.shape[1]; T = len(x)
    xp = np.concatenate([np.zeros((K - 1, x.shape[1])), x])
    y = sum(xp[k:k + T] * w[:, k] for k in range(K))
    return lin(silu((y + cum_mean(x, p)) * sigmoid(g)), p + 'out_proj')  # the gate comes after the convolution

def ff(x, p): return lin(silu(lin(x, p + 'in_proj')), p + 'out_proj')

def enc_layer(x, s, l, mask=None):
    p = f'encoder.encoders.{s}.layers.{l}.'
    h = x + ff(x, p + 'feed_forward1.')
    h = h + attention(x, h, p + 'self_attn.', mask)  # q, k, p from the layer input; v and gates after ff1
    if p + 'conv_module.in_proj.weight' in W:
        h = h + conv_module(h, p + 'conv_module.')
        h = h + ff(h, p + 'feed_forward2.')
    return np.clip(seq_norm(x + 0.25 * (h - x), p + 'norm.'), -5, 5)

def encoder(x, o={}, lang=0, trace=None):
    # x [T, 256] at 50 Hz -> [ceil(T / 2), 512]. o['chunk'], o['left']: attention chunk and left context in 50 Hz frames
    T0 = len(x)
    if o.get('lang_embed', True) and 'lang_embed.weight' in W: x = x + o.get('lang_scale', 1.0) * W['lang_embed.weight'][lang]
    m = max(DS); x = np.concatenate([x, np.repeat(x[-1:], -T0 % m, 0)])
    chunk, mask = o.get('chunk', -1), None
    if chunk > 0:
        c = np.arange(len(x)) // chunk; left = o.get('left', 128)
        n = 10 ** 6 if left < 0 else max(1, left // chunk)
        mask = (c[None] > c[:, None]) | (c[None] < c[:, None] - n)
    global CONV_IN
    CONV_IN = o.get('conv_in', 3.0)
    for s in range(4):
        ds, e = DS[s], f'encoder.encoders.{s}.'
        P = W[e + 'proj.weight']; P = P * (P.shape[1] ** -0.5 / 0.3)
        xs = x.reshape(len(x) // ds, -1)
        h0 = xs @ P.T; h = scalar(e + 'input_scale') * h0
        rs = W[e + 'residual_scales']; y = rs[0] * h0  # rs[0] is on the input before input_scale
        for l in range(LAYERS[s]):
            h = enc_layer(h, s, l, None if mask is None else mask[::ds, ::ds]); y = y + rs[l + 1] * h
            if trace is not None: trace.append((s, l, float(np.sqrt((h * h).mean()))))
        x = (xs + y @ P).reshape(len(x), -1)
        if 'on_stack' in o: o['on_stack'](s, x)  # gen_asr_fixture.py
    return rms_norm(x.reshape(len(x) // 2, -1)[:(T0 + 1) // 2], 'encoder.out_norm.')  # over the joined 512 channels

def am_decode(e):
    ids = lin(e, 'simple_am_proj').argmax(-1)
    out = [TOK[t] for i, t in enumerate(ids) if t != 0 and (i == 0 or t != ids[i - 1])]
    return ''.join(out).replace('▁', ' ').strip(), (ids != 0).mean()

def run(path, o={}, fb=None):
    import feats
    tr = []; e = encoder(embed(feats.fbank(feats.wav16(path), **(fb or {})), o), o, trace=tr)
    return am_decode(e), tr
