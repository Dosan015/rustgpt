# Clean-room prototype of the TinyASR kk-ky encoder: every formula here is a hypothesis built from the
# checkpoint's names/shapes/values and icefall's Apache-2.0 Zipformer2; options switch between guesses.
import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import json, numpy as np, st, feats

W = {k: v.astype(np.float64) for k, v in st.load(MODEL + '/model.safetensors').items()}
TOK = json.load(open(MODEL + '/tokens.json'))
CFG = json.load(open(MODEL + '/config.json'))['runtime_config']
DIMS = [CFG[f'encoder_dim.{i}'] for i in range(4)]
LAYERS = [CFG[f'num_encoder_layers.{i}'] for i in range(4)]
DS = [CFG[f'downsampling_factor.{i}'] for i in range(4)]

def swooshR(x): return np.logaddexp(0, x - 1) - 0.08 * x - 0.313261687
def swooshL(x): return np.logaddexp(0, x - 4) - 0.08 * x - 0.035
def silu(x): return x / (1 + np.exp(-x))
def sigmoid(x): return 1 / (1 + np.exp(-x))
ACT = dict(swooshR=swooshR, swooshL=swooshL, silu=silu, relu=lambda x: np.maximum(x, 0), gelu=lambda x: 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3))), none=lambda x: x)

def lin(x, name, bias=True):
    y = x @ W[name + '.weight'].T
    return y + W[name + '.bias'] if bias and name + '.bias' in W else y

def conv2d(x, w, b, stride=(1, 1), pad=((0, 0), (0, 0)), groups=1):
    # x [C, T, F], w [O, C/g, kt, kf]
    x = np.pad(x, ((0, 0), pad[0], pad[1]))
    C, T, F = x.shape; O, cg, kt, kf = w.shape
    To = (T - kt) // stride[0] + 1; Fo = (F - kf) // stride[1] + 1
    out = np.zeros((O, To, Fo))
    og = O // groups
    for g in range(groups):
        xs = x[g * cg:(g + 1) * cg]
        cols = np.stack([xs[:, i:i + stride[0] * To:stride[0], j:j + stride[1] * Fo:stride[1]] for i in range(kt) for j in range(kf)], 1)  # [cg, kt*kf, To, Fo]
        cols = cols.reshape(cg * kt * kf, To * Fo)
        out[g * og:(g + 1) * og] = (w[g * og:(g + 1) * og].reshape(og, -1) @ cols).reshape(og, To, Fo)
    return out + b[:, None, None]

def embed(f, o):
    a = ACT[o.get('embed_act', 'swooshR')]
    x = f[None]  # [1, T, 80]
    x = a(conv2d(x, W['encoder_embed.conv.0.weight'], W['encoder_embed.conv.0.bias'], pad=((0, 0), (1, 1))))
    x = a(conv2d(x, W['encoder_embed.conv.3.weight'], W['encoder_embed.conv.3.bias'], stride=(2, 2)))
    x = a(conv2d(x, W['encoder_embed.conv.5.weight'], W['encoder_embed.conv.5.bias'], stride=(1, 2)))
    c = 'encoder_embed.convnext.'
    tp = o.get('convnext_tpad', (3, 3))
    y = conv2d(x, W[c + 'depthwise_conv.weight'], W[c + 'depthwise_conv.bias'], pad=(tp, (3, 3)), groups=x.shape[0])
    y = np.einsum('oc,ctf->otf', W[c + 'pointwise_conv1.weight'][:, :, 0, 0], y) + W[c + 'pointwise_conv1.bias'][:, None, None]
    y = ACT[o.get('convnext_act', 'swooshL')](y)
    y = np.einsum('oc,ctf->otf', W[c + 'pointwise_conv2.weight'][:, :, 0, 0], y) + W[c + 'pointwise_conv2.bias'][:, None, None]
    x = x + y
    C, T, F = x.shape
    x = x.transpose(1, 0, 2).reshape(T, C * F)
    return lin(x, 'encoder_embed.out')

def rms_norm(x, eps, scale, o, which='in'):
    if o.get('norm_log_scale', False) or o.get(which + '_log', False): scale = np.exp(scale)
    if o.get('norm_eps_inside', True):
        return x * scale / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x * scale / (np.sqrt((x * x).mean(-1, keepdims=True)) + eps)

def attention(h, p, o, ctx=128, h_pre=None):
    # h_pre: the layer input before feed_forward1; with o['qk_from'] == 'pre_ff1' q, k, p come from it, v/s/g from h.
    T = h.shape[0]
    STATS.append(('attn_in_ms', p, float((h*h).mean()), float(W[p+'in_norm.eps']), 0.0))
    def nrm(x): return rms_norm(x, W[p + 'in_norm.eps'], W[p + 'in_norm.scale'], o) if o.get('attn_in_norm', True) else x
    xa = nrm(h)
    xq = nrm(h_pre) if o.get('qk_from', 'post_ff1') == 'pre_ff1' and h_pre is not None else xa
    qkp = lin(xq, p + 'qkp_in_proj')
    H, dq, dp, dv = 4, 48, 4, 64
    q = qkp[:, :H * dq].reshape(T, H, dq); k = qkp[:, H * dq:2 * H * dq].reshape(T, H, dq); pp = qkp[:, 2 * H * dq:].reshape(T, H, dp)
    s = np.einsum('ihd,jhd->hij', q, k)
    if o.get('q_scale', True): s = s * dq ** -0.5
    rel = W[p + 'rel_pos.weight']  # [H, dp, 128]
    pos = np.einsum('ihd,hdr->hir', pp, rel)  # [H, T, 128]
    i = np.arange(T)[:, None]; j = np.arange(T)[None, :]
    dist = i - j
    valid = (dist >= 0) & (dist < ctx)
    s = s + np.take_along_axis(pos, np.clip(dist, 0, 127)[None].repeat(H, 0), 2)
    s = np.where(valid[None], s, -np.inf)
    s = s - s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
    vin = xa if o.get('vg_from_norm', True) else h
    vg = lin(vin, p + 'vg_in_proj')
    order = o.get('vg_order', 'svg')
    parts = dict(zip(order, np.split(vg, 3, -1)))
    v = parts['v'] * (np.tanh(parts['s']) if o.get('s_act', 'tanh') == 'tanh' else sigmoid(parts['s']))
    out = np.einsum('hij,jhd->ihd', a, v.reshape(T, H, dv)).reshape(T, H * dv)
    gact = o.get('g_act', 'none')
    out = out * (ACT[gact](parts['g']) if gact != 'sigmoid' else sigmoid(parts['g']))
    out = weighted_mean(out, W[p + 'weighted_mean.weights'], o.get('attn_wm', 'none'))
    return lin(out, p + 'out_proj')

def weighted_mean(x, w, kind):
    # Hypotheses for `weighted_mean.weights` (one value per channel), all causal (the encoder streams).
    if kind == 'none': return x
    T = x.shape[0]
    if kind in ('cummean', 'cummean_mix'):
        cm = np.cumsum(x, 0) / np.arange(1, T + 1)[:, None]
        return x + w * cm if kind == 'cummean' else x + w * (cm - x)
    if kind == 'ema':  # m_t = a m_(t-1) + (1 - a) x_t, a = sigmoid(w); output x + m
        a = sigmoid(w); m = np.zeros_like(x); acc = np.zeros(x.shape[1])
        for t in range(T): acc = a * acc + (1 - a) * x[t]; m[t] = acc
        return x + m
    raise ValueError(kind)

def conv_module(h, p, o):
    T, D = h.shape
    y = lin(h, p + 'in_proj')
    x, s = y[:, :D], y[:, D:]
    if o.get('conv_glu_swap', False): x, s = s, x
    x = x * sigmoid(s)
    w = W[p + 'depthwise_conv.weight'][:, 0, :]  # [D, K]
    K = w.shape[1]
    xp = np.concatenate([np.zeros((K - 1, D)), x], 0)
    x = sum(xp[k:k + T] * w[:, k] for k in range(K))
    x = ACT[o.get('conv_act', 'swooshR')](x)
    x = weighted_mean(x, W[p + 'weighted_mean.weights'], o.get('conv_wm', 'none'))
    return lin(x, p + 'out_proj')

def ff(h, p, o):
    return lin(ACT[o.get('ff_act', 'swooshL')](lin(h, p + 'in_proj')), p + 'out_proj')

STATS = []
def layer_norm(h, p, o):
    STATS.append(('pre_norm', p, float(np.sqrt((h*h).mean())), float(W[p+'ballast_rms']), float(W[p+'ballast_frames'])))
    kind = o.get('lnorm', 'rms')
    sc, off = W[p + 'scale'], W[p + 'offset']
    if kind == 'none': return h
    r = np.sqrt((h * h).mean(-1, keepdims=True))
    if kind == 'biasnorm_exp': return h / np.sqrt(((h - off) ** 2).mean(-1, keepdims=True)) * np.exp(sc)
    if kind == 'biasnorm': return h / np.sqrt(((h - off) ** 2).mean(-1, keepdims=True)) * sc
    if kind == 'rms_exp': return h / r * np.exp(sc)
    if kind == 'rms': return h / r * sc
    if kind == 'rms_off': return h / (r + off) * sc
    if kind == 'ballast':
        bf, br = W[p + 'ballast_frames'], W[p + 'ballast_rms']
        cs = np.cumsum(r[:, 0] ** 2); n = np.arange(1, len(r) + 1)
        R = np.sqrt((bf * br ** 2 + cs) / (bf + n))[:, None]
        return h / (R + off) * sc
    raise ValueError(kind)

def enc_layer(h, s, l, o):
    p = f'encoder.encoders.{s}.layers.{l}.'
    h0 = h
    h = h + ff(h, p + 'feed_forward1.', o)
    h = h + attention(h, p + 'self_attn.', o, h_pre=h0)
    if p + 'conv_module.in_proj.weight' in W: h = h + conv_module(h, p + 'conv_module.', o)
    if p + 'feed_forward2.in_proj.weight' in W: h = h + ff(h, p + 'feed_forward2.', o)
    return layer_norm(h, p + 'norm.', o)

def encoder(x, o, lang=0, trace=None):
    T = x.shape[0]
    if o.get('lang_embed', True): x = x + W['lang_embed.weight'][lang]
    for s in range(4):
        ds = DS[s]; P = W[f'encoder.encoders.{s}.proj.weight']
        Tp = -(-T // ds) * ds
        xs = np.concatenate([x, np.zeros((Tp - T, x.shape[1]))], 0).reshape(Tp // ds, -1)
        pin = P / np.sqrt(P.shape[1]) if o.get('proj_norm', 'sqrt_in') == 'sqrt_in' else P
        h = xs @ pin.T * W[f'encoder.encoders.{s}.input_scale'][0]
        hs = [h]
        for l in range(LAYERS[s]):
            h = enc_layer(h, s, l, o); hs.append(h)
            if trace is not None: trace.append((s, l, float(np.sqrt((h * h).mean()))))
        rs = W[f'encoder.encoders.{s}.residual_scales']
        comb = o.get('combine', 'rs_sum')
        if comb == 'rs_sum': y = sum(r * hh for r, hh in zip(rs, hs))
        elif comb == 'rs_plus_last': y = h + sum(r * hh for r, hh in zip(rs, hs))
        elif comb == 'rs_delta': y = sum(r * (hh - hs[0]) for r, hh in zip(rs, hs))
        elif comb == 'last': y = h
        else: raise ValueError(comb)
        pb = {'T': P, 'T_sqrt_in': P / np.sqrt(P.shape[1]), 'T_sqrt_out': P / np.sqrt(P.shape[0]), 'pinv': np.linalg.pinv(pin).T}[o.get('back', 'T_sqrt_in')]
        back = (y @ pb).reshape(Tp, -1)[:T]
        x = x + back if o.get('stack_residual', True) else back
    x = rms_norm(x, W['encoder.out_norm.eps'], W['encoder.out_norm.scale'], o, 'out') if o.get('out_norm_first', True) else x
    T2 = T // 2
    out = x[:T2 * 2].reshape(T2, -1)
    if not o.get('out_norm_first', True): out = rms_norm(out, W['encoder.out_norm.eps'], W['encoder.out_norm.scale'], o, 'out')
    return out

def am_decode(e):
    lg = lin(e, 'simple_am_proj')
    ids = lg.argmax(-1)
    out, prev = [], -1
    for t in ids:
        if t != prev and t != 0: out.append(TOK[t])
        prev = t
    return ''.join(out).replace('▁', ' ').strip(), (ids != 0).mean()

def run(path, o, fb=None):
    f = feats.fbank(feats.wav16(path), **(fb or {}))
    tr = []
    e = encoder(embed(f, o), o, trace=tr)
    return am_decode(e), tr
