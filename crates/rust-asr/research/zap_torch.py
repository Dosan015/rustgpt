# RESEARCH 3.12: the numpy port (zapformer_ref.py encoder + rnnt.py decoder/joiner, gap.py TDT lattice) in PyTorch f64,
# with a gain g (1.0) at every site, so one forward + backward gives d(REF LL/token)/dg for all sites (stationarity test).
# Defaults equal the numpy port: chunk 16 / left 128, start blank, lang_dec after conv2, joiner x 1, durations {0..4}.
# check() compares the encoder output and the LL with the numpy port.
import math, os, sys
import numpy as np, torch
import torch.nn.functional as F
import torch.utils.checkpoint
import zapformer_ref as Z
torch.set_default_dtype(torch.float64)
W = {k: torch.from_numpy(np.asarray(v, np.float64)) for k, v in Z.W.items()}
DS, LAYERS = Z.DS, Z.LAYERS
H, DQ, DP, DV = Z.H, Z.DQ, Z.DP, Z.DV
NEG = -1e30

GAINS = {}
def g(name):
    if name not in GAINS: GAINS[name] = torch.tensor(1.0, requires_grad=True)
    return GAINS[name]
def sc(name): return float(Z.scalar(name))
def lin(x, name):
    y = x @ W[name + '.weight'].T
    return y + W[name + '.bias'] if name + '.bias' in W else y
def swash(x): return 0.25 * F.softplus(4 * x - 1) - 0.08 * x - 0.07831542175
def swashL(x): return 0.25 * F.softplus(4 * x - 4) - 0.08 * x - 0.00875
OPT = {}  # formula options (step 5): 'cnx_act': 'swash' | 'swashL'

def conv(x, name, stride=(1, 1), pad=(0, 0, 0, 0), groups=1):
    # x [1, C, T, F]; pad (f_before, f_after, t_before, t_after)
    return F.conv2d(F.pad(x, pad), W[name + '.weight'], W[name + '.bias'], stride=stride, groups=groups)

def embed(f):
    x = torch.from_numpy(f)[None, None]
    x = swash(conv(x, 'encoder_embed.conv.0', pad=(1, 1, 0, 0)))
    x = swash(conv(x, 'encoder_embed.conv.3', stride=(2, 2)))
    x = swash(conv(x, 'encoder_embed.conv.5', stride=(1, 2)))
    c = 'encoder_embed.convnext.'
    y = conv(x, c + 'depthwise_conv', pad=(3, 3, 3, 3), groups=x.shape[1])
    act = swashL if OPT.get('cnx_act') == 'swashL' else swash
    x = x + g('convnext') * conv(act(conv(y, c + 'pointwise_conv1')), c + 'pointwise_conv2')
    x = x[0].permute(1, 0, 2).reshape(x.shape[2], -1)
    return 0.15 * g('embed') * lin(x, 'encoder_embed.out')

def rms_norm(x, p, eps_gain=None):
    eps = sc(p + 'eps') * (eps_gain if eps_gain is not None else 1.0)
    return x * sc(p + 'scale') / torch.sqrt((x * x).mean(-1, keepdim=True) + eps ** 2)

def seq_norm(x, p, s):
    n = 100 * abs(sc(p + 'ballast_frames')) * g(f'norm.ballast_frames.s{s}')
    stats = torch.cumsum((x * x).mean(-1), 0) + n * sc(p + 'ballast_rms') ** 2
    r = torch.sqrt((n + torch.arange(1, len(x) + 1)) / stats)[:, None]
    return x * (sc(p + 'scale') * g(f'norm.scale.s{s}') * r + sc(p + 'offset') * g(f'norm.offset.s{s}'))

def cum_mean(x, p):
    return torch.cumsum(x, 0) / torch.arange(1, len(x) + 1)[:, None] * W[p + 'weighted_mean.weights']

def attention(xq, xv, p, mask, s):
    T = len(xq)
    y = lin(rms_norm(xq, p + 'in_norm.'), p + 'qkp_in_proj')
    q, k, pos = y[:, :H * DQ], y[:, H * DQ:2 * H * DQ], y[:, 2 * H * DQ:]
    q, k, pos = q.reshape(T, H, DQ), k.reshape(T, H, DQ), pos.reshape(T, H, DP)
    sco = torch.einsum('ihd,jhd->hij', q, k) * DQ ** -0.5 * g(f'qk.s{s}')
    table = torch.einsum('ihd,hdt->hit', pos, W[p + 'rel_pos.weight'] @ torch.from_numpy(Z.rel_basis(T)).T)
    i = torch.arange(T)
    sco = sco + g(f'rel_pos.s{s}') * table[:, i[:, None], i[None] - i[:, None] + T - 1]
    if mask is not None: sco = sco.masked_fill(mask, -1000.0)
    a = torch.softmax(sco, -1)
    v, gi, go = lin(xv, p + 'vg_in_proj').chunk(3, 1)
    v = v * torch.sigmoid(gi)
    out = torch.einsum('hij,jhd->ihd', a, v.reshape(T, H, DV)).reshape(T, -1)
    return lin((out + g(f'attn_wm.s{s}') * cum_mean(v, p)) * torch.sigmoid(go), p + 'out_proj')

def conv_module(x, p, s):
    x, gt = lin(3.0 * g(f'conv_in.s{s}') * x, p + 'in_proj').chunk(2, 1)
    w = W[p + 'depthwise_conv.weight'][:, 0]; K = w.shape[1]; T = len(x)
    xp = torch.cat([torch.zeros(K - 1, x.shape[1]), x])
    y = sum(xp[k:k + T] * w[:, k] for k in range(K))
    return lin(F.silu((y + g(f'conv_wm.s{s}') * cum_mean(x, p)) * torch.sigmoid(gt)), p + 'out_proj')

def ff(x, p): return lin(F.silu(lin(x, p + 'in_proj')), p + 'out_proj')

def enc_layer(x, s, l, mask):
    p = f'encoder.encoders.{s}.layers.{l}.'
    h = x + g(f'ff1.s{s}') * ff(x, p + 'feed_forward1.')
    h = h + g(f'attn.s{s}') * attention(x, h, p + 'self_attn.', mask, s)
    if p + 'conv_module.in_proj.weight' in W:
        h = h + g(f'conv.s{s}') * conv_module(h, p + 'conv_module.', s)
        h = h + g(f'ff2.s{s}') * ff(h, p + 'feed_forward2.')
    return torch.clamp(seq_norm(x + 0.25 * g(f'layer_res.s{s}') * (h - x), p + 'norm.', s), -5, 5)

def encoder(x, chunk=16, left=128, lang=0):
    T0 = len(x)
    x = x + g('lang_embed') * W['lang_embed.weight'][lang]
    m = max(DS); x = torch.cat([x, x[-1:].repeat(-T0 % m, 1)])
    mask = None
    if chunk > 0:
        c = torch.arange(len(x)) // chunk; n = 10 ** 6 if left < 0 else max(1, left // chunk)
        mask = (c[None] > c[:, None]) | (c[None] < c[:, None] - n)
    for s in range(4):
        ds, e = DS[s], f'encoder.encoders.{s}.'
        P = W[e + 'proj.weight']; P = P * (P.shape[1] ** -0.5 / 0.3)
        xs = x.reshape(len(x) // ds, -1)
        h0 = xs @ P.T; h = sc(e + 'input_scale') * g(f'input_scale.s{s}') * h0
        rs = W[e + 'residual_scales']; y = rs[0] * g(f'rs0.s{s}') * h0
        for l in range(LAYERS[s]):
            h = enc_layer(h, s, l, None if mask is None else mask[::ds, ::ds]); y = y + rs[l + 1] * h
        x = (xs + g(f'proj_back.s{s}') * (y @ P)).reshape(len(x), -1)
    return rms_norm(x.reshape(len(x) // 2, -1)[:(T0 + 1) // 2], 'encoder.out_norm.', g('out_norm.eps'))

CTX1, CTX2 = W['decoder.conv.weight'].shape[2], W['decoder.conv2_dw.weight'].shape[2]
NCTX = CTX1 + CTX2 - 1
def decoder(y, lang=0):
    # decoder output after each prefix y[:u], u = 0..U (start blank: empty context = token 0); = rnnt.dec_states
    seq = torch.tensor([0] * NCTX + list(y))
    e = W['decoder.embedding.weight'][seq] * g('dec.embedding')
    first = OPT.get('order') == 'conv2_first'
    if first:  # RESEARCH 3.12: the gated conv2 residual on the embeddings, then conv1 and ReLU
        a = e @ W['decoder.conv2_in.weight'].T + g('dec.conv2_in.bias') * W['decoder.conv2_in.bias']
        dw = W['decoder.conv2_dw.weight'][:, 0, :]
        a = sum(a[k:k + len(a) - CTX2 + 1] * dw[:, k] for k in range(CTX2)) + g('dec.conv2_dw.bias') * W['decoder.conv2_dw.bias']
        a = a[:, :256] * torch.sigmoid(a[:, 256:])
        e = e[CTX2 - 1:] + sc('decoder.conv2_gate.g') * g('dec.conv2_branch') * (a @ W['decoder.conv2_out.weight'].T)
    w = W['decoder.conv.weight']; G = 512 // w.shape[1]
    h = F.conv1d(e.T[None], w, groups=G)[0].T  # [U + NCTX - CTX1 + 1, 512]
    if first:
        h = torch.relu(h) + (g('dec.lang_dec') * W['lang_dec.weight'][lang] if OPT.get('lang_dec', 'out') == 'out' else 0)
        return lin(h, 'joiner.decoder_proj') * g('joiner.decoder_proj')
    pre = h
    h = torch.relu(h)
    c2in = {'relu': h, 'pre_relu': pre, 'emb': e[CTX1 - 1:]}[OPT.get('conv2_in', 'relu')]
    a = c2in @ W['decoder.conv2_in.weight'].T + g('dec.conv2_in.bias') * W['decoder.conv2_in.bias']
    dw = W['decoder.conv2_dw.weight'][:, 0, :]
    if OPT.get('dw_rev'): dw = dw.flip(1)
    a = sum(a[k:k + len(a) - CTX2 + 1] * dw[:, k] for k in range(CTX2)) + g('dec.conv2_dw.bias') * W['decoder.conv2_dw.bias']
    act = {'sigmoid': torch.sigmoid, 'silu': F.silu, 'one': lambda z: torch.ones_like(z)}[OPT.get('glu_act', 'sigmoid')]
    a = a[:, :256] * act(a[:, 256:]) if OPT.get('glu', 'ab') == 'ab' else a[:, 256:] * act(a[:, :256])
    b = a @ W['decoder.conv2_out.weight'].T
    ld = g('dec.lang_dec') * W['lang_dec.weight'][lang]
    where = OPT.get('lang_dec', 'out')
    h = h[CTX2 - 1:]
    if where == 'before_conv2': h = h + ld
    h = h + sc('decoder.conv2_gate.g') * g('dec.conv2_branch') * b
    if where == 'out': h = h + ld
    d = lin(h, 'joiner.decoder_proj') * g('joiner.decoder_proj')
    if where == 'after_proj': d = d + ld  # needs width 512 (checked by the caller)
    return d

DURS = (0, 1, 2, 3, 4)
def ll(e, y, lang=0):
    # TDT log P(y | e) (sum over alignments, ends at (T, U)), as gap.lattice; joiner x 1
    U, T = len(y), len(e)
    ep = lin(e, 'joiner.encoder_proj') * g('joiner.encoder_proj'); dp = decoder(y, lang)
    yy = torch.tensor(y, dtype=torch.long)
    gt, gd = g('logits.token'), g('logits.duration')
    def block(epb, dp, gt, gd):  # frames of one block; recomputed in backward (memory: T x U x 3104)
        hid = torch.tanh(epb[:, None] + dp[None])
        lo = gt * lin(hid, 'joiner.output_linear'); lz = torch.logsumexp(lo, -1)
        em = torch.gather(lo[:, :U], 2, yy[None, :, None].expand(len(epb), U, 1))[..., 0] - lz[:, :U]
        dl = gd * lin(hid, 'joiner.duration_linear')
        return lo[..., 0] - lz, em, dl - torch.logsumexp(dl, -1, keepdim=True)
    B = max(1, 2048 // (U + 1)); parts = []
    for t0 in range(0, T, B):
        parts.append(torch.utils.checkpoint.checkpoint(block, ep[t0:t0 + B], dp, gt, gd, use_reentrant=False))
    blank, emit, dur = (torch.cat([p[i] for p in parts]) for i in range(3))
    inc = [[] for _ in range(T + max(DURS) + 1)]
    inc[0].append(torch.cat([torch.zeros(1), torch.full((U,), NEG)]))
    j0 = DURS.index(0)
    for t in range(T):
        b = torch.logsumexp(torch.stack(inc[t]), 0)
        c = emit[t] + dur[t, :U, j0]  # duration-0 token: (t, u) -> (t, u + 1)
        C = torch.cat([torch.zeros(1), torch.cumsum(c, 0)])
        a = C + torch.logcumsumexp(b - C, 0)
        for j, d in enumerate(DURS):
            if d == 0: continue
            tok = torch.cat([torch.full((1,), NEG), a[:-1] + emit[t] + dur[t, :U, j]])
            blk = a + blank[t] + dur[t, :, j]
            inc[t + d].append(torch.logaddexp(tok, blk))
    return torch.logsumexp(torch.stack(inc[T]), 0)[U]

def check(n=1):
    import gap as G
    for p, r in G.dev(n):
        import feats
        e_np = Z.encoder(Z.embed(feats.fbank(feats.wav16(p)), G.ENC_OLD), G.ENC_OLD)
        e = encoder(embed(feats.fbank(feats.wav16(p))))
        y = G.toks(r)
        print('encoder max |diff|', float(np.abs(e.detach().numpy() - e_np).max()),
              'LL torch', float(ll(e, y)) / len(y), 'numpy', G.lattice(G.tables(e_np, y, G.DEC_OLD)) / len(y))

if __name__ == '__main__':
    check()
