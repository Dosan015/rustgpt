# Clean-room fit of the unknown parts of the TinyASR kk-ky encoder: every unknown is a soft mixture of candidate
# formulas (hypotheses from the checkpoint and icefall Zipformer2, Apache-2.0); the checkpoint stays frozen and
# only the mixture logits and a few gains train with the k2-style simple RNN-T loss (am + lm).
import json, math, os, sys, tarfile, time, random
import torch, torch.nn as nn, torch.nn.functional as F, torchaudio
from safetensors.torch import load_file

torch.manual_seed(0); random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
D = os.environ.get('WORK', '/content/asr')
W = {k: v.float().to(dev) for k, v in load_file(f'{D}/model.safetensors').items()}
CFG = json.load(open(f'{D}/config.json'))['runtime_config']
TOK = json.load(open(f'{D}/tokens.json'))
DIMS = [CFG[f'encoder_dim.{i}'] for i in range(4)]; LAYERS = [CFG[f'num_encoder_layers.{i}'] for i in range(4)]
DS = [CFG[f'downsampling_factor.{i}'] for i in range(4)]

# ---------------- tokenizer (SentencePiece BPE from tokenizer.vocab) ----------------
SP = {}
for l in open(f'{D}/tokenizer.vocab', encoding='utf-8'):
    p, sc = l.rstrip('\n').split('\t'); SP[p] = float(sc)
IDX = {t: i for i, t in enumerate(TOK) if not t.startswith('<')}
def bpe(w):
    parts = list(w)
    while len(parts) > 1:
        best = None
        for i in range(len(parts) - 1):
            m = parts[i] + parts[i + 1]
            if m in SP and (best is None or SP[m] > best[0]): best = (SP[m], i)
        if best is None: break
        i = best[1]; parts[i:i + 2] = [parts[i] + parts[i + 1]]
    return parts
def tokenize(text):
    out = []
    for w in text.split():
        for p in bpe('▁' + w):
            if p in IDX: out.append(IDX[p])
            else: out.extend(IDX[c] for c in p if c in IDX)
    return out
def detok(ids): return ''.join(TOK[i] for i in ids).replace('▁', ' ').strip()

# ---------------- candidates ----------------
def swooshR(x): return F.softplus(x - 1) - 0.08 * x - 0.313261687
def swooshL(x): return F.softplus(x - 4) - 0.08 * x - 0.035
ACTS = dict(swooshR=swooshR, swooshL=swooshL, silu=F.silu, relu=F.relu, gelu=F.gelu, ident=lambda x: x)

class Mix(nn.Module):
    def __init__(self, names, init=None):
        super().__init__(); self.names = names
        self.logits = nn.Parameter(torch.zeros(len(names)))
        if init is not None: self.logits.data[names.index(init)] = 1.0
    def w(self): return torch.softmax(self.logits, 0)
    def forward(self, cands):
        w = self.w(); return sum(w[i] * c for i, c in enumerate(cands))
    def report(self): return {n: round(float(v), 3) for n, v in zip(self.names, self.w())}

class ActMix(Mix):
    def __init__(self, names, init=None): super().__init__(names, init)
    def act(self, x): return self([ACTS[n](x) for n in self.names])

M = nn.ModuleDict(dict(
    embed_act=ActMix(['swooshR', 'swooshL', 'silu', 'relu', 'gelu'], 'swooshR'),
    convnext_act=ActMix(['swooshR', 'swooshL', 'silu', 'relu', 'gelu'], 'swooshL'),
    ff_act=ActMix(['swooshR', 'swooshL', 'silu', 'relu', 'gelu'], 'swooshL'),
    conv_act=ActMix(['swooshR', 'swooshL', 'silu', 'relu', 'gelu', 'ident'], 'swooshR'),
    glu=Mix(['x*sig(s)', 's*sig(x)']),
    in_norm=Mix(['eps_in_sqrt', 'eps_plus_rms', 'none']),
    out_norm=Mix(['eps_in_sqrt', 'eps_plus_rms']),
    lnorm=Mix(['rms', 'rms+off', 'biasnorm', 'rms_then_off', 'ballast_time', 'none']),
    attn_wm=Mix(['none', 'cummean', 'mix_v', 'add_v']),
    conv_wm=Mix(['none', 'cummean', 'mix_in', 'add_in']),
    s_act=ActMix(['tanh', 'sigmoid', 'one']) if False else Mix(['tanh', 'sigmoid', 'one']),
    g_act=Mix(['ident', 'sigmoid', 'silu', 'one']),
    qscale=Mix(['1/sqrt(dq)', '1']),
    combine=Mix(['last', 'rs_sum']),
    lang=Mix(['on', 'off']),
    dec_conv2=Mix(['g*b', 'off', 'sig(g)*b']),
)).to(dev)
# role assignment of the three vg_in_proj parts: rows v, s, g over parts 0..2
VG = nn.Parameter(torch.zeros(3, 3, device=dev))
# per-stack input gain (log, relative to 1/sqrt(in)) and output gains for x and the back-projection
GAIN = nn.Parameter(torch.zeros(4, device=dev)); KEEP = nn.Parameter(torch.zeros(4, device=dev)); BACK = nn.Parameter(torch.zeros(4, device=dev))
PARAMS = list(M.parameters()) + [VG, GAIN, KEEP, BACK]

def lin(x, n):
    y = x @ W[n + '.weight'].t()
    return y + W[n + '.bias'] if n + '.bias' in W else y

# ---------------- model ----------------
def embed(f):
    x = f[None, None]  # [1, 1, T, 80]
    x = M['embed_act'].act(F.conv2d(x, W['encoder_embed.conv.0.weight'], W['encoder_embed.conv.0.bias'], padding=(0, 1)))
    x = M['embed_act'].act(F.conv2d(x, W['encoder_embed.conv.3.weight'], W['encoder_embed.conv.3.bias'], stride=2))
    x = M['embed_act'].act(F.conv2d(x, W['encoder_embed.conv.5.weight'], W['encoder_embed.conv.5.bias'], stride=(1, 2)))
    c = 'encoder_embed.convnext.'
    y = F.conv2d(x, W[c + 'depthwise_conv.weight'], W[c + 'depthwise_conv.bias'], padding=3, groups=x.shape[1])
    y = F.conv2d(y, W[c + 'pointwise_conv1.weight'], W[c + 'pointwise_conv1.bias'])
    y = M['convnext_act'].act(y)
    y = F.conv2d(y, W[c + 'pointwise_conv2.weight'], W[c + 'pointwise_conv2.bias'])
    x = (x + y)[0]  # [C, T, F]
    C, T, Fq = x.shape
    return lin(x.permute(1, 0, 2).reshape(T, C * Fq), 'encoder_embed.out')

def ms(x): return (x * x).mean(-1, keepdim=True) + 1e-8
def eps_norm(x, eps, scale, mix):
    c = [x * scale / torch.sqrt(ms(x) + eps), x * scale / (torch.sqrt(ms(x)) + eps)]
    if len(mix.names) == 3: c.append(x)
    return mix(c)

def cummean(x): return torch.cumsum(x, 0) / torch.arange(1, x.shape[0] + 1, device=x.device)[:, None]

def attention(h, p):
    T = h.shape[0]; H, dq, dp, dv = 4, 48, 4, 64
    xa = eps_norm(h, W[p + 'in_norm.eps'], W[p + 'in_norm.scale'], M['in_norm'])
    qkp = lin(xa, p + 'qkp_in_proj')
    q = qkp[:, :H * dq].view(T, H, dq); k = qkp[:, H * dq:2 * H * dq].view(T, H, dq); pp = qkp[:, 2 * H * dq:].view(T, H, dp)
    s = torch.einsum('ihd,jhd->hij', q, k)
    qs = M['qscale'].w(); s = s * (qs[0] * dq ** -0.5 + qs[1])
    pos = torch.einsum('ihd,hdr->hir', pp, W[p + 'rel_pos.weight'])  # [H, T, 128]
    i = torch.arange(T, device=dev)[:, None]; j = torch.arange(T, device=dev)[None]
    dist = i - j; valid = (dist >= 0) & (dist < 128)
    s = s + torch.gather(pos, 2, dist.clamp(0, 127)[None].expand(H, T, T))
    a = torch.softmax(s.masked_fill(~valid[None], float('-inf')), -1)
    parts = lin(xa, p + 'vg_in_proj').view(T, 3, 256)
    roles = torch.softmax(VG, 1)  # [role, part]
    v, sg, g = (torch.einsum('p,tpd->td', roles[r], parts) for r in range(3))
    sw = M['s_act'].w(); v = v * (sw[0] * torch.tanh(sg) + sw[1] * torch.sigmoid(sg) + sw[2])
    out = torch.einsum('hij,jhd->ihd', a, v.view(T, H, dv)).reshape(T, H * dv)
    wm = W[p + 'weighted_mean.weights']
    out = M['attn_wm']([out, out + wm * cummean(out), torch.sigmoid(wm) * out + (1 - torch.sigmoid(wm)) * v, out + wm * v])
    gw = M['g_act'].w(); out = out * (gw[0] * g + gw[1] * torch.sigmoid(g) + gw[2] * F.silu(g) + gw[3])
    return lin(out, p + 'out_proj')

def conv_module(h, p):
    T, Dm = h.shape
    y = lin(h, p + 'in_proj'); x, s = y[:, :Dm], y[:, Dm:]
    x = M['glu']([x * torch.sigmoid(s), s * torch.sigmoid(x)])
    w = W[p + 'depthwise_conv.weight']  # [D, 1, K]
    K = w.shape[2]
    d = F.conv1d(F.pad(x.t()[None], (K - 1, 0)), w, groups=Dm)[0].t()
    wm = W[p + 'weighted_mean.weights']
    d = M['conv_wm']([d, d + wm * cummean(d), torch.sigmoid(wm) * d + (1 - torch.sigmoid(wm)) * x, d + wm * x])
    return lin(M['conv_act'].act(d), p + 'out_proj')

def ff(h, p): return lin(M['ff_act'].act(lin(h, p + 'in_proj')), p + 'out_proj')

def layer_norm(h, p):
    sc, off, bf, br = W[p + 'scale'], W[p + 'offset'], W[p + 'ballast_frames'], W[p + 'ballast_rms']
    r = torch.sqrt(ms(h))
    cs = torch.cumsum(r[:, 0] ** 2, 0); n = torch.arange(1, h.shape[0] + 1, device=dev)
    R = torch.sqrt((bf * br ** 2 + cs) / (bf + n))[:, None]
    return M['lnorm']([h / r * sc, h / (r + off) * sc, h / torch.sqrt(ms(h - off)) * sc, h / r * sc + off, h / R * sc, h])

def enc_layer(h, s, l):
    p = f'encoder.encoders.{s}.layers.{l}.'
    h = h + ff(h, p + 'feed_forward1.')
    h = h + attention(h, p + 'self_attn.')
    if p + 'conv_module.in_proj.weight' in W: h = h + conv_module(h, p + 'conv_module.')
    if p + 'feed_forward2.in_proj.weight' in W: h = h + ff(h, p + 'feed_forward2.')
    return layer_norm(h, p + 'norm.')

def encoder(x, lang=0):
    T = x.shape[0]
    lw = M['lang'].w(); x = x + lw[0] * W['lang_embed.weight'][lang]
    for s in range(4):
        ds = DS[s]; P = W[f'encoder.encoders.{s}.proj.weight']
        Tp = -(-T // ds) * ds
        xs = F.pad(x, (0, 0, 0, Tp - T)).reshape(Tp // ds, -1)
        h = xs @ P.t() * (W[f'encoder.encoders.{s}.input_scale'][0] * torch.exp(GAIN[s]) / math.sqrt(P.shape[1]))
        hs = [h]
        for l in range(LAYERS[s]):
            h = enc_layer(h, s, l); hs.append(h)
        rs = W[f'encoder.encoders.{s}.residual_scales']
        y = M['combine']([h, sum(rs[i] * hs[i] for i in range(len(hs)))])
        back = (y @ P).reshape(Tp, -1)[:T]
        x = torch.exp(KEEP[s]) * x + torch.exp(BACK[s]) * back
    x = eps_norm(x, W['encoder.out_norm.eps'], W['encoder.out_norm.scale'], M['out_norm'])
    T2 = T // 2
    return x[:T2 * 2].reshape(T2, -1)

def decoder(y, lang=0):
    # y: [U] previous tokens (with blank padding in front); output per position
    e = W['decoder.embedding.weight'][y]
    h = F.relu(F.conv1d(F.pad(e.t()[None], (2, 0)), W['decoder.conv.weight'], groups=128)[0].t())
    a = lin(h, 'decoder.conv2_in')
    a = F.conv1d(F.pad(a.t()[None], (3, 0)), W['decoder.conv2_dw.weight'], W['decoder.conv2_dw.bias'], groups=512)[0].t()
    b = (a[:, :256] * torch.sigmoid(a[:, 256:])) @ W['decoder.conv2_out.weight'].t()
    g = W['decoder.conv2_gate.g']
    h = h + M['dec_conv2']([g * b, torch.zeros_like(b), torch.sigmoid(g) * b])
    return h + W['lang_dec.weight'][lang]

def fbank(wav):
    return torchaudio.compliance.kaldi.fbank(wav[None], num_mel_bins=80, dither=0.0, energy_floor=0.0, snip_edges=False,
                                             high_freq=-400.0, sample_frequency=16000.0)

def loss_one(f, ys):
    enc = encoder(embed(f))
    am = lin(enc, 'simple_am_proj')
    seq = torch.tensor([0, 0] + ys, device=dev)
    dec = decoder(seq)[1:]  # position u sees tokens up to u (u = 0: blank context): [U+1, 512]
    lm = lin(dec, 'simple_lm_proj')
    logits = am[:, None, :] + lm[None, :, :]  # [T, U+1, V]
    return torchaudio.functional.rnnt_loss(logits[None], torch.tensor([ys], dtype=torch.int32, device=dev),
                                           torch.tensor([am.shape[0]], dtype=torch.int32, device=dev),
                                           torch.tensor([len(ys)], dtype=torch.int32, device=dev), blank=0, reduction='sum') / len(ys)

@torch.no_grad()
def greedy(f, max_sym=3):
    enc = encoder(embed(f)); am = lin(enc, 'simple_am_proj')
    hyp = [0, 0]
    lm = lin(decoder(torch.tensor(hyp, device=dev))[-1:], 'simple_lm_proj')[0]
    for t in range(am.shape[0]):
        for _ in range(max_sym):
            k = int((am[t] + lm).argmax())
            if k == 0: break
            hyp.append(k); lm = lin(decoder(torch.tensor(hyp[-6:], device=dev))[-1:], 'simple_lm_proj')[0]
    return detok(hyp[2:])

def load_split(name, limit):
    tsv = {l.split('\t')[1]: l.split('\t')[2] for l in open(f'{D}/fleurs/{name}.tsv', encoding='utf-8')}
    out = []
    with tarfile.open(f'{D}/fleurs/{name}.tar.gz') as t:
        for m in t:
            if not m.isfile() or not m.name.endswith('.wav'): continue
            k = os.path.basename(m.name)
            if k not in tsv: continue
            wav, sr = torchaudio.load(t.extractfile(m))
            if sr != 16000: wav = torchaudio.functional.resample(wav, sr, 16000)
            if wav.shape[1] > 16000 * 14: continue
            out.append((fbank(wav[0]).to(dev), tsv[k]))
            if len(out) >= limit: break
    return out

def wer(h, r):
    import re
    n = lambda s: re.sub(r'[^\w\s]', ' ', s.lower()).split()
    a, b = n(h), n(r); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1], len(b)

def report():
    for k, m in M.items(): print(f'  {k}: {m.report()}')
    print('  VG roles v/s/g over parts:', torch.softmax(VG, 1).detach().cpu().numpy().round(2).tolist())
    print('  GAIN', torch.exp(GAIN).detach().cpu().numpy().round(3).tolist(), 'KEEP', torch.exp(KEEP).detach().cpu().numpy().round(3).tolist(), 'BACK', torch.exp(BACK).detach().cpu().numpy().round(4).tolist())

if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ntrain = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    t0 = time.time()
    train = load_split('dev', ntrain); test = load_split('test', 12)
    print(f'data {len(train)} train, {len(test)} test, {time.time() - t0:.0f} s', flush=True)
    def evaluate(tag):
        e = n = 0
        for i, (f, r) in enumerate(test):
            h = greedy(f); a, b = wer(h, r); e += a; n += b
            if i < 2: print(f'    {h[:120]}\n    REF {r[:120]}')
        print(f'  [{tag}] test WER {100 * e / n:.1f}%', flush=True)
    evaluate('init')
    opt = torch.optim.Adam(PARAMS, lr=float(os.environ.get('LR', '0.02')))
    run = 0.0
    for step in range(1, steps + 1):
        f, r = random.choice(train)
        ys = tokenize(r)
        loss = loss_one(f, ys)
        if not torch.isfinite(loss): print('  non-finite loss, skipped', flush=True); continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(PARAMS, 1.0)
        if any(not torch.isfinite(p.grad).all() for p in PARAMS if p.grad is not None): print('  non-finite grad, skipped', flush=True); continue
        opt.step()
        run = 0.95 * run + 0.05 * float(loss.detach()) if step > 1 else float(loss.detach())
        if step % 25 == 0: print(f'step {step} loss/token {run:.3f} ({time.time() - t0:.0f} s)', flush=True)
        if step % 100 == 0: report(); evaluate(f'step {step}')
    report(); evaluate('final')
    torch.save({'M': M.state_dict(), 'VG': VG.detach().cpu(), 'GAIN': GAIN.detach().cpu(), 'KEEP': KEEP.detach().cpu(), 'BACK': BACK.detach().cpu()}, f'{D}/mix.pt')
