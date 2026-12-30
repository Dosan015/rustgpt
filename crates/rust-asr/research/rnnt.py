# Decoder + joiner on the recovered encoder (zapformer_ref.py). The base is icefall's transducer (Apache-2.0):
# embedding (y < 0 -> zero vector), grouped conv over the last tokens, ReLU; joiner output_linear(tanh(enc + dec)).
# Not in icefall, hypotheses selected by options: conv2 (place, GLU order, gate), lang_dec, embedding and joiner scales.
# Selection: REF log-likelihood per token through the RNN-T lattice (TDT durations ignored, blank only) on FLEURS dev,
# minus the likelihood of other sentences' texts on the same audio.
import os, sys, json, time
import numpy as np
import zapformer_ref as Z
sys.modules['proto'] = Z
import decgrid
import score, feats
W = Z.W
DEV = os.environ.get('ASR_FLEURS_DEV', os.path.expanduser('~/ext/fleurs-kk-dev'))
CACHE = os.environ.get('ASR_CACHE', os.path.expanduser('~/ext/asr-cache'))

def sig(x): return 1 / (1 + np.exp(-x))

def dev_files(n=8):
    ref = {l.split('\t')[1]: l.split('\t')[2] for l in open(DEV + '/dev.tsv', encoding='utf-8')}
    out = []
    for f in sorted(os.listdir(DEV + '/dev')):
        if f in ref:
            a = feats.wav16(DEV + '/dev/' + f)
            if len(a) > 16000: out.append((DEV + '/dev/' + f, ref[f]))
    return out[:n]

def test_files(n=20):
    fl = Z.os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
    lines = [l.split('\t') for l in open(fl + '/test.tsv', encoding='utf-8')]
    have = set(os.listdir(fl))
    return [(fl + '/' + l[1], l[2]) for l in lines if l[1] in have][:n]

def enc_out(path, o):
    os.makedirs(CACHE, exist_ok=True)
    key = CACHE + '/' + os.path.basename(path) + '.' + '_'.join(f'{k}{v}' for k, v in sorted(o.items())) + '.npy'
    if os.path.exists(key): return np.load(key)
    e = Z.encoder(Z.embed(feats.fbank(feats.wav16(path)), o), o)
    np.save(key, e); return e

CTX1, CTX2 = W['decoder.conv.weight'].shape[2], W['decoder.conv2_dw.weight'].shape[2]
STAT = []
# The fixed decoder (RESEARCH 3.14, 3.15). It is the default; the options below belong to the older experiments
# (3.10-3.12) and need o['formula'] = '3.10' (gap.DEC_OLD).
FORMULA = dict(place='post_mixed', glu='ab', act='wavenet', lang='out', pad='sos_dw')
def decoder(y, o, lang=0):
    if o.get('formula', '3.14') == '3.14':
        assert set(o) <= {'formula', 'joint_scale', 'enc_scale'}, f'options of the old formula: {o}'
        return decgrid.states([t for t in y if t >= 0], FORMULA, lang)[-1]  # -1: before the start
    # y: token ids of the prefix, -1 for the empty context; returns the output for the last position.
    y = np.asarray(y)
    if o.get('start', 'zero') == 'blank': y = np.maximum(y, 0)  # empty context = blank token instead of a zero vector
    elif isinstance(o.get('start'), int): y = np.where(y < 0, o['start'], y)  # empty context = this token id
    e = W['decoder.embedding.weight'][np.maximum(y, 0)] * (y >= 0)[:, None] * o.get('emb_scale', 1.0)
    if o.get('lang_dec', 'none') == 'emb': e = e + o.get('lang_scale', 1.0) * W['lang_dec.weight'][lang] * (y >= 0)[:, None]
    if o.get('order') == 'conv2_first':  # RESEARCH 3.12: gated conv2 residual on the embeddings, then conv1, ReLU
        a = e @ W['decoder.conv2_in.weight'].T + W['decoder.conv2_in.bias']
        dw = W['decoder.conv2_dw.weight'][:, 0, :]
        a = sum(a[k:k + len(a) - CTX2 + 1] * dw[:, k] for k in range(CTX2)) + W['decoder.conv2_dw.bias']
        a = a[:, :256] * sig(a[:, 256:]) if o.get('glu', 'ab') == 'ab' else a[:, 256:] * sig(a[:, :256])
        e = e[CTX2 - 1:] + o.get('conv2_scale', 1.0) * float(W['decoder.conv2_gate.g']) * (a @ W['decoder.conv2_out.weight'].T)
        o = {**o, 'conv2': 'done', 'order': None}
    U = len(e); w = W['decoder.conv.weight']; G = 512 // w.shape[1]; cg = w.shape[1]
    h = np.zeros((U - CTX1 + 1, 512))
    for k in range(CTX1):
        x = e[k:k + U - CTX1 + 1].reshape(-1, G, cg)
        h += np.einsum('ugc,goc->ugo', x, w.reshape(G, cg, cg, CTX1)[..., k]).reshape(-1, 512)
    if o.get('lang_dec', 'none') == 'pre_relu': h = h + o.get('lang_scale', 1.0) * W['lang_dec.weight'][lang]
    pre = h
    if not o.get('relu_late', False): h = np.maximum(h, 0)
    m = o.get('conv2', 'gate_res')
    if m not in ('off', 'done'):
        c2in = {'relu': h, 'pre_relu': pre, 'emb': e[CTX1 - 1:]}[o.get('conv2_in', 'relu')]  # RESEARCH 3.12
        a = c2in @ W['decoder.conv2_in.weight'].T + W['decoder.conv2_in.bias']
        dw = W['decoder.conv2_dw.weight'][:, 0, :]
        if o.get('dw_rev'): dw = dw[:, ::-1]
        a = sum(a[k:k + len(a) - CTX2 + 1] * dw[:, k] for k in range(CTX2)) + W['decoder.conv2_dw.bias']
        act = {'sigmoid': sig, 'silu': lambda z: z * sig(z), 'one': np.ones_like}[o.get('glu_act', 'sigmoid')]
        a = a[:, :256] * act(a[:, 256:]) if o.get('glu', 'ab') == 'ab' else a[:, 256:] * act(a[:, :256])
        b = a @ W['decoder.conv2_out.weight'].T
        g = float(W['decoder.conv2_gate.g'])
        h = h[CTX2 - 1:]
        STAT.append(float(np.sqrt(((g * b) ** 2).mean()) / np.sqrt((h * h).mean())))
        h = h + o.get('conv2_scale', 1.0) * {'gate_res': g, 'sig_res': sig(g), 'tanh_res': np.tanh(g), 'plain': 1.0}[m] * b
    elif m == 'off': h = h[CTX2 - 1:]
    if o.get('relu_late', False): h = np.maximum(h, 0)
    if o.get('lang_dec', 'none') == 'out': h = h + o.get('lang_scale', 1.0) * W['lang_dec.weight'][lang]
    return h[-1]

def dec_states(y, o):
    # decoder output after each prefix y[:u], u = 0..U, with CTX1 + CTX2 - 1 tokens of context (config 'context')
    n = CTX1 + CTX2 - 1; seq = [-1] * n + list(y)
    return np.stack([decoder(seq[u:u + n], o) for u in range(len(y) + 1)])

def joint(eproj, dproj, o):
    return o.get('joint_scale', 1.0) * (np.tanh(eproj + dproj) @ W['joiner.output_linear.weight'].T + W['joiner.output_linear.bias'])

def log_softmax(x): return x - np.logaddexp.reduce(x, -1, keepdims=True)

def rnnt_ll(e, y, o):
    T, U = len(e), len(y)
    ep = Z.lin(e, 'joiner.encoder_proj'); dp = Z.lin(dec_states(y, o), 'joiner.decoder_proj')
    blank = np.zeros((T, U + 1)); emit = np.zeros((T, U))
    for t in range(T):
        lp = log_softmax(joint(ep[t][None], dp, o))
        blank[t] = lp[:, 0]; emit[t] = lp[np.arange(U), y]
    a = np.full((T, U + 1), -np.inf); a[0, 0] = 0
    for t in range(T):
        if t: a[t, 0] = a[t - 1, 0] + blank[t - 1, 0]
        for u in range(1, U + 1):
            a[t, u] = np.logaddexp(a[t - 1, u] + blank[t - 1, u] if t else -np.inf, a[t, u - 1] + emit[t, u - 1])
    return (a[T - 1, U] + blank[T - 1, U]) / U

def greedy(e, o, max_sym=3):
    ep = Z.lin(e, 'joiner.encoder_proj'); y = []
    n = CTX1 + CTX2 - 1
    d = Z.lin(decoder([-1] * n, o)[None], 'joiner.decoder_proj')
    for t in range(len(e)):
        for _ in range(max_sym):
            k = int(joint(ep[t][None], d, o)[0].argmax())
            if k == 0: break
            y.append(k); d = Z.lin(decoder(([-1] * n + y)[-n:], o)[None], 'joiner.decoder_proj')
    return ''.join(Z.TOK[t] for t in y).replace('▁', ' ').strip()

def wer(ref, hyp):
    def ed(a, b):
        d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            p, d[0] = d[0], i
            for j in range(1, len(b) + 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
        return d[-1]
    return ed(ref, hyp), len(ref)

def norm_text(s):
    import re
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', s.lower())).strip()

DURATIONS = [0, 1, 2, 3, 4]  # hypothesis: NeMo TDT's usual set for a 5-way duration_linear
def greedy_tdt(e, o, max_sym=3, blank_dur='head', durations=None):
    # NeMo-style TDT greedy: token = argmax output_linear, frame += duration (blank never stays: 0 -> 1)
    ep = Z.lin(e, 'joiner.encoder_proj'); y = []; n = CTX1 + CTX2 - 1
    d = Z.lin(decoder([-1] * n, o)[None], 'joiner.decoder_proj')
    t, sym = 0, 0
    while t < len(e):
        hid = np.tanh(ep[t] + d[0])
        k = int((hid @ W['joiner.output_linear.weight'].T + W['joiner.output_linear.bias']).argmax())
        dur = (durations or DURATIONS)[int((hid @ W['joiner.duration_linear.weight'].T + W['joiner.duration_linear.bias']).argmax())]
        if k != 0:
            y.append(k); sym += 1; d = Z.lin(decoder(([-1] * n + y)[-n:], o)[None], 'joiner.decoder_proj')
        if k == 0 and (dur == 0 or blank_dur == 'one'): dur = 1
        if dur == 0 and sym >= max_sym: dur = 1
        if dur > 0: sym = 0
        t += dur
    return ''.join(Z.TOK[t] for t in y).replace('▁', ' ').strip()

def tdt_ll(e, y, o, blank_dur='head'):
    # TDT lattice: from (t, u) a token y[u] with duration d goes to (t + d, u + 1), a blank with d >= 1 to (t + d, u);
    # P = P(token) · P(d). blank_dur 'one': a blank always moves one frame with probability P(blank).
    T, U = len(e), len(y)
    ep = Z.lin(e, 'joiner.encoder_proj'); dp = Z.lin(dec_states(y, o), 'joiner.decoder_proj')
    blank = np.zeros((T, U + 1)); emit = np.zeros((T, U)); dur = np.zeros((T, U + 1, len(DURATIONS)))
    for t in range(T):
        hid = np.tanh(ep[t][None] + dp)
        lp = log_softmax(o.get('joint_scale', 1.0) * (hid @ W['joiner.output_linear.weight'].T + W['joiner.output_linear.bias']))
        blank[t] = lp[:, 0]; emit[t] = lp[np.arange(U), y]
        dur[t] = log_softmax(o.get('joint_scale', 1.0) * (hid @ W['joiner.duration_linear.weight'].T + W['joiner.duration_linear.bias']))
    a = np.full((T + max(DURATIONS) + 1, U + 1), -np.inf); a[0, 0] = 0
    for t in range(T):
        for u in range(U + 1):
            if a[t, u] == -np.inf: continue
            for j, d in enumerate(DURATIONS):
                if u < U: a[t + d, u + 1] = np.logaddexp(a[t + d, u + 1], a[t, u] + emit[t, u] + dur[t, u, j])
                if blank_dur == 'one':
                    if d == 1: a[t + 1, u] = np.logaddexp(a[t + 1, u], a[t, u] + blank[t, u])
                elif d >= 1: a[t + d, u] = np.logaddexp(a[t + d, u], a[t, u] + blank[t, u] + dur[t, u, j])
    return a[T, U] / U
