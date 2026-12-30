import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, st, json, score, warnings, itertools, sys
warnings.filterwarnings('ignore')
W = {k: v.astype(np.float64) for k, v in st.load(MODEL + '/model.safetensors').items() if k.startswith(('decoder', 'simple_lm', 'lang_dec'))}
def sig(x): return 1 / (1 + np.exp(-x))
ACT = dict(relu=lambda x: np.maximum(x, 0), none=lambda x: x, silu=lambda x: x * sig(x), tanh=np.tanh)
STAT = []
def decoder(y, o, lang=0):
    # y: token ids with the start padding already in front; output for every position
    e = W['decoder.embedding.weight'][y]  # [U, 512]
    U = len(y)
    w = W['decoder.conv.weight']  # [512, 4, 3] groups 128
    K = w.shape[2]; G = 128; cg = 4
    ep = np.concatenate([np.zeros((K - 1, 512)), e], 0)
    h = np.zeros((U, 512))
    for k in range(K):
        x = ep[k:k + U].reshape(U, G, cg)
        h += np.einsum('ugc,goc->ugo', x, w.reshape(G, cg, cg, K)[..., k]).reshape(U, 512)
    if not o.get('relu_after', False): h = ACT[o.get('act1', 'relu')](h)
    if o.get('conv2', 'gate_res') != 'off':
        src = {'h': h, 'e': e}[o.get('c2src', 'h')]
        a = src @ W['decoder.conv2_in.weight'].T + W['decoder.conv2_in.bias']
        dw = W['decoder.conv2_dw.weight'][:, 0, :]; K2 = dw.shape[1]
        ap = np.concatenate([np.zeros((K2 - 1, 512)), a], 0)
        a = sum(ap[k:k + U] * dw[:, k] for k in range(K2)) + W['decoder.conv2_dw.bias']
        if o.get('glu', 'ab') == 'ab': a = a[:, :256] * sig(a[:, 256:])
        else: a = a[:, 256:] * sig(a[:, :256])
        b = a @ W['decoder.conv2_out.weight'].T
        g = float(W['decoder.conv2_gate.g'])
        m = o.get('conv2', 'gate_res')
        STAT.append(float(np.sqrt((b*b).mean())) / float(np.sqrt((h*h).mean())))
        h = h + (g * b if m == 'gate_res' else sig(g) * b if m == 'sig_res' else np.tanh(g) * b if m == 'tanh_res' else -g * b if m == 'neg' else b)
    if o.get('relu_after', False): h = ACT[o.get('act1', 'relu')](h)
    if o.get('lang', True): h = h + W['lang_dec.weight'][lang]
    return h
def lm_score(o, texts, ctx=None):
    tot = n = 0
    for t in texts:
        y = score.tokenize(t)
        start = [0] * (o.get('pad', 6))
        seq = start + y
        h = decoder(np.array(seq[:-1]), o)
        lg = h @ W['simple_lm_proj.weight'].T + W['simple_lm_proj.bias']
        lp = lg - np.logaddexp.reduce(lg, -1, keepdims=True)
        tgt = np.array(seq[1:])
        lpt = lp[np.arange(len(tgt)), tgt][len(start) - 1:]
        tot += lpt.sum(); n += len(lpt)
    return tot / n
TEXTS = [l.split('\t')[2] for l in open(FLEURS + '/test.tsv', encoding='utf-8')][::40][:30]
