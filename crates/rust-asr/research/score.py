import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, proto, feats
TOK = proto.TOK
IDX = {t: i for i, t in enumerate(TOK) if not t.startswith('<')}
MAXL = max(len(t) for t in IDX)
SP = {}
for l in open(MODEL + '/tokenizer/tokenizer.vocab', encoding='utf-8'):
    p, sc = l.rstrip('\n').split('\t'); SP[p] = float(sc)
def bpe(word):
    parts = list(word)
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
def ctc(lp, y):
    # lp [T, V] log-probs, blank 0
    S = 2 * len(y) + 1; ext = [0] * S
    for i, t in enumerate(y): ext[2 * i + 1] = t
    a = np.full(S, -np.inf); a[0] = lp[0, 0]; a[1] = lp[0, ext[1]]
    ext = np.array(ext); skip = np.zeros(S, bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    for t in range(1, lp.shape[0]):
        b = a.copy(); b[1:] = np.logaddexp(b[1:], a[:-1])
        b[2:] = np.where(skip[2:], np.logaddexp(b[2:], a[:-2]), b[2:])
        a = b + lp[t, ext]
    return np.logaddexp(a[-1], a[-2])
WORK = os.environ.get('ASR_WORK', '.')
FILES = [os.path.join(WORK, f) for f in ['10521119105984172730', '10194127518101306753']]
CACHE = {}
def feat(f, fb=None):
    key = (f, str(fb))
    if key not in CACHE: CACHE[key] = feats.fbank(feats.wav16(f + '.wav'), **(fb or {}))
    return CACHE[key]
def evaluate(o, files=FILES[:1], fb=None, show=False):
    tot = 0
    for f in files:
        y = tokenize(open(f + '.txt').read())
        e = proto.encoder(proto.embed(feat(f, fb), o), o)
        lg = proto.lin(e, 'simple_am_proj'); lp = lg - np.logaddexp.reduce(lg, -1, keepdims=True)
        tot += ctc(lp, y) / len(y)
        if show: print(proto.am_decode(e)[0][:200])
    return tot / len(files)
