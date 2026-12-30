# RESEARCH 3.13: all combinations of the unknown decoder parts at once, against the BINARY's own greedy text.
# The binary's text is what the true formula writes, so with the true decoder (and encoder) the argmax at every step of
# the forced path is the binary's token: 'agree' goes to ~1 there. REF text and WER are not used for the choice.
#   python3 decgrid.py grid [N]          two rounds: paths aligned with the base decoder, then with the round-1 winner
#   python3 decgrid.py greedy K [N]      greedy text of the K best variants of the grid: WER against the binary and REF
# Env: ENC_JSON (encoder options for rnnt.enc_out, default chunk 16 / left 128), GRID (result file).
import itertools, json, os, sys, time
import numpy as np
import zapformer_ref as Z
W = Z.W
DURS = (0, 1, 2, 3, 4)
BASE = dict(place='post', glu='ab', act='glu', lang='out', pad='blank')  # 3.10-3.12: every context token is a blank
SPACE = dict(
    # c1: grouped conv on the last 3 tokens; b(): the gated conv2 branch; g: conv2_gate.g; r: ReLU
    place=['post',        # r(c1 e) + g b(r(c1 e))
           'post_late',   # r(c1 e + g b(c1 e))
           'post_mixed',  # r(r(c1 e) + g b(r(c1 e)))
           'post_pre',    # r(c1 e) + g b(c1 e)
           'par',         # r(c1 e) + g b(e)
           'par_late',    # r(c1 e + g b(e))
           'first',       # e' = e + g b(e); r(c1 e')
           'off'],
    glu=['ab', 'ba'], act=['glu', 'wavenet'],   # a sigmoid(b) | tanh(a) sigmoid(b)
    lang=['out', 'none', 'emb', 'pre_relu'],
    # start context. sos_*: icefall's training, ONE blank and zero vectors before it (never tested in 3.10-3.12);
    # _dw: conv2 pads its own (depthwise) input with zeros; _thru: the zero vectors pass through conv2_in first
    pad=['sos_dw', 'sos_thru', 'zero', 'blank'])

def variants():
    out = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
    return [v for v in out if v['place'] != 'off' or (v['glu'] == 'ab' and v['act'] == 'glu' and v['pad'] != 'sos_dw')]

def sig(x): return 1 / (1 + np.exp(-np.clip(x, -60, 60)))
def causal(x, w, groups=None):
    # x [L, C]; groups None: depthwise w [C, K]; else grouped w [C, C/g, K]; zeros before the start
    K = w.shape[-1]; xp = np.concatenate([np.zeros((K - 1, x.shape[1])), x]); L = len(x); y = np.zeros_like(x)
    for k in range(K):
        v = xp[k:k + L]
        y += v * w[:, k] if groups is None else np.einsum('lgc,goc->lgo', v.reshape(L, groups, -1), w.reshape(groups, -1, w.shape[1], K)[..., k]).reshape(L, -1)
    return y

def states(y, v, lang=0):
    # decoder output after each prefix y[:u], u = 0..U -> [U + 1, 512]
    n = 8; seq = np.array([0] * (n + 1) + list(y)); e = W['decoder.embedding.weight'][seq].copy()
    if v['pad'] != 'blank': e[:n] = 0
    if v['pad'] == 'zero': e[n] = 0
    ld = W['lang_dec.weight'][lang]
    if v['lang'] == 'emb': e[n:] += ld
    c1w = W['decoder.conv.weight']; G = e.shape[1] // c1w.shape[1]
    def c1(x): return causal(x, c1w, G)
    def b(x):
        a = x @ W['decoder.conv2_in.weight'].T + W['decoder.conv2_in.bias']
        if v['pad'] == 'sos_dw': a[:n] = 0
        a = causal(a, W['decoder.conv2_dw.weight'][:, 0]) + W['decoder.conv2_dw.bias']
        p, q = np.split(a, 2, 1)
        if v['glu'] == 'ba': p, q = q, p
        return float(W['decoder.conv2_gate.g'].reshape(-1)[0]) * ((np.tanh(p) if v['act'] == 'wavenet' else p) * sig(q)) @ W['decoder.conv2_out.weight'].T
    r = lambda x: np.maximum(x, 0)
    add = ld if v['lang'] == 'pre_relu' else 0.0; pl = v['place']
    if pl == 'first': h = r(c1(e + b(e)) + add)
    else:
        c = c1(e) + add
        h = {'off': lambda: r(c), 'post': lambda: r(c) + b(r(c)), 'post_late': lambda: r(c + b(c)), 'post_mixed': lambda: r(r(c) + b(r(c))),
             'post_pre': lambda: r(c) + b(c), 'par': lambda: r(c) + b(e), 'par_late': lambda: r(c + b(e))}[pl]()
    if v['lang'] == 'out': h = h + ld
    return h[n:]

J = {}
def joiner(ep, dp):  # f32 token and duration logits
    if not J:
        for k in ('output_linear', 'duration_linear'): J[k] = (W[f'joiner.{k}.weight'].astype(np.float32).T, W[f'joiner.{k}.bias'].astype(np.float32))
    hid = np.tanh(ep + dp).astype(np.float32)
    return hid @ J['output_linear'][0] + J['output_linear'][1], hid @ J['duration_linear'][0] + J['duration_linear'][1]
def logp(x): x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))

def align(ep, y, v):
    # Viterbi TDT path of y: list of (t, u, token or 0, duration index)
    dp = Z.lin(states(y, v), 'joiner.decoder_proj'); T, U = len(ep), len(y)
    blank = np.zeros((T, U + 1)); emit = np.full((T, U + 1), -np.inf); dur = np.zeros((T, U + 1, 5))
    for t in range(T):
        lo, dl = joiner(ep[t][None], dp); lp = logp(lo); blank[t] = lp[:, 0]; dur[t] = logp(dl)
        if U: emit[t, :U] = lp[np.arange(U), y]
    a = np.full((T + 5, U + 2), -np.inf); a[0, 0] = 0; bp = {}
    for t in range(T):
        for u in range(U + 1):
            if a[t, u] == -np.inf: continue
            for j, d in enumerate(DURS):
                for k, u2, s in ((y[u] if u < U else 0, u + 1, emit[t, u]), (0, u, blank[t, u])):
                    if (k == 0 and d == 0) or (u2 > u and u == U): continue
                    s = a[t, u] + s + dur[t, u, j]
                    if s > a[t + d, u2]: a[t + d, u2] = s; bp[t + d, u2] = (t, u, k, j)
    end = max(range(T, T + 5), key=lambda t: a[t, U]); st, path = (end, U), []  # greedy may jump past the last frame
    if a[end, U] == -np.inf: return []
    while st != (0, 0): path.append(bp[st]); st = bp[st][:2]
    return path[::-1]

def evaluate(data, paths, v):
    # along the paths: token CE and argmax agreement (all steps, token steps only), duration CE
    ce = dc = ok = tok = n = nt = 0
    for (ep, y), path in zip(data, paths):
        if not path: continue
        t, u, k, j = np.array(path).T; dp = Z.lin(states(y, v), 'joiner.decoder_proj')
        lo, dl = joiner(ep[t], dp[u]); i = np.arange(len(t)); hit = lo.argmax(1) == k
        ce -= logp(lo)[i, k].sum(); dc -= logp(dl)[i, j].sum(); ok += hit.sum(); tok += hit[k > 0].sum(); n += len(t); nt += (k > 0).sum()
    return dict(ce=float(ce / n), dur_ce=float(dc / n), agree=float(ok / n), agree_tok=float(tok / max(1, nt)))

def search(data, log=print, top=12):
    V = variants(); ref = BASE; rows = []
    for rnd in range(2):
        t0 = time.time(); paths = [align(ep, y, ref) for ep, y in data]
        log(f'round {rnd}: paths from {ref}, unalignable {sum(not p for p in paths)} ({time.time() - t0:.0f} s)')
        rows = sorted((dict(v=v, **evaluate(data, paths, v)) for v in V), key=lambda r: (-round(r['agree'], 3), r['ce'] + r['dur_ce']))
        for r in rows[:top] + [r for r in rows if r['v'] == BASE]:
            log(f"  ce {r['ce']:.4f} dur {r['dur_ce']:.4f} agree {r['agree']:.4f} tokens {r['agree_tok']:.4f} {'BASE ' if r['v'] == BASE else ''}{r['v']}")
        ref = rows[0]['v']
    return rows

def greedy(ep, v, max_sym=3):
    y = []; d = Z.lin(states(y, v)[-1:], 'joiner.decoder_proj'); t = sym = 0
    while t < len(ep):
        lo, dl = joiner(ep[t][None], d); k = int(lo.argmax()); dur = DURS[int(dl.argmax())]
        if k: y.append(k); sym += 1; d = Z.lin(states(y, v)[-1:], 'joiner.decoder_proj')
        if dur == 0 and (k == 0 or sym >= max_sym): dur = 1
        if dur: sym = 0
        t += dur
    return y

if __name__ == '__main__':
    cmd = sys.argv[1]; K = int(sys.argv[2]) if cmd == 'greedy' else 0
    N = int(sys.argv[3 if cmd == 'greedy' else 2]) if len(sys.argv) > (3 if cmd == 'greedy' else 2) else 50
    sys.argv = ['gap.py', 'x', str(N)]
    import gap as G
    eo = json.loads(os.environ.get('ENC_JSON', 'null')) or G.ENC_OLD; grid = os.environ.get('GRID', G.OUT + '/decgrid.json')
    files = G.dev(N); b1 = G.binary(1); bins = [b1[os.path.basename(p)] for p, r in files]
    eps = [Z.lin(G.enc(p, eo), 'joiner.encoder_proj') for p, r in files]
    if cmd == 'grid':
        rows = search([(ep, G.toks(b)) for ep, b in zip(eps, bins)]); json.dump(rows, open(grid, 'w'), indent=1)
    else:
        rows = json.load(open(grid)); vs = [r['v'] for r in rows[:K]]
        for v in vs + ([] if BASE in vs else [BASE]):
            hyp = [G.text(greedy(ep, v)) for ep in eps]
            print(f"vs binary {G.corpus(list(zip(bins, hyp))):.1f}%  vs REF {G.corpus([(r, h) for (p, r), h in zip(files, hyp)]):.1f}%  "
                  f"empty {sum(not h for h in hyp)}  end-quote {sum(h.endswith(chr(34)) for h in hyp)}  {v}", flush=True)
