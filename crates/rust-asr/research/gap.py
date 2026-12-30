# RESEARCH.md 3.11: why our greedy TDT (18.2% on test-20) is behind their binary (7.5%, beam 4). Dev only (FLEURS kk
# validation, the first N files of dev_files), encoder outputs cached. Subcommands (python3 gap.py CMD [N]):
#   wer    WER of the binary (beam 4, beam 1) and of our greedy TDT, one scorer for all
#   ll2    sentences we get wrong and the binary right: our model's TDT LL of the binary's text vs of our HYP
#   dec    3a-3d: decoding rules, RNN-T vs TDT greedy, duration set by REF Viterbi, incremental decoder
#   quote  3e: trailing silence (0.3 s, 0.5 s) and the extra '"' at the end
#   chunk  3f: per-sentence WER at chunk 64 / left 256
#   const  4: one change at a time, REF LL/token (and other text), then dev WER
#   beam   5: beam 4 with merging of equal token sequences
import os, sys, re, json, time
import numpy as np
import rnnt as R
import score
Z, W = R.Z, R.W
ENC, DEC = dict(chunk=-1, left=-1), {}  # the fixed formula (3.14): full context, rnnt.FORMULA, joiner x 1, durations 0..4
ENC_OLD = dict(chunk=16, left=128)       # 3.10-3.13; the scripts of those sections use *_OLD
DEC_OLD = dict(formula='3.10', start='blank', lang_dec='out', joint_scale=1.0)
OUT = R.CACHE + '/gap'; os.makedirs(OUT, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
Wo32 = W['joiner.output_linear.weight'].astype(np.float32); bo = W['joiner.output_linear.bias']
Wd, bd = W['joiner.duration_linear.weight'], W['joiner.duration_linear.bias']
NCTX = R.CTX1 + R.CTX2 - 1

def dev(n=N): return R.dev_files(n)
def enc(path, eo=None): return R.enc_out(path, eo or ENC)
def lse(x): return np.logaddexp.reduce(x, -1)
def text(ids): return ''.join(Z.TOK[t] for t in ids).replace('▁', ' ').strip()
def toks(s): return score.tokenize(s)

def errs(ref, hyp, raw=False):
    f = (lambda s: s.split()) if raw else (lambda s: R.norm_text(s).split())
    return R.wer(f(ref), f(hyp))

def corpus(pairs, raw=False):
    e = n = 0
    for ref, hyp in pairs:
        a, b = errs(ref, hyp, raw); e += a; n += b
    return 100.0 * e / n

def dproj(y, o):  # joiner.decoder_proj of the decoder state after the prefix y
    return Z.lin(R.decoder(([-1] * NCTX + list(y))[-NCTX:], o)[None], 'joiner.decoder_proj')[0]

def greedy(e, o=DEC, durs=(0, 1, 2, 3, 4), mode='tdt', max_sym=3, trace=None):
    # mode 'tdt': token and duration argmax separately, frame += duration, blank never stays (0 -> 1), at most max_sym
    # tokens on one frame. mode 'rnnt': durations ignored (blank: next frame, token: same frame, max_sym per frame).
    ep = Z.lin(e * o.get('enc_scale', 1.0), 'joiner.encoder_proj'); y = []; d = dproj(y, o); t = sym = 0
    while t < len(e):
        hid = np.tanh(ep[t] + d); lo = hid @ Wo32.T + bo; k = int(lo.argmax())
        if trace is not None: trace.append((t, k, lo, hid @ Wd.T + bd))
        if mode == 'rnnt':
            if k != 0 and sym < max_sym: y.append(k); sym += 1; d = dproj(y, o)
            else: t += 1; sym = 0
            continue
        dur = durs[int((hid @ Wd.T + bd).argmax())]
        if k != 0: y.append(k); sym += 1; d = dproj(y, o)
        if k == 0 and dur == 0: dur = 1
        if dur == 0 and sym >= max_sym: dur = 1
        if dur > 0: sym = 0
        t += dur
    return y

def tables(e, y, o=DEC):
    # per frame t and prefix u: log P(blank), log P(y[u]), log P(duration index); joint scale o['joint_scale'] (2)
    s = o.get('joint_scale', 1.0); U = len(y)
    ep = Z.lin(e * o.get('enc_scale', 1.0), 'joiner.encoder_proj'); dp = Z.lin(R.dec_states(y, o), 'joiner.decoder_proj')
    T = len(e); blank = np.zeros((T, U + 1)); emit = np.zeros((T, U)); dur = np.zeros((T, U + 1, len(bd)))
    ep32, dp32, bo32 = ep.astype(np.float32), dp.astype(np.float32), (s * bo).astype(np.float32)
    B = max(1, 4096 // (U + 1)); yy = np.asarray(y, dtype=np.int64)
    for t0 in range(0, T, B):  # f32 blocks of frames (LL differences of 1e-5 do not matter here)
        hid = np.tanh(ep32[t0:t0 + B, None] + dp32[None]); n = len(hid)
        lo = np.float32(s) * (hid.reshape(-1, 512) @ Wo32.T) + bo32; m = lo.max(1)
        z = (m + np.log(np.exp(lo - m[:, None]).sum(1))).reshape(n, U + 1); lo = lo.reshape(n, U + 1, -1)
        blank[t0:t0 + n] = lo[:, :, 0] - z
        emit[t0:t0 + n] = np.take_along_axis(lo[:, :U], yy[None, :, None], 2)[..., 0] - z[:, :U]
        dl = s * (hid.astype(np.float64) @ Wd.T + bd); dur[t0:t0 + n] = dl - lse(dl)[..., None]
    return blank, emit, dur

def lattice(tab, durs=(0, 1, 2, 3, 4), viterbi=False, path=False):
    # TDT: token y[u] with duration d from (t, u) to (t + d, u + 1); blank only with d >= 1 to (t + d, u); P = P(k) P(d).
    # Ends exactly at (T, U). Returns log P (sum or Viterbi max) and, with path, the Viterbi durations of tokens/blanks.
    blank, emit, dur = tab; T, U = emit.shape[0], emit.shape[1]
    a = np.full((T + max(durs) + 1, U + 1), -np.inf); a[0, 0] = 0
    bp = {} if path else None
    def put(t2, u2, v, src):
        if not viterbi: a[t2, u2] = np.logaddexp(a[t2, u2], v)
        elif v > a[t2, u2]:
            a[t2, u2] = v
            if path: bp[(t2, u2)] = src
    for t in range(T):
        for j, d in enumerate(durs):  # duration-0 tokens stay on frame t: increasing u
            if d != 0: continue
            for u in range(1, U + 1):
                v = a[t, u - 1] + emit[t, u - 1] + dur[t, u - 1, j]
                if v > -np.inf: put(t, u, v, (t, u - 1, 'tok', d))
        for j, d in enumerate(durs):
            if d == 0: continue
            if path or viterbi:
                for u in range(U + 1):
                    if a[t, u] == -np.inf: continue
                    if u < U: put(t + d, u + 1, a[t, u] + emit[t, u] + dur[t, u, j], (t, u, 'tok', d))
                    put(t + d, u, a[t, u] + blank[t, u] + dur[t, u, j], (t, u, 'blk', d))
            else:
                a[t + d, 1:] = np.logaddexp(a[t + d, 1:], a[t, :-1] + emit[t] + dur[t, :U, j])
                a[t + d] = np.logaddexp(a[t + d], a[t] + blank[t] + dur[t, :, j])
    if not path: return a[T, U]
    st, steps = (T, U), []
    while st != (0, 0):
        t, u, kind, d = bp[st]; steps.append((kind, d, t)); st = (t, u)
    return a[T, U], steps[::-1]

def our_greedy(files, o=DEC, eo=None, **kw):
    out = []
    for p, ref in files:
        out.append(greedy(enc(p, eo), o, **kw))
    return out

def binary(beam):
    f = R.CACHE + f'/bin_dev50_beam{beam}.tsv'
    return {l.split('\t')[0]: l.rstrip('\n').split('\t')[1] for l in open(f, encoding='utf-8')}

def save(name, obj):
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), ensure_ascii=False, indent=1)

def foreign(files, i):  # the next file whose text differs (dev has several speakers per sentence)
    for j in range(1, len(files)):
        r = files[(i + j) % len(files)][1]
        if R.norm_text(r) != R.norm_text(files[i][1]): return r

def cmd_wer():
    files = dev(); b4, b1 = binary(4), binary(1)
    t = time.time(); hyp = [text(y) for y in our_greedy(files)]
    rows = [dict(file=os.path.basename(p), ref=r, ours=h, bin4=b4[os.path.basename(p)], bin1=b1.get(os.path.basename(p), ''))
            for (p, r), h in zip(files, hyp)]
    save('wer', rows)
    for k in ['bin4', 'bin1', 'ours']:
        pairs = [(x['ref'], x[k]) for x in rows]
        print(f'{k}: WER {corpus(pairs):.1f}% (lower, no punct), cased+punct {corpus(pairs, True):.1f}%')
    print(f'{time.time() - t:.0f} s')

def ll_total(e, ids, o=DEC):
    return lattice(tables(e, ids, o))

def cmd_ll2():
    rows = json.load(open(f'{OUT}/wer.json')); files = dict(dev())
    out = []
    for x in rows:
        eo, eb = errs(x['ref'], x['ours'])[0], errs(x['ref'], x['bin4'])[0]
        if eo == 0 or eb >= eo: continue
        e = enc(R.DEV + '/dev/' + x['file'])
        # the binary never writes the final '"' that our model wants after '.' (3e): also score its text with it
        bq = x['bin4'] + '"' if x['ours'].endswith('"') and not x['bin4'].endswith('"') else x['bin4']
        lb = ll_total(e, toks(x['bin4'])); lq = ll_total(e, toks(bq)); lo = ll_total(e, toks(x['ours']))
        lg = ll_total(e, greedy(e))
        out.append(dict(file=x['file'], ours_err=eo, bin_err=eb, ll_bin=lb, ll_bin_quote=lq, ll_ours_bpe=lo, ll_ours_ids=lg,
                        ours=x['ours'], bin=x['bin4'], ref=x['ref']))
        print(f"{x['file']} err ours {eo} bin {eb}: LL bin {lb:.2f} bin+\" {lq:.2f} ours {lo:.2f} (our ids {lg:.2f}) -> "
              f"{'search' if lq > lo else 'model'}", flush=True)
    save('ll2_j%g' % DEC['joint_scale'], out)
    for sub, cond in [('bin 0 errors', lambda r: r['bin_err'] == 0), ('bin fewer errors', lambda r: True)]:
        s = [r for r in out if cond(r)]
        for k in ['ll_bin', 'll_bin_quote']:
            print(f"{sub}, {k}: {len(s)} sentences, LL(bin) > LL(ours): {sum(r[k] > r['ll_ours_bpe'] for r in s)}, "
                  f"< : {sum(r[k] < r['ll_ours_bpe'] for r in s)}")

def repeats(ref, hyp):
    # words of hyp not in ref that contain a doubled piece of >= 2 letters ('лерлер', 'ініңінің')
    rw = set(R.norm_text(ref).split()); n = 0
    for w in R.norm_text(hyp).split():
        if w not in rw and re.search(r'(\w{2,})\1', w): n += 1
    return n

def cmd_dec():
    files = dev(); res = {}
    # 3d: incremental decoder (last NCTX tokens) vs the decoder over the whole sequence
    rng = np.random.default_rng(0); worst = 0
    for _ in range(5):
        y = list(rng.integers(1, 3104, 40))
        for u in range(len(y) + 1):
            whole = R.decoder([-1] * NCTX + y[:u], DEC); win = R.decoder(([-1] * NCTX + y[:u])[-NCTX:], DEC)
            worst = max(worst, float(np.abs(whole - win).max()))
    res['3d_incremental_max_abs'] = worst; print('3d incremental vs whole sequence: max |diff|', worst, flush=True)
    # 3b: TDT vs RNN-T greedy
    for mode in ['tdt', 'rnnt']:
        hyp = [text(y) for y in our_greedy(files, mode=mode)]
        w = corpus([(r, h) for (p, r), h in zip(files, hyp)]); rep = sum(repeats(r, h) for (p, r), h in zip(files, hyp))
        res[f'3b_{mode}'] = dict(wer=w, repeats=rep); print(f'3b greedy {mode}: WER {w:.1f}%, doubled-piece words {rep}', flush=True)
    # 3c: duration set {0..4} vs {1..5}: REF LL (sum, Viterbi), other text, greedy WER, Viterbi duration use
    for durs in [(0, 1, 2, 3, 4), (1, 2, 3, 4, 5)]:
        ls = lv = lf = 0.0; nt = 0; use = {}; hyp = []
        for i, (p, ref) in enumerate(files):
            e = enc(p); y = toks(ref); tab = tables(e, y)
            lsum = lattice(tab, durs); lvit, steps = lattice(tab, durs, True, True)
            lf += lattice(tables(e, toks(foreign(files, i))), durs) / max(1, len(toks(foreign(files, i))))
            ls += lsum; lv += lvit; nt += len(y)
            for kind, d, t in steps: use[f'{kind}{d}'] = use.get(f'{kind}{d}', 0) + 1
            hyp.append(text(greedy(e, durs=durs)))
        w = corpus([(r, h) for (p, r), h in zip(files, hyp)])
        res[f'3c_{durs}'] = dict(ref_ll_tok=ls / nt, vit_ll_tok=lv / nt, other_ll_tok=lf / len(files), wer=w, use=use)
        print(f'3c durations {durs}: REF LL/tok {ls / nt:.3f}, Viterbi {lv / nt:.3f}, other text {lf / len(files):.3f}, '
              f'greedy WER {w:.1f}%, Viterbi use {dict(sorted(use.items()))}', flush=True)
    save('dec', res)

SETS = [(0, 1, 2, 3, 4), (1, 2, 3, 4, 5), (0, 1, 2, 4, 8), (0, 2, 4, 6, 8), (0, 1, 3, 5, 7), (0, 1, 2, 3, 5), (0, 1, 2, 3, 6)]
def cmd_durs():
    # 3c, more sets: the tables do not depend on the duration set, only the lattice and greedy do
    files = dev(); res = {str(d): dict(ref=0.0, oth=0.0, nt=0, diff=[], hyp=[]) for d in SETS}
    for i, (p, r) in enumerate(files):
        e = enc(p); y = toks(r); f = toks(foreign(files, i)); ty, tf = tables(e, y), tables(e, f)
        for d in SETS:
            x = res[str(d)]; a, b = lattice(ty, d), lattice(tf, d)
            x['ref'] += a; x['nt'] += len(y); x['diff'].append(a / len(y) - b / len(f)); x['hyp'].append(text(greedy(e, durs=d)))
        print(i, flush=True)
    for d in SETS:
        x = res[str(d)]; x['wer'] = corpus([(r, h) for (p, r), h in zip(files, x['hyp'])])
        print(f"{d}: REF LL/tok {x['ref'] / x['nt']:.3f}, REF - other {np.mean(x['diff']):.2f} ± {np.std(x['diff']) / np.sqrt(len(files)):.2f}, greedy WER {x['wer']:.1f}%")
    save('durs', res)

def cmd_quote():
    rows = json.load(open(f'{OUT}/wer.json'))
    pick = [x for x in rows if x['ours'].rstrip().endswith('"') and not x['ref'].rstrip().endswith('"')]
    print(len(pick), 'sentences end with an extra "', flush=True); res = []
    import feats
    for x in pick:
        path = R.DEV + '/dev/' + x['file']; a = feats.wav16(path); r = dict(file=x['file'], ref=x['ref'], base=x['ours'])
        for sec in [0.3, 0.5]:
            e = Z.encoder(Z.embed(feats.fbank(np.concatenate([a, np.zeros(int(16000 * sec))])), ENC), ENC)
            r[f'pad{sec}'] = text(greedy(e))
        res.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    save('quote', res)
    for k in ['base', 'pad0.3', 'pad0.5']:
        print(k, 'ends with "', sum(r[k].endswith('"') for r in res), 'of', len(res), ', WER', f"{corpus([(r['ref'], r[k]) for r in res]):.1f}%")

def cmd_chunk():
    files = dev(); eo = dict(chunk=64, left=256); res = []
    for p, ref in files:
        e = enc(p, eo); y = greedy(e); h = text(y); er, n = errs(ref, h)
        hw = R.norm_text(h).split(); res.append(dict(file=os.path.basename(p), err=er, n=n, hyp_words=len(hw), ref=ref, hyp=h))
        print(f'{os.path.basename(p)} {er}/{n} hyp {len(hw)} words | {h[:100]}', flush=True)
    save('chunk64', res)
    print(f"chunk 64/256 WER {100 * sum(r['err'] for r in res) / sum(r['n'] for r in res):.1f}%")

def ll_pair(files, o, eo=None):
    # REF LL per token and REF minus other-text LL per token, summed over the files
    ref = oth = 0.0; nt = 0; diff = []
    for i, (p, r) in enumerate(files):
        e = enc(p, eo); y = toks(r); f = toks(foreign(files, i))
        a = lattice(tables(e, y, o)); b = lattice(tables(e, f, o))
        ref += a; nt += len(y); diff.append(a / len(y) - b / len(f))
    return ref / nt, float(np.mean(diff)), float(np.std(diff) / np.sqrt(len(diff)))

CONST = [  # (name, decoder options, encoder options); each changes one thing from DEC_OLD / ENC_OLD
    ('base', {}, {}),
    ('joint x1', dict(joint_scale=1.0), {}),
    ('lang_dec none', dict(lang_dec='none'), {}),
    ('lang_dec emb', dict(lang_dec='emb'), {}),
    ('lang_dec pre_relu', dict(lang_dec='pre_relu'), {}),
    ('relu after conv2', dict(relu_late=True), {}),
    ('GLU ba', dict(glu='ba'), {}),
    ('gate sigmoid(g)', dict(conv2='sig_res'), {}),
    ('gate tanh(g)', dict(conv2='tanh_res'), {}),
    ('start zero', dict(start='zero'), {}),
    ('start <sos/eos>', dict(start=1), {}),
    ('start "', dict(start=12), {}),
    ('conv2 x0', dict(conv2='off'), {}),
    ('conv2 x0.5', dict(conv2_scale=0.5), {}),
    ('conv2 dw reversed', dict(dw_rev=True), {}),
    ('conv2 in pre_relu', dict(conv2_in='pre_relu'), {}),
    ('conv2 in emb', dict(conv2_in='emb'), {}),
    ('conv2 GLU silu', dict(glu_act='silu'), {}),
    ('conv2 no gate', dict(glu_act='one'), {}),
    ('conv2 pre_relu + ba', dict(conv2_in='pre_relu', glu='ba'), {}),
    ('conv2 emb + ba', dict(conv2_in='emb', glu='ba'), {}),
    ('conv2 first', dict(order='conv2_first'), {}),
    ('conv2 first + ba', dict(order='conv2_first', glu='ba'), {}),
    ('emb x0.7', dict(emb_scale=0.7), {}),
    ('conv2 x0 + emb x0.7', dict(conv2='off', emb_scale=0.7), {}),
    ('enc x1.5', dict(enc_scale=1.5), {}),
    ('enc x2', dict(enc_scale=2.0), {}),
    ('enc x3', dict(enc_scale=3.0), {}),
    ('conv in x1', {}, dict(conv_in=1.0)),
    ('embed x1', {}, dict(embed_scale=1.0)),
    ('embed_causal', {}, dict(embed_causal=True)),
    ('lang_embed none', {}, dict(lang_embed=False)),
    ('lang_embed x0.15', {}, dict(lang_scale=0.15)),
]

def cmd_const():
    files = dev(); res = {}  # 3.12: rows under const_j1.json (joiner x 1); 3.11's const.json had x 2
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    for name, do, eo in CONST:
        if name in res or (only and name not in only): continue
        o, e = {**DEC_OLD, **do}, {**ENC_OLD, **eo}
        t = time.time(); lr, d, se = ll_pair(files, o, e)
        w = corpus([(r, text(greedy(enc(p, e), o))) for p, r in files])
        res[name] = dict(ref_ll_tok=lr, diff=d, diff_se=se, wer=w)
        cur = json.load(open(f'{OUT}/const_j1.json')) if os.path.exists(f'{OUT}/const_j1.json') else {}  # other processes' rows
        cur[name] = res[name]; save('const_j1', cur)
        print(f'{name}: REF LL/tok {lr:.3f}, REF - other {d:.2f} ± {se:.2f}, greedy WER {w:.1f}% ({time.time() - t:.0f} s)', flush=True)

def beam_search(e, o=DEC, durs=(0, 1, 2, 3, 4), beam=4, max_sym=3, merge=True):
    # TDT beam: hypotheses wait in a bucket per frame. At frame t each kept hypothesis (best `beam` of the bucket) offers its
    # best `beam` moves among blank (d >= 1) and (token, d); P = P(k) P(d) with the joiner scale o['joint_scale'] (2).
    # Duration-0 tokens stay on t (at most max_sym rounds). merge: equal token sequences in one bucket add (logaddexp).
    s = o.get('joint_scale', 1.0); ep = Z.lin(e, 'joiner.encoder_proj'); T = len(e)
    dcache = {}
    def dp(seq):
        k = seq[-NCTX:]
        if k not in dcache: dcache[k] = dproj(list(k), o)
        return dcache[k]
    buckets = {0: {(): 0.0}}
    def add(b, seq, sc):
        if seq in b: b[seq] = np.logaddexp(b[seq], sc) if merge else max(b[seq], sc)
        else: b[seq] = sc
    nz = [j for j, d in enumerate(durs) if d > 0]
    for t in range(T):
        cur = buckets.pop(t, {})
        for rnd in range(max_sym + 1):
            if not cur: break
            cur = dict(sorted(cur.items(), key=lambda kv: -kv[1])[:beam]); same = {}
            for seq, sc in cur.items():
                hid = np.tanh(ep[t] + dp(seq)); lo = s * (hid @ Wo32.T + bo); lp = lo - lse(lo)
                dl = s * (hid @ Wd.T + bd); ld = dl - lse(dl)
                moves = [(sc + lp[0] + ld[j], 0, durs[j]) for j in nz]
                top = np.argpartition(-lp[1:], beam)[:beam] + 1
                for k in top:
                    for j, d in enumerate(durs):
                        if d == 0 and rnd >= max_sym: continue
                        moves.append((sc + lp[k] + ld[j], int(k), d))
                for v, k, d in sorted(moves, key=lambda m: -m[0])[:beam]:
                    s2 = seq + (k,) if k else seq
                    if d == 0: add(same, s2, v)
                    else: add(buckets.setdefault(t + d, {}), s2, v)
            cur = same
    done = {}
    for t2 in list(buckets):
        for seq, sc in buckets[t2].items(): add(done, seq, sc)
    return list(max(done.items(), key=lambda kv: kv[1])[0])

def cmd_beam():
    files = dev(); res = {}; only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    for name, kw in [('greedy', None), ('beam4 merge', dict(merge=True)), ('beam4 max', dict(merge=False))]:
        if only and name not in only: continue
        t = time.time()
        hyp = [text(greedy(enc(p)) if kw is None else beam_search(enc(p), **kw)) for p, r in files]
        res[name] = dict(wer=corpus([(r, h) for (p, r), h in zip(files, hyp)]), hyp=hyp)
        print(f"{name}: WER {res[name]['wer']:.1f}% ({time.time() - t:.0f} s)", flush=True); save('beam_' + name.replace(' ', '_'), res[name])

if __name__ == '__main__':
    globals()['cmd_' + sys.argv[1]]()
