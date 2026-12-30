import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, json, os, sys, warnings, proto, score, feats
warnings.filterwarnings('ignore')
FL = FLEURS
ref = {l.split('\t')[1]: l.split('\t')[2] for l in open(FL + '/test.tsv', encoding='utf-8')}
seen, pick = set(), []
for f in sorted(f for f in os.listdir(FL) if f.endswith('.wav') and f in ref):
    if ref[f] not in seen: seen.add(ref[f]); pick.append(f)
pick = pick[:16]; ys = [score.tokenize(ref[f]) for f in pick]
o = json.load(open('best.json'))
rng = np.random.default_rng(0)
Ms = {k: np.zeros((16, 16)) for k in ['orig', 'reversed', 'shuffled']}
for i, f in enumerate(pick):
    e = proto.encoder(proto.embed(feats.fbank(feats.wav16(FL + '/' + f)), o), o)
    lg = proto.lin(e, 'simple_am_proj'); lp = lg - np.logaddexp.reduce(lg, -1, keepdims=True)
    for k, l in [('orig', lp), ('reversed', lp[::-1]), ('shuffled', lp[rng.permutation(len(lp))])]:
        for j, y in enumerate(ys): Ms[k][i, j] = score.ctc(l, y) / len(y)
for k, M in Ms.items():
    C = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    print(k, 'centred diag mean %.3f, rank %.2f' % (np.diag(C).mean(), np.mean([(C[i] > C[i, i]).sum() + 1 for i in range(16)])), flush=True)
