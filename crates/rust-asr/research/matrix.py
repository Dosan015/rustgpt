import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, json, os, sys, warnings, proto, score, feats
warnings.filterwarnings('ignore')
FL = FLEURS
ref = {l.split('\t')[1]: l.split('\t')[2] for l in open(FL + '/test.tsv', encoding='utf-8')}
files = sorted(f for f in os.listdir(FL) if f.endswith('.wav') and f in ref)
# one file per distinct sentence
seen, pick = set(), []
for f in files:
    if ref[f] not in seen: seen.add(ref[f]); pick.append(f)
pick = pick[:16]
texts = [ref[f] for f in pick]; ys = [score.tokenize(t) for t in texts]
CONFIGS = {'first': {}, 'best': json.loads(sys.argv[1])}
for name, o in CONFIGS.items():
    M = np.zeros((len(pick), len(pick)))
    for i, f in enumerate(pick):
        fb = feats.fbank(feats.wav16(FL + '/' + f))
        e = proto.encoder(proto.embed(fb, o), o)
        lg = proto.lin(e, 'simple_am_proj'); lp = lg - np.logaddexp.reduce(lg, -1, keepdims=True)
        for j, y in enumerate(ys):
            M[i, j] = score.ctc(lp, y) / len(y) if len(y) * 2 + 1 <= lp.shape[0] * 2 else np.nan
        if name == 'best' and i == 0:
            blank = np.exp(lp[:, 0]); print('  best: blank prob mean %.3f, frames with argmax blank %.2f' % (blank.mean(), (lp.argmax(1) == 0).mean()))
    top1 = np.mean([np.nanargmax(M[i]) == i for i in range(len(pick))])
    rank = np.mean([(M[i] > M[i, i]).sum() + 1 for i in range(len(pick))])
    margin = np.mean([M[i, i] - np.nanmean(np.delete(M[i], i)) for i in range(len(pick))])
    print(f'{name}: top-1 {top1:.3f} (chance {1/len(pick):.3f}), mean rank of the true text {rank:.2f} (chance {(len(pick)+1)/2}), diag − mean off-diag {margin:+.2f} per token', flush=True)
    np.save(f'matrix_{name}.npy', M)
