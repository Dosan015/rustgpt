import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, json, os, warnings, proto, score, feats
warnings.filterwarnings('ignore')
FL = FLEURS + '/'
ref = {l.split('\t')[1]: l.split('\t')[2] for l in open(FL + 'test.tsv', encoding='utf-8')}
seen, PICK = set(), []
for f in sorted(x for x in os.listdir(FL) if x.endswith('.wav') and x in ref):
    if ref[f] not in seen: seen.add(ref[f]); PICK.append(f)
PICK = PICK[:8]; U = 12; N = 16000 * 6
YS = [score.tokenize(ref[f])[:U] for f in PICK]
FB = [feats.fbank(feats.wav16(FL + f)[:N]) for f in PICK]
def matrix(o, enc_override=None):
    M = np.zeros((8, 8))
    for i in range(8):
        e = proto.encoder(proto.embed(FB[i], o), o) if enc_override is None else enc_override(i)
        lg = proto.lin(e, 'simple_am_proj'); lp = lg - np.logaddexp.reduce(lg, -1, keepdims=True)
        for j in range(8): M[i, j] = score.ctc(lp, YS[j]) / U
    return M
def contrast(M):
    C = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    d = np.diag(C).mean(); off = C[~np.eye(8, dtype=bool)].std()
    rank = np.mean([(C[i] > C[i, i]).sum() + 1 for i in range(8)])
    return d / (off + 1e-12), rank
if __name__ == '__main__':
    import sys
    for name, o in [('old best', json.load(open('best.json'))), ('first', {}), ('lognorm', {'lnorm': 'biasnorm_exp', 'in_log': True})]:
        M = matrix(o); print(name, 'z %.2f rank %.2f (chance 4.5)' % contrast(M), flush=True)
