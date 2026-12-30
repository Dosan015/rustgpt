import os
MODEL = os.environ.get('ASR_MODEL', os.path.expanduser('~/ext/tinyasr-kk'))
FLEURS = os.environ.get('ASR_FLEURS', os.path.expanduser('~/ext/fleurs-kk'))
import numpy as np, json, warnings, proto, feats, os
warnings.filterwarnings('ignore')
W = proto.W
FL = FLEURS + '/'
N = 16000 * 6
a = feats.wav16(FL + '10021401141536914918.wav')[16000:16000 + N]
b = feats.wav16(FL + '10194127518101306753.wav')[16000:16000 + N]
rng = np.random.default_rng(0)
c = rng.standard_normal(N) * np.sqrt((a * a).mean())
d = np.zeros(N) + 1e-6 * rng.standard_normal(N)
X = dict(A=a, B=b, C=c, D=d)

def taps(x, o):
    out = []
    f = feats.fbank(x); out.append(('fbank', f))
    e = proto.embed(f, o); out.append(('embed', e))
    T = e.shape[0]
    x = e + (W['lang_embed.weight'][0] if o.get('lang_embed', True) else 0)
    for s in range(4):
        ds = proto.DS[s]; P = W[f'encoder.encoders.{s}.proj.weight']
        Tp = -(-T // ds) * ds
        xs = np.concatenate([x, np.zeros((Tp - T, x.shape[1]))], 0).reshape(Tp // ds, -1)
        pin = P / np.sqrt(P.shape[1]) if o.get('proj_norm', 'sqrt_in') == 'sqrt_in' else P
        h = xs @ pin.T * W[f'encoder.encoders.{s}.input_scale'][0]; out.append((f's{s}.in', h))
        hs = [h]
        for l in range(proto.LAYERS[s]):
            h = proto.enc_layer(h, s, l, o); hs.append(h); out.append((f's{s}.l{l}', h))
        rs = W[f'encoder.encoders.{s}.residual_scales']
        y = sum(r * hh for r, hh in zip(rs, hs)) if o.get('combine', 'rs_sum') == 'rs_sum' else h
        pb = {'T': P, 'T_sqrt_in': P / np.sqrt(P.shape[1]), 'T_sqrt_out': P / np.sqrt(P.shape[0]), 'pinv': np.linalg.pinv(pin).T}[o.get('back', 'T_sqrt_in')]
        back = (y @ pb).reshape(Tp, -1)[:T]
        x = x + back if o.get('stack_residual', True) else back
        out.append((f'stream{s}', x))
    enc = proto.rms_norm(x, W['encoder.out_norm.eps'], W['encoder.out_norm.scale'], o, 'out')
    T2 = T // 2; enc = enc[:T2 * 2].reshape(T2, -1); out.append(('enc', enc))
    out.append(('am', proto.lin(enc, 'simple_am_proj')))
    dec0 = np.zeros(512) + W['lang_dec.weight'][0]  # crude blank context stand-in (decoder of zeros)
    j = np.tanh(proto.lin(enc, 'joiner.encoder_proj') + proto.lin(dec0[None], 'joiner.decoder_proj'))
    out.append(('joiner', proto.lin(j, 'joiner.output_linear')))
    return out

def m(t):
    rms = np.sqrt((t * t).mean())
    tstd = t.std(0).mean() / (np.abs(t).mean() + 1e-12)
    return rms, tstd
def rel(u, v):
    n = min(len(u), len(v)); u, v = u[:n], v[:n]
    return np.linalg.norm(u - v) / (np.linalg.norm(u) + np.linalg.norm(v) + 1e-12) * 2
def cos(u, v):
    u, v = u.mean(0), v.mean(0); return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

if __name__ == "__main__":
  for name, o in [('first', {}), ('best', json.load(open('best.json')))]:
      R = {k: taps(v, o) for k, v in X.items()}
      print(f'== {name}: layer | RMS(A) | tstd/|x| A | relL2(A,B) | relL2(A,C) | relL2(A,D) | cos-mean(A,B)')
      for i, (lname, ta) in enumerate(R['A']):
          tb, tc, td = R['B'][i][1], R['C'][i][1], R['D'][i][1]
          r, ts = m(ta)
          print(f'  {lname:9s} {r:9.3g} {ts:7.3f} {rel(ta, tb):7.3f} {rel(ta, tc):7.3f} {rel(ta, td):7.3f} {cos(ta, tb):7.3f}')
