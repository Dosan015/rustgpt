"""An independent f64 numpy implementation of Kaldi's fbank (the algorithm in src/fbank.rs's docs), on the
cases of fbank.json. torchaudio differs from it by up to 8e-5 (its internal f32 steps, e.g. the mel positions),
so tests/fbank_test.rs checks the Rust code tightly against this file and loosely against torchaudio.

    python3 gen_fbank_f64.py fbank.json > fbank_f64.json
"""
import json, math, sys, numpy as np
d = json.load(open(sys.argv[1]))
def signal(n, rate):
    s, out = 12345, []
    for i in range(n):
        s = (s * 1103515245 + 12345) % (1 << 31)
        noise = (s / (1 << 31)) * 2.0 - 1.0
        out.append(0.3*math.sin(2*math.pi*440*i/rate) + 0.2*math.sin(2*math.pi*3000*i/rate+0.5) + 0.05*noise)
    return np.array(out, dtype=np.float32).astype(np.float64)
def fbank(x, snip, high, mel_dtype):
    L, S, N = 400, 160, 512
    n = len(x)
    if snip: starts = [f*S for f in range((n-L)//S+1)]
    else: starts = [f*S + S//2 - L//2 for f in range((n+S//2)//S)]
    def at(s):
        while s < 0 or s >= n: s = -s-1 if s < 0 else 2*n-1-s
        return x[s]
    i = np.arange(L); win = (0.5-0.5*np.cos(2*np.pi*i/(L-1)))**0.85
    mel = lambda f: 1127*np.log(1+f/700)
    hi = 8000+high if high <= 0 else high
    lo_m, hi_m = mel(20.0), mel(hi); delta = (hi_m-lo_m)/81
    fm = mel((16000/N*np.arange(N//2)).astype(mel_dtype)).astype(mel_dtype).astype(np.float64)
    B = np.zeros((80, N//2+1))
    for b in range(80):
        l, c, r = lo_m+b*delta, lo_m+(b+1)*delta, lo_m+(b+2)*delta
        B[b,:N//2] = np.maximum(0, np.minimum((fm-l)/(c-l), (r-fm)/(r-c)))
    out = []
    for s0 in starts:
        fr = np.array([at(s0+k) for k in range(L)]); fr -= fr.mean()
        fr = np.concatenate([[fr[0]-0.97*fr[0]], fr[1:]-0.97*fr[:-1]]) * win
        p = np.abs(np.fft.rfft(fr, N))**2
        out.append(np.log(np.maximum(B@p, np.finfo(np.float32).eps)))
    return np.array(out)
cases = []
for c in d["fbank"]:
    x = signal(c["samples"], 16000) * c["input_scale"]
    f = fbank(x, c["snip_edges"], c["high_freq"], np.float64)
    cases.append(dict(name=c["name"], frames=len(f), features=[float(v) for v in f.flatten()]))
print(json.dumps(dict(numpy=np.__version__, fbank=cases)))
