# fbank for a real file via the numpy reference (same algorithm as rust-asr fbank)
import numpy as np, subprocess, os
def wav16(path):
    raw = subprocess.run(['ffmpeg','-loglevel','error','-i',path,'-ar','16000','-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)
def fbank(x, snip=False, high=-400.0, scale=1.0, low=20.0, window='povey', preemph=0.97, floor=None):
    x = x*scale
    L,S,N = 400,160,512; n=len(x)
    starts = [f*S for f in range((n-L)//S+1)] if snip else [f*S+S//2-L//2 for f in range((n+S//2)//S)]
    idx = np.array([[s0+k for k in range(L)] for s0 in starts])
    idx = np.where(idx<0, -idx-1, idx); idx = np.where(idx>=n, 2*n-1-idx, idx)
    fr = x[idx]; fr = fr - fr.mean(1,keepdims=True)
    fr = np.concatenate([fr[:,:1]-preemph*fr[:,:1], fr[:,1:]-preemph*fr[:,:-1]],1)
    i=np.arange(L); fr = fr*(0.5-0.5*np.cos(2*np.pi*i/(L-1)))**(0.85 if window=='povey' else 1.0)
    p = np.abs(np.fft.rfft(fr, N, axis=1))**2
    mel = lambda f: 1127*np.log(1+f/700)
    hi = 8000+high if high<=0 else high
    lo_m,hi_m = mel(low), mel(hi); d=(hi_m-lo_m)/81
    fm = mel(16000/N*np.arange(N//2))
    B=np.zeros((80,N//2+1))
    for b in range(80):
        l,c,r = lo_m+b*d, lo_m+(b+1)*d, lo_m+(b+2)*d
        B[b,:N//2]=np.maximum(0,np.minimum((fm-l)/(c-l),(r-fm)/(r-c)))
    return np.log(np.maximum(p@B.T, np.finfo(np.float32).eps if floor is None else floor))
