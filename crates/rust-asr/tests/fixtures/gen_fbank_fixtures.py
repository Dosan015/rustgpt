"""Reference log mel filterbanks for tests/fbank_test.rs from torchaudio.compliance.kaldi.fbank
(an independent implementation of Kaldi's algorithm), and resampled sines from
torchaudio.functional.resample, on a signal both sides compute from the same formula.

Run where torch + torchaudio are installed (e.g. a Colab VM):
    python3 gen_fbank_fixtures.py > fbank.json
"""
import json, math
import torch, torchaudio

def signal(n, rate):
    # 0.3·sin(440 Hz) + 0.2·sin(3 kHz + 0.5) + 0.05·noise; the noise is an integer LCG (exact everywhere)
    s, out = 12345, []
    for i in range(n):
        s = (s * 1103515245 + 12345) % (1 << 31)
        noise = (s / (1 << 31)) * 2.0 - 1.0
        out.append(0.3 * math.sin(2 * math.pi * 440 * i / rate) + 0.2 * math.sin(2 * math.pi * 3000 * i / rate + 0.5) + 0.05 * noise)
    return out

cases = []
for name, n, kw, scale in [
    ("kaldi_default", 16000, dict(snip_edges=True, high_freq=0.0), 32768.0),
    ("lhotse_like", 16000, dict(snip_edges=False, high_freq=-400.0), 1.0),
    ("short_unsnipped", 1000, dict(snip_edges=False, high_freq=0.0), 1.0),
]:
    x = torch.tensor(signal(n, 16000), dtype=torch.float64)
    # float32 like the Rust input, then the scale (Kaldi reads integer-valued samples)
    w = (x.to(torch.float32).to(torch.float64) * scale).unsqueeze(0)
    f = torchaudio.compliance.kaldi.fbank(w, num_mel_bins=80, frame_length=25.0, frame_shift=10.0, dither=0.0,
        energy_floor=0.0, sample_frequency=16000.0, low_freq=20.0, preemphasis_coefficient=0.97, remove_dc_offset=True,
        window_type="povey", round_to_power_of_two=True, use_energy=False, use_log_fbank=True, use_power=True, **kw)
    cases.append(dict(name=name, samples=n, input_scale=scale, snip_edges=kw["snip_edges"], high_freq=kw["high_freq"],
                      frames=f.shape[0], features=[round(v, 6) for v in f.flatten().tolist()]))

print(json.dumps(dict(torch=torch.__version__, torchaudio=torchaudio.__version__, fbank=cases)))
