# The recovered encoder on the real checkpoint: for each open setting, the eqmatch.py z score (chance |z| < 1.05)
# and the greedy text of two FLEURS files. Usage: ASR_MODEL=... ASR_FLEURS=... python3 first_run.py
import sys, time
import zapformer_ref as Z
sys.modules['proto'] = Z  # score.py and eqmatch.py then use this encoder
import eqmatch
BASE = dict(embed_causal=False, chunk=-1, left=-1, lang_embed=True)
VARIANTS = [{}, dict(embed_causal=True), dict(chunk=64, left=256), dict(chunk=32, left=128), dict(chunk=16, left=128),
            dict(lang_embed=False), dict(lang_scale=0.15)]
for v in VARIANTS:
    o, t = {**BASE, **v}, time.time()
    z, rank = eqmatch.contrast(eqmatch.matrix(o))
    print(f'{v or "base"}: z {z:.2f} rank {rank:.2f} (chance 4.5) {time.time() - t:.0f} s', flush=True)
    for i in range(2):
        text, nonblank = Z.am_decode(Z.encoder(Z.embed(eqmatch.FB[i], o), o))
        print(f'   nonblank {nonblank:.2f} | {text[:150]}\n   REF | {eqmatch.ref[eqmatch.PICK[i]][:150]}', flush=True)
