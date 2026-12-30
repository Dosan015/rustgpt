# Cache the encoder output (chunk 16 / left 128) for the first N dev files.
import sys, time
import rnnt as R
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
O = dict(chunk=16, left=128)  # same cache key as rnnt.py runs
for i, (p, ref) in enumerate(R.dev_files(N)):
    t = time.time(); e = R.enc_out(p, O); print(i, p.split('/')[-1], e.shape, f'{time.time() - t:.0f} s', flush=True)
