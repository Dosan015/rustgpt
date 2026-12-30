# Coordinate search over the encoder hypotheses (proto.py options) with the length-controlled matching score of
# eqmatch.py: 8 audios × 6 s against 8 texts × their first 12 tokens, double-centred; z = mean centred diagonal /
# std of the off-diagonal. Text priors and lengths cancel, so only acoustic content can raise z (chance ≈ 0).
#
#   python3 zsearch.py START.json STATE.json      # STATE.json is rewritten after every improvement (resume from it)
import itertools, json, os, sys, time, warnings
import numpy as np
import eqmatch

warnings.filterwarnings('ignore')
# Under the null z ≈ N(0, 0.35²) for 8 audios: accept only a 3σ gain over max(best, 0).
THRESHOLD = float(os.environ.get('THRESHOLD', '1.05'))
SPACE = dict(
    lnorm=['biasnorm_exp', 'rms_exp', 'rms', 'biasnorm', 'ballast'],
    in_log=[True, False], out_log=[False, True],
    norm_eps_inside=[True, False],
    back=['T_sqrt_in', 'T', 'T_sqrt_out', 'pinv'], proj_norm=['sqrt_in', 'none'],
    combine=['rs_sum', 'last'], stack_residual=[True, False],
    embed_act=['swooshR', 'swooshL', 'silu', 'relu'], convnext_act=['swooshL', 'swooshR', 'silu', 'gelu'],
    ff_act=['swooshL', 'swooshR', 'silu', 'relu'], conv_act=['swooshR', 'swooshL', 'silu', 'none'],
    conv_glu_swap=[False, True], vg_order=[''.join(p) for p in itertools.permutations('svg')],
    s_act=['tanh', 'sigmoid'], g_act=['none', 'sigmoid', 'silu'], vg_from_norm=[True, False],
    attn_in_norm=[True, False], q_scale=[True, False],
    out_norm_first=[True, False], lang_embed=[True, False],
)

def ev(o):
    try:
        z, rank = eqmatch.contrast(eqmatch.matrix(o))
        return float(z), float(rank)
    except Exception as e:
        return -1e9, 99.0

if __name__ == '__main__':
    start, state = sys.argv[1], sys.argv[2]
    o = json.load(open(state if os.path.exists(state) else start))
    o = o.get('options', o)
    t0 = time.time()
    best, brank = ev(o)
    print(f'start z {best:.3f} rank {brank:.2f} ({time.time() - t0:.0f} s) {json.dumps(o)}', flush=True)
    for rnd in range(int(os.environ.get('ROUNDS', '3'))):
        changed = False
        for k, vals in SPACE.items():
            for v in vals:
                if o.get(k, vals[0]) == v: continue
                t = dict(o); t[k] = v
                z, rank = ev(t)
                print(f'  try {k}={v}: z {z:.3f} rank {rank:.2f} ({time.time() - t0:.0f} s)', flush=True)
                if z > max(best, 0.0) + THRESHOLD:
                    best, brank, o, changed = z, rank, t, True
                    print(f'  ACCEPT {k}={v}: z {z:.3f} rank {rank:.2f}', flush=True)
                    json.dump({'z': best, 'rank': brank, 'options': o}, open(state, 'w'), ensure_ascii=False)
        print(f'round {rnd} z {best:.3f} rank {brank:.2f} {json.dumps(o)}', flush=True)
        if not changed: break
