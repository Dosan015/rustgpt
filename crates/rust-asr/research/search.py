import score, proto, numpy as np, itertools, sys, json, warnings
warnings.filterwarnings('ignore')
SPACE = dict(
    lnorm=['rms', 'rms_off', 'ballast', 'none'],
    back=['T_sqrt_in', 'T', 'T_sqrt_out', 'pinv'],
    proj_norm=['sqrt_in', 'none'],
    combine=['rs_sum', 'last'],
    stack_residual=[True, False],
    embed_act=['swooshR', 'swooshL', 'silu', 'relu'],
    convnext_act=['swooshL', 'swooshR', 'silu', 'gelu'],
    ff_act=['swooshL', 'swooshR', 'silu', 'relu'],
    conv_act=['swooshR', 'swooshL', 'silu', 'none'],
    conv_glu_swap=[False, True],
    vg_order=[''.join(p) for p in itertools.permutations('svg')],
    s_act=['tanh', 'sigmoid'],
    g_act=['none', 'sigmoid', 'silu'],
    vg_from_norm=[True, False],
    attn_in_norm=[True, False],
    q_scale=[True, False],
    norm_eps_inside=[True, False],
    out_norm_first=[True, False],
    lang_embed=[True, False],
)
def ev(o):
    try: return score.evaluate(o)
    except Exception as e: return -1e9
o = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
best = ev(o); print('start', round(best, 2), flush=True)
for rnd in range(2):
    for k, vals in SPACE.items():
        for v in vals:
            if o.get(k, vals[0]) == v: continue
            t = dict(o); t[k] = v; s = ev(t)
            if s > best + 0.01:
                best, o = s, t; print(f'  {k}={v}: {s:.2f}', flush=True)
    print('round', rnd, round(best, 2), json.dumps(o), flush=True)
