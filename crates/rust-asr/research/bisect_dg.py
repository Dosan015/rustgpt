# RESEARCH 3.13 step 4: decgrid's best decoder against the patched binary (gate0, langemb0) and the plain binary.
import sys, os, json
sys.argv = ['gap.py', 'x', '50']
import gap as G, decgrid as D
V = json.loads(os.environ.get('DG_VAR', '{"place": "post_mixed", "glu": "ab", "act": "wavenet", "lang": "out", "pad": "sos_thru"}'))
name = os.environ['VAR']; v, eo = dict(V), dict(G.ENC_OLD)
if name == 'gate0': v['place'] = 'off'
if name == 'langemb0': eo['lang_embed'] = False
files = G.dev(50); b = G.binary(1)
pb = {l.split('\t')[0]: l.rstrip('\n').split('\t')[1] for l in open(G.R.CACHE + f'/bin_dev50_{name}_beam1.tsv', encoding='utf-8')}
hyp = [G.text(D.greedy(D.Z.lin(G.enc(p, eo), 'joiner.encoder_proj'), v)) for p, r in files]
k = [os.path.basename(p) for p, r in files]
G.save('bisect_dg_' + name, dict(v=v, hyp=hyp, files=k))
print(f"{name}: ours vs REF {G.corpus([(r, h) for (p, r), h in zip(files, hyp)]):.1f}%  patched bin vs REF {G.corpus([(r, pb[f]) for (p, r), f in zip(files, k)]):.1f}%  "
      f"ours vs patched bin {G.corpus([(pb[f], h) for f, h in zip(k, hyp)]):.1f}%  ours vs plain bin {G.corpus([(b[f], h) for f, h in zip(k, hyp)]):.1f}%  {v}", flush=True)
