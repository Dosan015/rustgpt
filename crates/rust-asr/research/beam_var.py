# RESEARCH 3.12: beam 4 (gap.beam_search, merge) on dev-50 for one decoder variant, files PART::2
import sys, os, json
part, var = int(sys.argv[1]), sys.argv[2]
sys.argv = ['gap.py', 'x', '50']
import gap as G
o = {**G.DEC_OLD, **{'x0': dict(conv2='off'), 'first': dict(order='conv2_first'), 'base': {}}[var]}
files = G.dev()[part::2]
hyp = [G.text(G.beam_search(G.enc(p, G.ENC_OLD), o)) for p, r in files]
G.save(f'beam_{var}_{part}', dict(files=[os.path.basename(p) for p, r in files], refs=[r for p, r in files], hyp=hyp))
print(var, part, G.corpus([(r, h) for (p, r), h in zip(files, hyp)]))
