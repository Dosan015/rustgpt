# RESEARCH 3.14: beam 4 (gap.beam_search, merge) with the best decgrid decoder, full context, dev-50 files PART::2.
#   python3 beam_dg.py 0 & python3 beam_dg.py 1; python3 beam_dg.py report
import sys, os, json
part = sys.argv[1]; sys.argv = ['gap.py', 'x', '50']
import gap as G, decgrid as D
V = dict(place='post_mixed', glu='ab', act='wavenet', lang='out', pad='sos_thru'); ENC = dict(chunk=-1, left=-1)
if part == 'report':
    hyp = {}
    for i in '01': hyp.update(json.load(open(f'{G.OUT}/beam_dg_{i}.json')))
    b1, b4 = G.binary(1), G.binary(4); ref = {os.path.basename(p): r for p, r in G.dev(50)}
    for n, a, b in [('ours beam 4 vs REF', ref, hyp), ('binary beam 4 vs REF', ref, b4), ('ours beam 4 vs binary beam 4', b4, hyp), ('binary beam 1 vs binary beam 4', b4, b1)]:
        print(f'{n}: {G.corpus([(a[k], b[k]) for k in ref]):.1f}%')
    print('empty', sum(not h.strip() for h in hyp.values()), 'end-quote', sum(h.endswith('"') for h in hyp.values()))
else:
    # beam_search passes the last NCTX = 6 tokens: all the context the two convolutions see
    G.dproj = lambda y, o: D.Z.lin(D.states(y, V)[-1:], 'joiner.decoder_proj')[0]
    G.Wo32 = G.Wo32.astype('float64')  # same values; saves a conversion per joiner call
    files = G.dev(50)[int(part)::2]; hyp = {}
    for p, r in files:
        hyp[os.path.basename(p)] = G.text(G.beam_search(G.enc(p, ENC), dict(joint_scale=1.0)))
        print(len(hyp), hyp[os.path.basename(p)][:80], flush=True)
    G.save(f'beam_dg_{part}', hyp)
