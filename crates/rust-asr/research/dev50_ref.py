# SPEC 5j S5, condition 1: the texts and token ids of the fixed formula (gap.py defaults) on dev-50, greedy and beam 4,
# the reference for examples/transcribe.rs.
#   python3 dev50_ref.py run PART(0|1)                      writes OUT/dev50_ref_PART.json (cached encoder outputs)
#   python3 dev50_ref.py list                               the 50 paths, one per line
#   python3 dev50_ref.py report TSV                         both conditions, from the output of transcribe with BEAMS 0,4
import json, os, sys
argv = sys.argv; sys.argv = ['gap.py', 'x', '50']
import gap as G
name = os.path.basename
OWN = set(json.load(open(G.Z.MODEL + '/config.json'))['text_config']['lang.0.own'])
def text(ids): return G.text([i for i in ids if set(G.Z.TOK[i].replace('▁', ' ')) <= OWN])  # as Model::decode since v0.3.1 (RESEARCH 3.17)
if argv[1] == 'list': print('\n'.join(p for p, r in G.dev(50)))
elif argv[1] == 'run':
    G.Wo32 = G.Wo32.astype('float64'); out = {}
    for p, r in G.dev(50)[int(argv[2])::2]:
        e = G.enc(p); out[name(p)] = dict(greedy=[int(k) for k in G.greedy(e)], beam=[int(k) for k in G.beam_search(e)])
        print(len(out), name(p), G.text(out[name(p)]['beam'])[:60], flush=True)
    G.save('dev50_ref_' + argv[2], out)
else:
    ref = dict((name(p), r) for p, r in G.dev(50)); want = {}
    for i in '01': want.update(json.load(open(f'{G.OUT}/dev50_ref_{i}.json')))
    assert set(want) == set(ref) and len(ref) == 50
    for mode, b, beam in (('greedy', '0', 1), ('beam', '4', 4)):
        rows = [x[:1] + x[2:] for x in (l.rstrip('\n').split('\t') for l in open(argv[2], encoding='utf-8')) if x[1] == b]
        got = {name(a): b for a, b, c in rows}; ids = {name(a): [int(k) for k in c.split()] for a, b, c in rows}; b = G.binary(beam)
        assert set(got) == set(ref), f'{len(got)} files'
        diff = [k for k in ref if got[k] != text(want[k][mode])]; di = [k for k in ref if ids[k] != want[k][mode]]
        print(f"{mode}: text equal to numpy {50 - len(diff)}/50, ids equal {50 - len(di)}/50; WER vs REF rust {G.corpus([(ref[k], got[k]) for k in ref]):.2f}%, "
              f"numpy {G.corpus([(ref[k], text(want[k][mode])) for k in ref]):.2f}%, binary {G.corpus([(ref[k], b[k]) for k in ref]):.2f}%; "
              f"rust vs binary {G.corpus([(b[k], got[k]) for k in ref]):.2f}%, exact text {sum(got[k] == b[k] for k in ref)}/50; empty {sum(not v.strip() for v in got.values())}, end-quote {sum(v.endswith(chr(34)) for v in got.values())}")
        for k in diff: print('  ', k, '\n    rust ', got[k], '\n    numpy', text(want[k][mode]))
