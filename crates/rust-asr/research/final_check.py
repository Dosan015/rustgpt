# RESEARCH 3.15: the fixed defaults give the texts of 3.14 (greedy, beam 4 on dev files), then test-20 measured once.
#   python3 final_check.py dev [N] | test PART | report
import sys, os, json
cmd = sys.argv[1]; arg = sys.argv[2] if len(sys.argv) > 2 else None; sys.argv = ['gap.py', 'x', '50']
import gap as G
G.Wo32 = G.Wo32.astype('float64')  # same values; saves a conversion per joiner call
name = os.path.basename
if cmd == 'dev':
    g = json.load(open(G.OUT + '/abl_base.json'))['hyp']; b = {}
    for i in '01': b.update(json.load(open(f'{G.OUT}/beam_dg_{i}.json')))
    for p, r in G.dev(int(arg or 10)):
        e = G.enc(p); print(name(p), G.text(G.greedy(e)) == g[name(p)], G.text(G.beam_search(e)) == b[name(p)], flush=True)
elif cmd == 'test':
    h = {name(p): G.text(G.beam_search(G.enc(p))) for p, r in G.R.test_files(20)[int(arg)::2]}; G.save('test20_' + arg, h); print(len(h))
else:
    h = {}
    for i in '01': h.update(json.load(open(f'{G.OUT}/test20_{i}.json')))
    b = {l.split('\t')[0]: l.rstrip('\n').split('\t')[1] for l in open(G.R.CACHE + '/bin_test20_beam4.tsv', encoding='utf-8')}
    f = [(name(p), r) for p, r in G.R.test_files(20)]; print(len(f), len(h), len(b), 'words', sum(len(G.R.norm_text(r).split()) for k, r in f))
    print(f"ours beam 4 {G.corpus([(r, h[k]) for k, r in f]):.1f}%  binary beam 4 {G.corpus([(r, b[k]) for k, r in f]):.1f}%  ours vs binary {G.corpus([(b[k], h[k]) for k, r in f]):.1f}%  empty {sum(not h[k].strip() for k, r in f)}")
