# RESEARCH 3.14: tables from ablate.py's texts and the (patched) binary's greedy texts. python3 ablate_report.py VAR ...
import json, os, sys
names = sys.argv[1:]; sys.argv = ['gap.py', 'x', '50']
import gap as G
def cer(pairs):
    e = n = 0
    for a, b in pairs:
        x, y = G.R.wer(list(G.R.norm_text(a)), list(G.R.norm_text(b))); e += x; n += y
    return 100 * e / max(1, n)
def tsv(name): return {l.split('\t')[0]: l.rstrip('\n').split('\t')[1] for l in open(f'{G.R.CACHE}/bin_dev50_{name}beam1.tsv', encoding='utf-8')}
ref = {os.path.basename(p): r for p, r in G.dev(50)}; plain = tsv('')
f = lambda a, b: f'{G.corpus([(a[k], b[k]) for k in ref]):.1f} / {cer([(a[k], b[k]) for k in ref]):.1f}' if any(a[k].strip() for k in ref) else 'no text'
print('WER / CER, %. "A vs B": B is the reference\n| variant | enc change | ours vs bin* | bin* vs bin | ours vs REF | bin* vs REF | ours vs plain bin | ours vs ours base | empty ours/bin* |\n|---|---|---|---|---|---|---|---|---|')
base = json.load(open(G.OUT + '/abl_base.json'))['hyp']
for n in names:
    d = json.load(open(f'{G.OUT}/abl_{n}.json')); o = d['hyp']; b = plain if n.startswith(('base', 'q4')) else tsv(n + '_')
    print(f"| {n} | {d['enc_change']:.3f} | {f(b, o)} | {f(plain, b)} | {f(ref, o)} | {f(ref, b)} | {f(plain, o)} | {f(base, o)} | {sum(not o[k].strip() for k in ref)}/{sum(not b[k].strip() for k in ref)} |")
