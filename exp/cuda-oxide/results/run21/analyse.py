"""Per-SM block counts and timelines from trace_probe CSV (run,block,sm,start_ns,end_ns)."""
import sys, collections, statistics as st
rows = [tuple(map(int, l.split(","))) for l in open(sys.argv[1])]
for run in sorted({r[0] for r in rows}):
    rs = [r for r in rows if r[0] == run]
    span = max(r[4] for r in rs)
    per = collections.defaultdict(list)
    for _, b, sm, t0, t1 in rs: per[sm].append((t0, t1, b))
    counts = collections.Counter(len(v) for v in per.values())
    # max concurrency per SM
    def maxconc(v):
        ev = sorted([(t0, 1) for t0, _, _ in v] + [(t1, -1) for _, t1, _ in v], key=lambda e: (e[0], e[1]))
        c = m = 0
        for _, d in ev: c += d; m = max(m, c)
        return m
    conc = collections.Counter(maxconc(v) for v in per.values())
    dur = [t1 - t0 for _, _, _, t0, t1 in rs]
    # blocks running alone at their end vs paired
    print(f"run {run}: span {span/1e3:.1f} us, SMs used {len(per)}, blocks per SM {dict(sorted(counts.items()))}, max concurrent per SM {dict(sorted(conc.items()))}")
    print(f"   block duration us: min {min(dur)/1e3:.1f} median {st.median(dur)/1e3:.1f} max {max(dur)/1e3:.1f}")
    # SM finish times
    fin = sorted(max(t1 for _, t1, _ in v) for v in per.values())
    print(f"   SM finish us: first {fin[0]/1e3:.1f} median {fin[len(fin)//2]/1e3:.1f} last {fin[-1]/1e3:.1f}")
    starts = sorted({t0 for _, _, _, t0, _ in rs})
    late = sorted(t0 for _, _, _, t0, _ in rs if t0 > 1000)
    if late: print(f"   later block starts us: first {late[0]/1e3:.1f} median {late[len(late)//2]/1e3:.1f} last {late[-1]/1e3:.1f} ({len(late)} blocks)")
    if len(sys.argv) > 2:
        for sm in sorted(per)[:int(sys.argv[2])]:
            print("   SM", sm, " ".join(f"[{t0/1e3:.0f}-{t1/1e3:.0f}]" for t0, t1, _ in sorted(per[sm])))
