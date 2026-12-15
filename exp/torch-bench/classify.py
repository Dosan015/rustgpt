"""Splits a kernel-time table (seconds or µs per step, name) into the five groups of the report.

  python classify.py rust NSYS_CSV STEPS     # nsys stats cuda_gpu_kern_sum + cuda_gpu_mem_time_sum csv
  python classify.py torch PROFILE_TXT       # bench.py profile output (µs per step \t count \t name)
"""
import csv, re, sys

GROUPS = ["matmul", "softmax/attention (+loss)", "norm+activation", "optimizer (+norm, clip, zero)", "rest"]


def group(name, torch):
    n = name.lower()
    if torch:
        if re.search(r"pytorch_flash|fmha", n):
            return GROUPS[1]
        if n.startswith("triton_tem"):  # max-autotune GEMM templates (epilogues fused in)
            return GROUPS[0]
        if re.search(r"adam|multi_tensor|foreach|_amp_|lerp|clip|norm_kernel|reduce_kernel.*norm|fill|zero", n) and "rsqrt" not in n:
            return GROUPS[3]
        if re.search(r"gemm|sgemm|cutlass(?!.*fmha)|xmma|cublas|ampere_|sm80|sm89|sm90|splitk|gemv|dot_kernel", n) and "fmha" not in n:
            return GROUPS[0]
        if re.search(r"fmha|attention|flash|softmax|nll|cross_entropy|logsumexp|sdpa|efficient", n):
            return GROUPS[1]
        if re.search(r"rsqrt|mean|pow|silu|sigmoid|mul", n):
            return GROUPS[2]
        return GROUPS[4]
    if n.startswith("gemm") or "gemm" in n:
        return GROUPS[0]
    if re.search(r"flash|softmax|rope|permute_heads|cross_entropy", n):
        return GROUPS[1]
    if re.search(r"rms|silu|to_bf16|widen", n):
        return GROUPS[2]
    if re.search(r"adamw|sum_squares|^scale|memset", n):
        return GROUPS[3]
    return GROUPS[4]


def main():
    kind = sys.argv[1]
    rows = []
    if kind == "rust":
        steps = int(sys.argv[3])
        for path in sys.argv[2].split(","):
            text = open(path).read()
            lines = [l for l in text.splitlines() if l.startswith('"') or l[:1].isdigit()]
            r = csv.reader(lines)
            for row in r:
                try:
                    total_ns = float(row[1])
                except (ValueError, IndexError):
                    continue
                name = row[-1]
                rows.append((total_ns / 1e3 / steps, name))
    else:
        for line in open(sys.argv[2]):
            us, _, name = line.rstrip("\n").split("\t", 2)
            rows.append((float(us), name))
    sums = {g: 0.0 for g in GROUPS}
    top = {g: [] for g in GROUPS}
    for us, name in rows:
        g = group(name, kind == "torch")
        sums[g] += us
        top[g].append((us, name))
    total = sum(sums.values())
    print(f"GPU time per step: {total / 1e3:.2f} ms")
    for g in GROUPS:
        print(f"  {g:32} {sums[g] / 1e3:7.2f} ms  {100 * sums[g] / total:5.1f}%")
        for us, name in sorted(top[g], reverse=True)[:6]:
            print(f"      {us / 1e3:7.3f} ms  {name[:110]}")


main()
