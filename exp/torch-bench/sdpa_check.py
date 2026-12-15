"""Which SDPA kernel runs for bf16 [16, 8, 512, 64] causal (forward + backward), and the pure-bf16 loss."""
import sys, torch, torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from torch.nn.attention import sdpa_kernel, SDPBackend
sys.path.insert(0, ".")
import bench
q, k, v = (torch.randn(16, 8, 512, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
with profile(activities=[ProfilerActivity.CUDA]) as p:
    F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
    torch.cuda.synchronize()
print("default backend kernels:", sorted({e.key[:70] for e in p.key_averages() if "flash" in e.key.lower() or "fmha" in e.key.lower() or "attention" in e.key.lower()}))
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):  # raises if flash cannot run these inputs
    F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
print("forced FLASH_ATTENTION: ok")
for mode in ("c", "pure"):
    m, step = bench.setup(mode, sys.argv[1])
    ids, tg = bench.batch(sys.argv[1], "cuda")
    print(mode, "loss", step.evaluate(ids, tg))
