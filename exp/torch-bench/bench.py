"""PyTorch replica of rustgpt's L8 Llama model and training step.

12 layers, D 512, 8 heads (hd 64), T 512, vocab 8192, RMSNorm (eps 1e-5, pre-norm + final),
RoPE theta 1e4 (half-split pairs, as rotate_half), SwiGLU silu(gate)*fc of width 1376,
no biases, no weight tying, no dropout. Step: forward + backward, clip_grad_norm 1.0,
AdamW(lr 6e-4, betas 0.9/0.999, eps 1e-8, wd 0.01 on every parameter), zero_grad.

  python bench.py check DIR            # load rustgpt weights, compare the loss (f32 + f64)
  python bench.py bench a|b|c [STEPS] [WARMUP] [DIR]
  python bench.py profile b DIR OUT    # torch.profiler kernel table of mode b
"""
import math, statistics, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V, T, D, H, L, FF, B = 8192, 512, 512, 8, 12, 1376, 16
HD = D // H


PURE = False  # rustgpt's bf16 scheme without autocast (set by setup)


def lin(x, layer):
    """A product: in the pure-bf16 mode bf16 operands (the weight rounded from its f32 master)."""
    if PURE:
        return F.linear(x.to(torch.bfloat16), layer.weight.to(torch.bfloat16))
    return layer(x)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(D))

    def forward(self, x):
        x = x.float()
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight
        return y.to(torch.bfloat16) if PURE else y


def rope_tables(dtype, device):
    inv = [10000.0 ** (-(2 * i) / HD) for i in range(HD // 2)]  # f64, as rust-grad
    ang = np.array([[p * f for f in inv] for p in range(T)], dtype=np.float64)
    return torch.tensor(np.cos(ang), dtype=dtype, device=device), torch.tensor(np.sin(ang), dtype=dtype, device=device)


def rope(x, cos, sin):  # x [B, H, T, hd]; pairs (i, i + hd/2)
    dt = x.dtype
    x = x.float() if PURE else x
    a, b = x[..., : HD // 2], x[..., HD // 2 :]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(dt)


class Block(nn.Module):
    def __init__(self, sdpa):
        super().__init__()
        self.sdpa = sdpa
        self.ln1 = RMSNorm()
        self.q, self.k, self.v, self.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        self.ln2 = RMSNorm()
        self.gate, self.fc = nn.Linear(D, FF, bias=False), nn.Linear(D, FF, bias=False)
        self.proj = nn.Linear(FF, D, bias=False)

    def attn(self, x, cos, sin, mask):
        b, t, _ = x.shape
        heads = lambda y: y.view(b, t, H, HD).transpose(1, 2)
        q, k, v = rope(heads(lin(x, self.q)), cos, sin), rope(heads(lin(x, self.k)), cos, sin), heads(lin(x, self.v))
        if self.sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # by hand, as rustgpt's CPU model
            s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(HD))
            y = s.masked_fill(mask, float("-inf")).softmax(-1) @ v
        return lin(y.transpose(1, 2).reshape(b, t, D), self.o)

    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.ln1(x), cos, sin, mask).float()
        xn = self.ln2(x)
        return x + lin(F.silu(lin(xn, self.gate)) * lin(xn, self.fc), self.proj).float()


class Gpt(nn.Module):
    def __init__(self, sdpa):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block(sdpa) for _ in range(L))
        self.ln_f = RMSNorm()
        self.lm_head = nn.Linear(D, V, bias=False)

    def forward(self, ids, targets, cos, sin, mask):
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        logits = lin(self.ln_f(x), self.lm_head)
        return F.cross_entropy(logits.float().view(-1, V), targets.view(-1))

    def rust_order(self):
        """Parameters in rustgpt's parameters() order, with a flag: Linear (stored [in, out] there)."""
        out = [(self.emb.weight, False)]
        for b in self.blocks:
            out += [(b.ln1.weight, False), (b.q.weight, True), (b.k.weight, True), (b.v.weight, True), (b.o.weight, True),
                    (b.ln2.weight, False), (b.gate.weight, True), (b.fc.weight, True), (b.proj.weight, True)]
        return out + [(self.ln_f.weight, False), (self.lm_head.weight, True)]


def load(model, d):
    raw = np.fromfile(f"{d}/weights.f32", dtype="<f4")
    off = 0
    with torch.no_grad():
        for p, linear in model.rust_order():
            shape = tuple(reversed(p.shape)) if linear else tuple(p.shape)
            n = int(np.prod(shape))
            w = torch.from_numpy(raw[off : off + n].reshape(shape).copy())
            p.copy_(w.t() if linear else w)
            off += n
    assert off == raw.size, (off, raw.size)


def batch(d, device):
    tok = np.fromfile(f"{d}/batch.u32", dtype="<u4").astype(np.int64)
    return torch.tensor(tok[: B * T], device=device).view(B, T), torch.tensor(tok[B * T :], device=device).view(B, T)


def no_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def check(d):
    no_tf32()
    ref = open(f"{d}/loss.txt").read().split()
    rust_loss, rust_norm, rust_count = float(ref[0]), float(ref[1]), int(ref[2])
    dev = "cuda"
    for dtype in (torch.float32, torch.float64):
        for sdpa in (False, True):
            m = Gpt(sdpa).to(dev, dtype)
            n = sum(p.numel() for p in m.parameters())
            load(m, d)
            ids, tg = batch(d, dev)
            cos, sin = rope_tables(dtype, dev)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)
            loss = m(ids, tg, cos, sin, mask)
            loss.backward()
            norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in m.parameters()))
            print(f"{str(dtype):14} sdpa={sdpa!s:5} params {n} (rust {rust_count})  loss {float(loss):.9f} rust {rust_loss:.9f} "
                  f"rel {abs(float(loss) - rust_loss) / rust_loss:.2e}  grad-norm {norm:.6f} rust {rust_norm:.6f} rel {abs(norm - rust_norm) / rust_norm:.2e}")


def setup(mode, d):
    """mode: a | b | c, or '+'-joined options: c (autocast) | pure, fused, max (max-autotune)."""
    global PURE
    no_tf32()
    dev = "cuda"
    opts = set(mode.split("+"))
    PURE = "pure" in opts
    m = Gpt(sdpa="a" not in opts).to(dev)
    load(m, d)
    ids, tg = batch(d, dev)
    cos, sin = rope_tables(torch.float32, dev)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)
    # default (None, None) = foreach on CUDA; fused=True only with the 'fused' option
    opt = torch.optim.AdamW(m.parameters(), lr=6e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                            fused=True if "fused" in opts else None)
    if "a" in opts:
        fwd = m
    else:
        fwd = torch.compile(m, mode="max-autotune" if "max" in opts else None)
    graphs = "max" in opts  # max-autotune also captures CUDA graphs

    def step(ids=ids, tg=tg, lr=None):
        if graphs:
            torch.compiler.cudagraph_mark_step_begin()
        if lr is not None:
            for g in opt.param_groups:
                g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled="c" in opts):
            loss = fwd(ids, tg, cos, sin, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach().clone() if graphs else loss

    def evaluate(ids, tg):
        if graphs:
            torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled="c" in opts):
            return float(fwd(ids, tg, cos, sin, mask))
    step.evaluate = evaluate
    step.opt = opt
    return m, step


def bench(mode, steps, warmup, d):
    free0, total = torch.cuda.mem_get_info()
    m, step = setup(mode, d)
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    times, peak = [], 0
    for _ in range(steps):
        t0 = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        peak = max(peak, free0 - torch.cuda.mem_get_info()[0])
    med = statistics.median(times)
    print(f"RESULT mode={mode} params={sum(p.numel() for p in m.parameters())} median_ms={med:.3f} min_ms={min(times):.3f} "
          f"tokens_per_s={B * T / med * 1e3:.0f} vram_gb={peak / 1e9:.3f} max_alloc_gb={torch.cuda.max_memory_allocated() / 1e9:.3f} "
          f"loss={float(loss):.4f}")


def profile(mode, d, out):
    from torch.profiler import profile as prof, ProfilerActivity
    m, step = setup(mode, d)
    for _ in range(25):
        step()
    torch.cuda.synchronize()
    if out == "nsys":  # under nsys --capture-range=cudaProfilerApi (CUDA graphs: --cuda-graph-trace=node)
        torch.cuda.profiler.start()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    with prof(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(10):
            step()
        torch.cuda.synchronize()
    with open(out, "w") as f:
        for e in p.key_averages():
            if e.device_time_total > 0:
                f.write(f"{e.device_time_total / 10:.1f}\t{e.count // 10}\t{e.key}\n")


def train(mode, data, d):
    """The 1000-step quality run of rust-step train with the same weights, windows and schedule."""
    m, step = setup(mode, d)
    w = torch.tensor(np.fromfile(f"{data}/steps.u32", dtype="<u4").astype(np.int64), device="cuda").view(-1, B, T + 1)
    val = torch.tensor(np.fromfile(f"{data}/val.u32", dtype="<u4").astype(np.int64), device="cuda").view(-1, B, T + 1)
    steps, window = w.shape[0], 0.0
    for s in range(steps):
        lr = 6e-4 * (s + 1) / 100 if s < 100 else 6e-5 + 0.5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * (s - 100) / (steps - 100)))
        loss = float(step(w[s, :, :T].contiguous(), w[s, :, 1:].contiguous(), lr))
        window += loss
        if (s + 1) % 100 == 0:
            print(f"STEP {s + 1} loss {loss:.4f} mean100 {window / 100:.4f}", flush=True)
            window = 0.0
    v = [step.evaluate(val[i, :, :T].contiguous(), val[i, :, 1:].contiguous()) for i in range(val.shape[0])]
    print(f"VAL {sum(v) / len(v):.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(sys.argv[2])
    elif cmd == "bench":
        bench(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100, int(sys.argv[4]) if len(sys.argv) > 4 else 20,
              sys.argv[5] if len(sys.argv) > 5 else "/home/nvidia/torch-bench/l8")
    elif cmd == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "profile":
        profile(sys.argv[2], sys.argv[3], sys.argv[4])
