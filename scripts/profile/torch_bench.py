#!/usr/bin/env python3
"""PyTorch twin of rust-cuda's `model_bench`, for nsys comparisons only.

PyTorch is not a project dependency: run this from a venv outside the repository
(`python3 -m venv ~/torch-venv && ~/torch-venv/bin/pip install torch`).

The model is rust-gpt's Llama: token embedding + dropout, pre-norm blocks with RMSNorm,
q/k/v with RoPE (rotate_half, base 10 000), causal attention with dropout on the
probabilities, output projection + dropout, SwiGLU MLP (hidden = 8D/3 rounded up to 32)
+ dropout, final RMSNorm, untied lm_head, cross-entropy. No biases. bf16 autocast with
f32 weights (as the PyTorch comparison in SPEC §5d), SDPA forced to flash.

Inputs are model_bench's: ids[i] = 7919·i mod V, targets[i] = (104729·i + 1) mod V.

    python torch_bench.py --mode compile                      # sozkz50 shape, forward + backward
    python torch_bench.py --mode compile --optimizer --accum 2   # a whole training step

Under nsys, only the measured steps are captured (`--capture-range=cudaProfilerApi`):
compilation and warm-up stay out of the report.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--embd", type=int, default=576)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--mode", choices=["eager", "compile", "max-autotune"], default="compile")
    p.add_argument("--steps", type=int, default=10, help="measured (and captured) steps")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--optimizer", action="store_true", help="add clipping (1.0) and fused AdamW (lr 6e-4, wd 0.1)")
    p.add_argument("--accum", type=int, default=1, help="micro-batches per step (with --optimizer)")
    return p.parse_args()


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Block(nn.Module):
    def __init__(self, d, heads, hidden, p):
        super().__init__()
        self.heads, self.p = heads, p
        self.n1 = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.n2 = nn.RMSNorm(d, eps=1e-5)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).unbind(2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           dropout_p=self.p if self.training else 0.0, is_causal=True)
        x = x + F.dropout(self.proj(y.transpose(1, 2).reshape(b, t, d)), self.p, self.training)
        xn = self.n2(x)
        return x + F.dropout(self.down(F.silu(self.gate(xn)) * self.up(xn)), self.p, self.training)


class Llama(nn.Module):
    def __init__(self, a):
        super().__init__()
        d, hd = a.embd, 64
        hidden = -(-8 * d // 3)
        hidden = -(-hidden // 32) * 32
        self.p = a.dropout
        self.wte = nn.Embedding(a.vocab, d)
        self.blocks = nn.ModuleList(Block(d, d // hd, hidden, a.dropout) for _ in range(a.layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.head = nn.Linear(d, a.vocab, bias=False)
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        f = torch.outer(torch.arange(a.block, dtype=torch.float64), inv)
        f = torch.cat((f, f), dim=-1)
        self.register_buffer("cos", f.cos().float()[:, None, :], persistent=False)  # [t, 1, hd]
        self.register_buffer("sin", f.sin().float()[:, None, :], persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, targets):
        x = F.dropout(self.wte(ids), self.p, self.training)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))


def main():
    a = parse()
    assert a.embd % 64 == 0, "head size 64, as the fused attention of rustgpt-gpu"
    dev = torch.device("cuda")
    torch.manual_seed(1)
    model = Llama(a).to(dev).train()
    params = sum(p.numel() for p in model.parameters())
    n = a.batch * a.block
    i = torch.arange(n, dtype=torch.int64)
    ids = ((i * 7919) % a.vocab).view(a.batch, a.block).to(dev)
    targets = ((i * 104_729 + 1) % a.vocab).view(a.batch, a.block).to(dev)

    run = model if a.mode == "eager" else torch.compile(model, mode=None if a.mode == "compile" else "max-autotune")
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.1, fused=True) if a.optimizer else None

    def step():
        for _ in range(a.accum if opt else 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = run(ids, targets)
            (loss / (a.accum if opt else 1)).backward()
        if opt:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            for p in model.parameters():
                p.grad = None
        return loss

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        t0 = time.time()
        for _ in range(a.warmup):
            step()
        torch.cuda.synchronize()
        print(f"warm-up (compilation included) {time.time() - t0:.1f} s")
        torch.cuda.profiler.start()
        start = time.time()
        for s in range(a.steps):
            torch.cuda.nvtx.range_push(f"step {s}")
            loss = step()
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        secs = (time.time() - start) / a.steps
        torch.cuda.profiler.stop()

    tokens = n * (a.accum if opt else 1)
    what = f"training step ({a.accum} × forward + backward, clip, AdamW)" if opt else "forward + backward"
    print(f"{a.layers} layers, D {a.embd}, {params / 1e6:.1f}M parameters, batch {a.batch} × {a.block}, mode {a.mode}")
    print(f"{what} {secs * 1e3:.1f} ms → {tokens / secs:.0f} tokens/s (loss {loss.item():.3f}), "
          f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
