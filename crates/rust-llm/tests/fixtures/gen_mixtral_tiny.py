"""A tiny random Mixtral (2 layers, GQA, no head_dim (hidden / heads), 4 experts of width 40 with 2
per token, a sliding window of 7 positions, untied embeddings, bf16 weights) and its f64 reference
logits, for tests/families_test.rs (SPEC §5i E4.4).
    python3 gen_mixtral_tiny.py      (writes mixtral_tiny/)
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

D, NH, NKV, L, I, E, K, V, W = 32, 4, 2, 2, 40, 4, 2, 264, 7
HD = D // NH
cfg = {
    "architectures": ["MixtralForCausalLM"], "model_type": "mixtral", "hidden_act": "silu",
    "vocab_size": V, "hidden_size": D, "intermediate_size": I, "num_local_experts": E, "num_experts_per_tok": K,
    "num_hidden_layers": L, "num_attention_heads": NH, "num_key_value_heads": NKV, "sliding_window": W,
    "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": False, "max_position_embeddings": 256,
    "router_aux_loss_coef": 0.02, "output_router_logits": False,
}

rng = np.random.default_rng(1)


def bf16(shape, scale):
    """Random values that bf16 represents exactly (top 16 bits of f32)."""
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).astype(np.uint32).view(np.float32).reshape(shape)


tensors = {"model.embed_tokens.weight": bf16((V, D), 1.0), "model.norm.weight": 1 + bf16((D,), 0.1),
           "lm_head.weight": bf16((V, D), 0.3)}
for i in range(L):
    p = f"model.layers.{i}."
    tensors.update({
        p + "input_layernorm.weight": 1 + bf16((D,), 0.1),
        p + "post_attention_layernorm.weight": 1 + bf16((D,), 0.1),
        p + "self_attn.q_proj.weight": bf16((NH * HD, D), 0.3),
        p + "self_attn.k_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.v_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.o_proj.weight": bf16((D, NH * HD), 0.3),
        p + "block_sparse_moe.gate.weight": bf16((E, D), 1.0),
    })
    for e in range(E):
        tensors.update({p + f"block_sparse_moe.experts.{e}.w1.weight": bf16((I, D), 0.3),
                        p + f"block_sparse_moe.experts.{e}.w3.weight": bf16((I, D), 0.3),
                        p + f"block_sparse_moe.experts.{e}.w2.weight": bf16((D, I), 0.3)})
# 1 + bf16 noise is not always exactly bf16: round the norms too
for k, x in tensors.items():
    tensors[k] = (x.astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32).reshape(x.shape)

out_dir = "mixtral_tiny"
os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
header, data = {}, b""
for name in sorted(tensors):
    bits = (tensors[name].view(np.uint32) >> 16).astype("<u2").tobytes()
    header[name] = {"dtype": "BF16", "shape": list(tensors[name].shape), "data_offsets": [len(data), len(data) + len(bits)]}
    data += bits
h = json.dumps(header).encode()
with open(os.path.join(out_dir, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(h)) + h + data)

ref = Reference(out_dir)
# long enough (80 > 7 positions) for the window to matter
prompt = [int(t) for t in np.random.default_rng(2).integers(0, V, 80)]
expected = {"prompt": prompt, "logits": [float(v) for v in ref.logits(prompt)],
            "prefix_logits": [float(v) for v in ref.logits(prompt[:3])]}
json.dump(expected, open(os.path.join(out_dir, "expected.json"), "w"))
print("wrote", out_dir)
