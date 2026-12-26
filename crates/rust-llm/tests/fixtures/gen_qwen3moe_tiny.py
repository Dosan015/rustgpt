"""A tiny random Qwen3-MoE (3 layers, GQA, q/k norms, 4 experts of width 24 with 2 per token and
norm_topk_prob false, layer 1 dense (mlp_only_layers) with width 40, untied embeddings, bf16
weights) and its f64 reference logits, for tests/families_test.rs (SPEC §5i E4.4).
    python3 gen_qwen3moe_tiny.py      (writes qwen3moe_tiny/)
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

D, NH, NKV, L, I, MI, E, K, V, HD = 32, 4, 2, 3, 40, 24, 4, 2, 264, 16
cfg = {
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_act": "silu",
    "vocab_size": V, "hidden_size": D, "intermediate_size": I, "moe_intermediate_size": MI,
    "num_experts": E, "num_experts_per_tok": K, "norm_topk_prob": False, "decoder_sparse_step": 1,
    "mlp_only_layers": [1], "num_hidden_layers": L, "num_attention_heads": NH, "num_key_value_heads": NKV,
    "head_dim": HD, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "rope_scaling": None, "attention_bias": False,
    "use_sliding_window": False, "sliding_window": None, "tie_word_embeddings": False, "max_position_embeddings": 256,
    "router_aux_loss_coef": 0.001, "output_router_logits": False,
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
        p + "self_attn.q_norm.weight": 1 + bf16((HD,), 0.1),
        p + "self_attn.k_norm.weight": 1 + bf16((HD,), 0.1),
        p + "self_attn.q_proj.weight": bf16((NH * HD, D), 0.3),
        p + "self_attn.k_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.v_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.o_proj.weight": bf16((D, NH * HD), 0.3),
    })
    if i in cfg["mlp_only_layers"]:
        tensors.update({p + "mlp.gate_proj.weight": bf16((I, D), 0.3), p + "mlp.up_proj.weight": bf16((I, D), 0.3),
                        p + "mlp.down_proj.weight": bf16((D, I), 0.3)})
    else:
        tensors[p + "mlp.gate.weight"] = bf16((E, D), 1.0)
        for e in range(E):
            tensors.update({p + f"mlp.experts.{e}.gate_proj.weight": bf16((MI, D), 0.3),
                            p + f"mlp.experts.{e}.up_proj.weight": bf16((MI, D), 0.3),
                            p + f"mlp.experts.{e}.down_proj.weight": bf16((D, MI), 0.3)})
# 1 + bf16 noise is not always exactly bf16: round the norms too
for k, x in tensors.items():
    tensors[k] = (x.astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32).reshape(x.shape)

out_dir = "qwen3moe_tiny"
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
prompt = [int(t) for t in np.random.default_rng(2).integers(0, V, 80)]
expected = {"prompt": prompt, "logits": [float(v) for v in ref.logits(prompt)],
            "prefix_logits": [float(v) for v in ref.logits(prompt[:3])]}
json.dump(expected, open(os.path.join(out_dir, "expected.json"), "w"))
print("wrote", out_dir)
