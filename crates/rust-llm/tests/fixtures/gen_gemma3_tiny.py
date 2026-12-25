"""A tiny random Mistral (2 layers, GQA, untied embeddings, head_dim 12 ≠ hidden / heads, a
sliding window of 7 positions, bf16 weights) and its f64 reference logits, for
tests/graph_test.rs (SPEC §5i E4).
    python3 gen_mistral_tiny.py      (writes mistral_tiny/)
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

D, NH, NKV, L, I, V, HD, W = 32, 4, 2, 3, 40, 264, 12, 7
cfg = {
    "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text", "hidden_activation": "gelu_pytorch_tanh",
    "vocab_size": V, "hidden_size": D, "intermediate_size": I, "num_hidden_layers": L,
    "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "sliding_window": W,
    "sliding_window_pattern": 3, "query_pre_attn_scalar": 16, "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0, "rope_scaling": {"rope_type": "linear", "factor": 4.0},
    "final_logit_softcapping": None, "attn_logit_softcapping": None, "max_position_embeddings": 256,
}

rng = np.random.default_rng(1)


def bf16(shape, scale):
    """Random values that bf16 represents exactly (top 16 bits of f32)."""
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).astype(np.uint32).view(np.float32).reshape(shape)


# RMSNorm weights are offsets from 1
tensors = {"model.embed_tokens.weight": bf16((V, D), 0.3), "model.norm.weight": bf16((D,), 0.1)}
for i in range(L):
    p = f"model.layers.{i}."
    tensors.update({
        p + "input_layernorm.weight": bf16((D,), 0.1),
        p + "post_attention_layernorm.weight": bf16((D,), 0.1),
        p + "pre_feedforward_layernorm.weight": bf16((D,), 0.1),
        p + "post_feedforward_layernorm.weight": bf16((D,), 0.1),
        p + "self_attn.q_norm.weight": bf16((HD,), 0.1),
        p + "self_attn.k_norm.weight": bf16((HD,), 0.1),
        p + "self_attn.q_proj.weight": bf16((NH * HD, D), 0.3),
        p + "self_attn.k_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.v_proj.weight": bf16((NKV * HD, D), 0.3),
        p + "self_attn.o_proj.weight": bf16((D, NH * HD), 0.3),
        p + "mlp.gate_proj.weight": bf16((I, D), 0.3),
        p + "mlp.up_proj.weight": bf16((I, D), 0.3),
        p + "mlp.down_proj.weight": bf16((D, I), 0.3),
    })
out_dir = "gemma3_tiny"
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
# long enough (80 > 7 positions) for the window and the two RoPE bases to matter
prompt = [int(t) for t in np.random.default_rng(2).integers(0, V, 80)]
expected = {"prompt": prompt, "logits": [float(v) for v in ref.logits(prompt)],
            "prefix_logits": [float(v) for v in ref.logits(prompt[:3])]}
json.dump(expected, open(os.path.join(out_dir, "expected.json"), "w"))
print("wrote", out_dir)
