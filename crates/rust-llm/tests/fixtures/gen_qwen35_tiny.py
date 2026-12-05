"""A tiny random Qwen3.5 hybrid (Gated DeltaNet and gated-attention layers, partial RoPE, the
config.json layout of Qwen3_5ForConditionalGeneration with "text_config", bf16 weights) and
its f64 reference logits, for tests/qwen35_model_test.rs.
    python3 gen_qwen35_tiny.py      (writes qwen35_tiny/)
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

D, NH, NKV, HD, I, V = 32, 4, 2, 16, 40, 264
NK, NV, DK, DV, K = 2, 4, 8, 8, 4
TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
text = {
    "model_type": "qwen3_5_text", "hidden_act": "silu", "attention_bias": False, "attn_output_gate": True,
    "full_attention_interval": 3, "layer_types": TYPES, "head_dim": HD, "hidden_size": D,
    "intermediate_size": I, "linear_conv_kernel_dim": K, "linear_key_head_dim": DK,
    "linear_num_key_heads": NK, "linear_num_value_heads": NV, "linear_value_head_dim": DV,
    "max_position_embeddings": 256, "mlp_only_layers": [], "num_attention_heads": NH,
    "num_hidden_layers": len(TYPES), "num_key_value_heads": NKV, "rms_norm_eps": 1e-6,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000.0, "rope_type": "default"},
    "tie_word_embeddings": True, "vocab_size": V, "mtp_num_hidden_layers": 0,
}
cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": text,
       "tie_word_embeddings": True, "vision_config": {"depth": 1}}
rng = np.random.default_rng(3)


def bf16(x):
    """Rounds to a value bf16 represents exactly (top 16 bits of f32)."""
    x = np.asarray(x, dtype=np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32).reshape(x.shape)


def normal(shape, scale):
    return bf16(rng.standard_normal(shape) * scale)


P = "model.language_model."
tensors = {P + "embed_tokens.weight": normal((V, D), 1.0), P + "norm.weight": normal((D,), 0.1),
           # left out by the converter's --skip, never read
           "model.visual.blocks.0.attn.qkv.weight": normal((8, 4), 1.0)}
for i, kind in enumerate(TYPES):
    p = f"{P}layers.{i}."
    tensors.update({
        p + "input_layernorm.weight": normal((D,), 0.1),  # offsets from 1
        p + "post_attention_layernorm.weight": normal((D,), 0.1),
        p + "mlp.gate_proj.weight": normal((I, D), 0.3),
        p + "mlp.up_proj.weight": normal((I, D), 0.3),
        p + "mlp.down_proj.weight": normal((D, I), 0.3),
    })
    if kind == "linear_attention":
        a = p + "linear_attn."
        tensors.update({
            a + "in_proj_qkv.weight": normal((2 * NK * DK + NV * DV, D), 0.3),
            a + "in_proj_z.weight": normal((NV * DV, D), 0.3),
            a + "in_proj_b.weight": normal((NV, D), 0.3),
            a + "in_proj_a.weight": normal((NV, D), 0.3),
            a + "conv1d.weight": normal((2 * NK * DK + NV * DV, 1, K), 0.5),
            a + "A_log": bf16(np.log(rng.uniform(0.5, 8, NV))),
            a + "dt_bias": bf16(1 + rng.standard_normal(NV) * 0.5),
            a + "norm.weight": bf16(1 + rng.standard_normal(DV) * 0.1),  # used as is
            a + "out_proj.weight": normal((D, NV * DV), 0.3),
        })
    else:
        tensors.update({
            p + "self_attn.q_proj.weight": normal((NH * HD * 2, D), 0.3),
            p + "self_attn.k_proj.weight": normal((NKV * HD, D), 0.3),
            p + "self_attn.v_proj.weight": normal((NKV * HD, D), 0.3),
            p + "self_attn.o_proj.weight": normal((D, NH * HD), 0.3),
            p + "self_attn.q_norm.weight": normal((HD,), 0.1),
            p + "self_attn.k_norm.weight": normal((HD,), 0.1),
        })

out_dir = "qwen35_tiny"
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
prompt = [int(t) for t in np.random.default_rng(4).integers(0, V, 60)]
expected = {"prompt": prompt, "logits": [float(v) for v in ref.logits(prompt)],
            "prefix_logits": [float(v) for v in ref.logits(prompt[:5])]}
json.dump(expected, open(os.path.join(out_dir, "expected.json"), "w"))
print("wrote", out_dir, "logit range", min(expected["logits"]), max(expected["logits"]))
