"""A plain numpy (f64) Qwen3 forward pass over a safetensors checkpoint, read with its own
header parser, one layer at a time. Independent of the Rust code; used by the fixture
generators."""
import json
import os
import struct

import numpy as np


class Reference:
    def __init__(self, model_dir):
        self.cfg = cfg = json.load(open(os.path.join(model_dir, "config.json")))
        path = os.path.join(model_dir, "model.safetensors")
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
        self.D, self.HD = cfg["hidden_size"], cfg["head_dim"]
        self.NH, self.NKV, self.L = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["num_hidden_layers"]
        self.EPS = cfg["rms_norm_eps"]
        self.inv_freq = cfg["rope_theta"] ** (-np.arange(0, self.HD, 2, dtype=np.float64) / self.HD)

    def tensor(self, name, rows=None):
        info = self.header[name]
        b, e = info["data_offsets"]
        if info["dtype"] == "BF16":
            bits = np.frombuffer(self.raw[b:e], dtype="<u2").astype(np.uint32) << 16
            x = bits.view(np.float32)
        else:
            assert info["dtype"] == "F32"
            x = np.frombuffer(self.raw[b:e], dtype="<f4")
        x = x.reshape(info["shape"])
        return (x if rows is None else x[rows]).astype(np.float64)

    def rms(self, x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.EPS) * w

    def rope(self, x, pos):  # x: [T, heads, HD]
        HD = self.HD
        ang = pos[:, None] * self.inv_freq[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        a, b = x[..., : HD // 2], x[..., HD // 2:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    def logits(self, ids):
        """Logits of the last position."""
        T, HD, NH, NKV = len(ids), self.HD, self.NH, self.NKV
        t, rms = self.tensor, self.rms
        pos = np.arange(T, dtype=np.float64)
        x = t("model.embed_tokens.weight", rows=np.array(ids))
        mask = np.triu(np.full((T, T), -np.inf), 1)
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = rms(x, t(p + "input_layernorm.weight"))
            q = (h @ t(p + "self_attn.q_proj.weight").T).reshape(T, NH, HD)
            k = (h @ t(p + "self_attn.k_proj.weight").T).reshape(T, NKV, HD)
            v = (h @ t(p + "self_attn.v_proj.weight").T).reshape(T, NKV, HD)
            q = self.rope(rms(q, t(p + "self_attn.q_norm.weight")), pos)
            k = self.rope(rms(k, t(p + "self_attn.k_norm.weight")), pos)
            k, v = np.repeat(k, NH // NKV, axis=1), np.repeat(v, NH // NKV, axis=1)
            s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(HD) + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o = np.einsum("htu,uhd->thd", s, v).reshape(T, NH * HD)
            x = x + o @ t(p + "self_attn.o_proj.weight").T
            h = rms(x, t(p + "post_attention_layernorm.weight"))
            g, u = h @ t(p + "mlp.gate_proj.weight").T, h @ t(p + "mlp.up_proj.weight").T
            x = x + (g / (1 + np.exp(-g)) * u) @ t(p + "mlp.down_proj.weight").T
        last = rms(x[-1], t("model.norm.weight"))
        head = "model.embed_tokens.weight" if self.cfg.get("tie_word_embeddings") else "lm_head.weight"
        V = self.header[head]["shape"][0]
        out = np.empty(V)
        for r in range(0, V, 16384):  # in chunks: the full table in f64 may not fit
            out[r:r + 16384] = t(head, rows=slice(r, r + 16384)) @ last
        return out
