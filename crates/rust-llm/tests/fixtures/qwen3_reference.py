"""A plain numpy (f64) Qwen3, Llama, Mistral, Gemma 3 or Qwen3.5 forward pass over a safetensors checkpoint
(one file or shards with model.safetensors.index.json), read with its own header parser, one
layer at a time. Independent of the Rust code; used by the fixture generators. Llama has no
q_norm/k_norm; Llama 3.1+ scales RoPE (rope_type "llama3"). Mistral is Llama with a sliding
window (written after transformers' masking_utils.sliding_window_overlay: query i sees keys j with
i - window < j <= i; config.json without "sliding_window" means transformers' default 4096).

Qwen3.5 (model_type "qwen3_5", written after transformers' modeling_qwen3_5.py): the text
model's settings are in "text_config", tensors under "model.language_model."; layers are
Gated DeltaNet ("linear_attention") or attention with an output gate ("full_attention");
RoPE turns only the first partial_rotary_factor of each head; RMSNorm weights are offsets
from 1 except the gated norm inside DeltaNet. Text positions are equal in all three M-RoPE
sections, so M-RoPE is plain RoPE here.
Qwen3-MoE (model_type "qwen3_moe") and Mixtral ("mixtral"; Mistral's attention, no window by
default): sparse layers route each token to the top num_experts_per_tok experts of a softmax over
the router (mlp.gate / block_sparse_moe.gate; ties to the lower index), weights renormalised over
the chosen (Mixtral always, Qwen3-MoE with norm_topk_prob), SwiGLU experts (gate_proj/up_proj/
down_proj; w1/w3/w2). Qwen3-MoE layers in mlp_only_layers (or off the decoder_sparse_step) are dense.

Phi-3 (model_type "phi3", written after transformers' modeling_phi3.py): Llama with q, k and v in
one qkv_proj (rows of q, k, v) and gate and up in one gate_up_proj (gate rows first), an optional
sliding window (config.json's sliding_window, none without it) and partial_rotary_factor.

Gemma 3 (model_type "gemma3_text", or "gemma3" with "text_config" and tensors under
"language_model.model."; written after transformers' modeling_gemma3.py): the embedding times
sqrt(hidden_size), RMSNorm weights are offsets from 1, q_norm/k_norm, norms after attention and
before/after the MLP, GELU (tanh) gating, scores times query_pre_attn_scalar ** -0.5; sliding
layers (layer_types, or every layer but each sliding_window_pattern-th) see a window and use
rope_local_base_freq, global layers rope_theta with an optional linear rope_scaling (positions
divided by its factor). Defaults as Gemma3TextConfig: thetas 1e6 / 1e4, window 4096, pattern 6,
query_pre_attn_scalar 256, tied embeddings."""
import json
import os
import struct

import numpy as np


def llama3_scaled(inv_freq, s):
    """transformers' _compute_llama3_parameters, vectorised the same way, in f64."""
    old = s["original_max_position_embeddings"]
    low_wavelen, high_wavelen = old / s["low_freq_factor"], old / s["high_freq_factor"]
    wavelen = 2 * np.pi / inv_freq
    scaled = np.where(wavelen > low_wavelen, inv_freq / s["factor"], inv_freq)
    smooth = (old / wavelen - s["low_freq_factor"]) / (s["high_freq_factor"] - s["low_freq_factor"])
    smoothed = (1 - smooth) * scaled / s["factor"] + smooth * scaled
    medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
    return np.where(medium, smoothed, scaled)


class Reference:
    def __init__(self, model_dir):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.qwen35 = cfg["model_type"] == "qwen3_5"
        multimodal_gemma = cfg["model_type"] == "gemma3"
        tie = cfg.get("tie_word_embeddings")
        if self.qwen35 or multimodal_gemma:
            cfg = cfg["text_config"]
        self.gemma = cfg["model_type"] == "gemma3_text"
        self.phi3 = cfg["model_type"] == "phi3"
        self.mixtral = cfg["model_type"] == "mixtral"
        self.qwen3_moe = cfg["model_type"] == "qwen3_moe"
        self.cfg = cfg
        self.prefix = "model.language_model." if self.qwen35 else "language_model.model." if multimodal_gemma else "model."
        tie = cfg.get("tie_word_embeddings", tie)
        self.tied = (self.gemma if tie is None else tie)
        index = os.path.join(model_dir, "model.safetensors.index.json")
        files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
        self.header, self.raw = {}, {}
        for name in files:
            path = os.path.join(model_dir, name)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            self.raw[name] = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
            for k, v in header.items():
                self.header[k] = (name, v)
        self.D = cfg["hidden_size"]
        self.HD = cfg.get("head_dim") or self.D // cfg["num_attention_heads"]
        self.NH, self.NKV, self.L = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["num_hidden_layers"]
        self.EPS = cfg["rms_norm_eps"]
        theta = cfg["rope_parameters"]["rope_theta"] if self.qwen35 else cfg["rope_theta"]
        self.ROT = int(self.HD * cfg["rope_parameters"]["partial_rotary_factor"]) if self.qwen35 else int(self.HD * cfg.get("partial_rotary_factor", 1.0)) if self.phi3 else self.HD
        self.inv_freq = theta ** (-np.arange(0, self.ROT, 2, dtype=np.float64) / self.ROT)
        self.qk_norm = cfg["model_type"] in ("qwen3", "qwen3_5_text", "gemma3_text", "qwen3_moe")
        self.window = cfg.get("sliding_window", 4096) if cfg["model_type"] in ("mistral", "gemma3_text") else cfg.get("sliding_window") if self.phi3 or self.mixtral else None
        # mixture of experts: per layer whether it is sparse, and the router settings
        self.moe = None
        if self.qwen3_moe:
            step, dense = cfg.get("decoder_sparse_step", 1), cfg.get("mlp_only_layers", [])
            self.moe = dict(block="mlp", names=("gate_proj", "up_proj", "down_proj"), k=cfg["num_experts_per_tok"],
                            norm=cfg.get("norm_topk_prob", False), experts=cfg["num_experts"],
                            sparse=[i not in dense and (i + 1) % step == 0 for i in range(cfg["num_hidden_layers"])])
        elif self.mixtral:
            self.moe = dict(block="block_sparse_moe", names=("w1", "w3", "w2"), k=cfg["num_experts_per_tok"], norm=True,
                            experts=cfg["num_local_experts"], sparse=[True] * cfg["num_hidden_layers"])
        self.scale = 1 / np.sqrt(self.HD)
        L = self.L
        self.sliding = [self.window is not None] * L  # layers that use the window
        self.local_inv_freq = self.inv_freq
        scaling = cfg.get("rope_scaling")
        if self.gemma:
            assert cfg.get("final_logit_softcapping") is None and cfg.get("attn_logit_softcapping") is None
            freq = lambda theta: theta ** (-np.arange(0, self.HD, 2, dtype=np.float64) / self.HD)  # noqa: E731
            self.inv_freq = freq(cfg.get("rope_theta", 1e6))
            if scaling:
                assert scaling["rope_type"] == "linear"
                self.inv_freq = self.inv_freq / scaling["factor"]
            self.local_inv_freq = freq(cfg.get("rope_local_base_freq", 1e4))
            types = cfg.get("layer_types")
            pattern = cfg.get("sliding_window_pattern", 6)
            self.sliding = [t == "sliding_attention" for t in types] if types else [(i + 1) % pattern != 0 for i in range(L)]
            self.scale = cfg.get("query_pre_attn_scalar", 256) ** -0.5
        elif scaling:
            assert scaling["rope_type"] == "llama3"
            self.inv_freq = llama3_scaled(self.inv_freq, scaling)

    def tensor(self, name, rows=None):
        file, info = self.header[name]
        b, e = info["data_offsets"]
        raw = self.raw[file]
        # rows are picked before converting: a whole embedding table may not fit in RAM
        if info["dtype"] == "BF16":
            bits = np.frombuffer(raw[b:e], dtype="<u2").reshape(info["shape"])
            bits = bits if rows is None else bits[rows]
            return ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        assert info["dtype"] == "F32"
        x = np.frombuffer(raw[b:e], dtype="<f4").reshape(info["shape"])
        return (x if rows is None else x[rows]).astype(np.float64)

    def norm_weight(self, name):
        """An RMSNorm weight; Qwen3.5 and Gemma 3 store it as an offset from 1."""
        w = self.tensor(self.prefix + name)
        return 1 + w if self.qwen35 or self.gemma else w

    def rms(self, x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.EPS) * w

    def rope(self, x, pos, inv_freq):  # x: [T, heads, HD]; only the first ROT values turn
        R = self.ROT
        ang = pos[:, None] * inv_freq[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        a, b, rest = x[..., : R // 2], x[..., R // 2: R], x[..., R:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin, rest], -1)

    def attention(self, p, h, pos, mask, inv_freq):
        T, HD, NH, NKV = h.shape[0], self.HD, self.NH, self.NKV
        t = lambda n: self.tensor(p + n)  # noqa: E731
        gate = None
        if self.phi3:  # one qkv_proj: the rows of q, then k, then v
            qkv = h @ t("self_attn.qkv_proj.weight").T
            q, kv = qkv[:, : NH * HD], qkv[:, NH * HD:]
        else:
            q = h @ t("self_attn.q_proj.weight").T
        if self.qwen35:  # per head: HD query values, then HD gate values
            q = q.reshape(T, NH, 2 * HD)
            q, gate = q[..., :HD], q[..., HD:].reshape(T, NH * HD)
        q = q.reshape(T, NH, HD)
        if self.phi3:
            k, v = kv[:, : NKV * HD].reshape(T, NKV, HD), kv[:, NKV * HD:].reshape(T, NKV, HD)
        else:
            k = (h @ t("self_attn.k_proj.weight").T).reshape(T, NKV, HD)
            v = (h @ t("self_attn.v_proj.weight").T).reshape(T, NKV, HD)
        if self.qk_norm:
            q = self.rms(q, self.norm_weight(p[len(self.prefix):] + "self_attn.q_norm.weight"))
            k = self.rms(k, self.norm_weight(p[len(self.prefix):] + "self_attn.k_norm.weight"))
        q, k = self.rope(q, pos, inv_freq), self.rope(k, pos, inv_freq)
        k, v = np.repeat(k, NH // NKV, axis=1), np.repeat(v, NH // NKV, axis=1)
        s = np.einsum("thd,uhd->htu", q, k) * self.scale + mask
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("htu,uhd->thd", s, v).reshape(T, NH * HD)
        if gate is not None:
            o = o / (1 + np.exp(-gate))
        return o @ t("self_attn.o_proj.weight").T

    def delta_net(self, p, h):
        """Gated DeltaNet, token by token (transformers' torch_recurrent_gated_delta_rule)."""
        c = self.cfg
        T = h.shape[0]
        NK, NV, DK, DV = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        t = lambda n: self.tensor(p + "linear_attn." + n)  # noqa: E731
        silu = lambda x: x / (1 + np.exp(-x))  # noqa: E731
        qkv = h @ t("in_proj_qkv.weight").T  # [T, 2·NK·DK + NV·DV]
        w = t("conv1d.weight")[:, 0, :]  # [channels, K]: causal depthwise convolution
        K = w.shape[1]
        padded = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv])
        qkv = silu(sum(padded[j:j + T] * w[:, j] for j in range(K)))
        q = qkv[:, :NK * DK].reshape(T, NK, DK)
        k = qkv[:, NK * DK:2 * NK * DK].reshape(T, NK, DK)
        v = qkv[:, 2 * NK * DK:].reshape(T, NV, DV)
        l2 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)  # noqa: E731
        q, k = np.repeat(l2(q), NV // NK, axis=1) / np.sqrt(DK), np.repeat(l2(k), NV // NK, axis=1)
        beta = 1 / (1 + np.exp(-(h @ t("in_proj_b.weight").T)))  # [T, NV]
        a = h @ t("in_proj_a.weight").T + t("dt_bias")
        softplus = np.where(a > 20, a, np.log1p(np.exp(np.minimum(a, 20))))
        g = -np.exp(t("A_log")) * softplus  # [T, NV], log of the decay
        state = np.zeros((NV, DK, DV))
        out = np.zeros((T, NV, DV))
        for i in range(T):
            state *= np.exp(g[i])[:, None, None]
            kv = np.einsum("hkv,hk->hv", state, k[i])
            delta = (v[i] - kv) * beta[i][:, None]
            state += k[i][:, :, None] * delta[:, None, :]
            out[i] = np.einsum("hkv,hk->hv", state, q[i])
        z = (h @ t("in_proj_z.weight").T).reshape(T, NV, DV)
        out = self.rms(out, t("norm.weight")) * silu(z)  # gated RMSNorm: weight used as is
        return out.reshape(T, NV * DV) @ t("out_proj.weight").T

    def mixture(self, p, h):
        """Qwen3-MoE / Mixtral: softmax over the router's logits, the top k (ties: lower index),
        weights renormalised over them if asked, and the chosen SwiGLU experts summed."""
        m, t = self.moe, lambda n: self.tensor(p + n)  # noqa: E731
        logits = h @ t(m["block"] + ".gate.weight").T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        out = np.zeros_like(h)
        for r in range(h.shape[0]):
            chosen = sorted(np.argsort(-probs[r], kind="stable")[: m["k"]])
            w = probs[r, chosen] / (probs[r, chosen].sum() if m["norm"] else 1.0)
            for e, we in zip(chosen, w):
                g_, u_, d_ = (t(f"{m['block']}.experts.{e}.{n}.weight") for n in m["names"])
                g, u = h[r] @ g_.T, h[r] @ u_.T
                out[r] += we * ((g / (1 + np.exp(-g)) * u) @ d_.T)
        return out

    def logits(self, ids):
        """Logits of the last position."""
        T = len(ids)
        t, rms, P = self.tensor, self.rms, self.prefix
        pos = np.arange(T, dtype=np.float64)
        x = t(P + "embed_tokens.weight", rows=np.array(ids))
        if self.gemma:
            x = x * np.sqrt(self.D)
        causal = np.triu(np.full((T, T), -np.inf), 1)
        windowed = causal
        if self.window is not None:  # keys more than window - 1 positions back are hidden
            windowed = causal + np.tril(np.full((T, T), -np.inf), -self.window)
        n = self.norm_weight
        for i in range(self.L):
            p = f"{P}layers.{i}."
            h = rms(x, n(f"layers.{i}.input_layernorm.weight"))
            if self.qwen35 and self.cfg["layer_types"][i] == "linear_attention":
                x = x + self.delta_net(p, h)
            elif self.gemma:
                local = self.sliding[i]
                o = self.attention(p, h, pos, windowed if local else causal, self.local_inv_freq if local else self.inv_freq)
                x = x + rms(o, n(f"layers.{i}.post_attention_layernorm.weight"))
            else:
                x = x + self.attention(p, h, pos, windowed if self.sliding[i] else causal, self.inv_freq)
            pre = "pre_feedforward_layernorm" if self.gemma else "post_attention_layernorm"
            h = rms(x, n(f"layers.{i}.{pre}.weight"))
            if self.moe is not None and self.moe["sparse"][i]:
                x = x + self.mixture(p, h)
                continue
            if self.phi3:  # one gate_up_proj: gate rows first (transformers' chunk(2))
                gu = h @ t(p + "mlp.gate_up_proj.weight").T
                g, u = gu[:, : gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
            else:
                g, u = h @ t(p + "mlp.gate_proj.weight").T, h @ t(p + "mlp.up_proj.weight").T
            if self.gemma:  # gelu(approximate="tanh")
                act = 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3)))
                down = (act * u) @ t(p + "mlp.down_proj.weight").T
                x = x + rms(down, n(f"layers.{i}.post_feedforward_layernorm.weight"))
            else:
                x = x + (g / (1 + np.exp(-g)) * u) @ t(p + "mlp.down_proj.weight").T
        last = rms(x[-1], n("norm.weight"))
        head = P + "embed_tokens.weight" if self.tied else "lm_head.weight"
        V = self.header[head][1]["shape"][0]
        out = np.empty(V)
        for r in range(0, V, 16384):  # in chunks: the full table in f64 may not fit
            out[r:r + 16384] = t(head, rows=slice(r, r + 16384)) @ last
        return out
