//! A Qwen3/Llama decoder on the device for generation: one token per call, every layer
//! recorded into one [`Commands`] batch, as `rust_llm::qwen3::Qwen3::forward`.

use rust_llm::qwen3::{Matrix, Qwen3};

use crate::error::{Error, Result};
use crate::kernel::{Commands, Kernel, KernelArg};
use crate::ops::{source, Ops, Q8Vector, Q8Weights, RopeTables};
use crate::Buffer;

const DECODE: &str = include_str!("kernels/decode.comp");

/// Invocations per workgroup of the attention kernels.
const GROUP: usize = 64;
/// Most workgroups of one attention dispatch (they stride over the work).
const MAX_GROUPS: usize = 1024;

/// One layer's weights on the device, and its part of the KV cache.
struct Layer {
    input_norm: Buffer<f32>,
    post_norm: Buffer<f32>,
    qk_norm: Option<(Buffer<f32>, Buffer<f32>)>,
    q: Q8Weights,
    k: Q8Weights,
    v: Q8Weights,
    o: Q8Weights,
    gate: Q8Weights,
    up: Q8Weights,
    down: Q8Weights,
    /// `[context, kv_heads · head_dim]`.
    keys: Buffer<f32>,
    values: Buffer<f32>,
}

/// The intermediate vectors of one token.
struct Scratch {
    x: Buffer<f32>,
    h: Buffer<f32>,
    q: Buffer<f32>,
    k: Buffer<f32>,
    v: Buffer<f32>,
    attn: Buffer<f32>,
    proj: Buffer<f32>,
    gate: Buffer<f32>,
    up: Buffer<f32>,
    act: Buffer<f32>,
    logits: Buffer<f32>,
    /// `[heads, context]`.
    scores: Buffer<f32>,
    /// `1 / Σ` per head.
    inv: Buffer<f32>,
    rstd: Buffer<f32>,
    rstd_q: Buffer<f32>,
    rstd_k: Buffer<f32>,
    /// The quantised inputs of the products: width `d`, `heads · head_dim`, `intermediate`.
    xd: Q8Vector,
    xa: Q8Vector,
    xf: Q8Vector,
}

/// The decoder's kernels beyond [`Ops`].
struct Kernels {
    store: Kernel,
    scores: Kernel,
    softmax: Kernel,
    values: Kernel,
}

/// A Qwen3 or Llama model on the device for generation, with its KV cache: [`GpuDecoder::forward`]
/// runs one token and returns its logits, as `Qwen3::forward` with a one-token slice.
///
/// Every layer matrix and the output table must be `Q8_0` (a `--dtype q8` file); the
/// embedding table may be of any type (its row is read on the host). The products give the
/// CPU's bits for the same quantised inputs ([`Ops::q8_matvec`]); RMSNorm, the activation
/// quantisation, the softmax and SiLU use the device's division, square root and `exp`, so
/// the logits agree with the CPU's to about 1e-4 relative, not bit for bit. LoRA adapters
/// and Qwen3.5 are not supported. The KV cache is `f32`, allocated for `context` positions
/// up front: `2 · layers · context · kv_heads · head_dim · 4` bytes.
pub struct GpuDecoder<'m> {
    model: &'m Qwen3,
    ops: &'m Ops,
    kernels: Kernels,
    layers: Vec<Layer>,
    norm: Buffer<f32>,
    head: Q8Weights,
    /// The token ids of the head's rows when the output vocabulary is limited.
    head_ids: Option<Vec<u32>>,
    rope: RopeTables,
    s: Scratch,
    embedding: Vec<f32>,
    context: usize,
    len: usize,
}

impl std::fmt::Debug for GpuDecoder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuDecoder({} layers, {}/{} positions, {:?})", self.layers.len(), self.len, self.context, self.ops.device())
    }
}

/// A layer matrix on the device; only `Q8_0` is supported.
fn q8(ops: &Ops, what: &str, m: &Matrix) -> Result<Q8Weights> {
    match m {
        Matrix::Q8(m) => ops.q8_weights(m.quants(), m.scales(), m.rows(), m.cols()),
        _ => Err(Error::Config(format!("GpuDecoder: {what} is not Q8_0 (convert the model with --dtype q8)"))),
    }
}

fn u32_of(what: &str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Config(format!("GpuDecoder: {what} {v} exceeds u32")))
}

impl<'m> GpuDecoder<'m> {
    /// Uploads `model`'s weights to `ops`'s device and allocates a KV cache for `context`
    /// positions.
    ///
    /// # Errors
    /// [`Error::Config`] if the model is a Qwen3.5 hybrid, has a LoRA adapter, a partial
    /// rotary dimension, or a layer matrix or output table that is not `Q8_0`, or if
    /// `context` is 0 or exceeds `max_position_embeddings`; [`Error::Compile`] or
    /// [`Error::Vulkan`] from compiling the kernels or allocating memory.
    pub fn new(ops: &'m Ops, model: &'m Qwen3, context: usize) -> Result<Self> {
        let c = model.config();
        if model.has_adapter() {
            return Err(Error::Config("GpuDecoder: LoRA adapters are not supported".into()));
        }
        if context == 0 || context > c.max_position_embeddings {
            return Err(Error::Config(format!("GpuDecoder: a context of {context} positions (the model allows {})", c.max_position_embeddings)));
        }
        if c.rotary_dim != c.head_dim {
            return Err(Error::Config("GpuDecoder: partial rotary embeddings are not supported".into()));
        }
        let (d, hd, nh, nkv, ff) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size);
        let dev = ops.device();
        let width = nkv * hd;
        let cache_len = context.checked_mul(width).ok_or_else(|| Error::Config("GpuDecoder: the KV cache is too large".into()))?;
        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let a = model.attention_layer(i).ok_or_else(|| Error::Config(format!("GpuDecoder: layer {i} is not a softmax-attention layer of a Qwen3 or Llama model")))?;
            let name = |m: &str| format!("layer {i} {m}");
            layers.push(Layer {
                input_norm: dev.upload(a.input_norm)?,
                post_norm: dev.upload(a.post_norm)?,
                qk_norm: match a.qk_norm {
                    Some((qn, kn)) => Some((dev.upload(qn)?, dev.upload(kn)?)),
                    None => None,
                },
                q: q8(ops, &name("q"), a.q)?,
                k: q8(ops, &name("k"), a.k)?,
                v: q8(ops, &name("v"), a.v)?,
                o: q8(ops, &name("o"), a.o)?,
                gate: q8(ops, &name("gate"), a.gate)?,
                up: q8(ops, &name("up"), a.up)?,
                down: q8(ops, &name("down"), a.down)?,
                keys: dev.alloc(cache_len)?,
                values: dev.alloc(cache_len)?,
            });
        }
        let (head, ids) = model.output_head();
        let head = q8(ops, "the output table", head)?;
        // the CPU's angles: (p · inv_freq) in f64, then sin/cos rounded to f32
        let half = hd / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(context * half), Vec::with_capacity(context * half));
        for p in 0..context {
            for &f in model.inv_freq() {
                let (s, co) = (p as f64 * f).sin_cos();
                cos.push(co as f32);
                sin.push(s as f32);
            }
        }
        let rope = ops.rope_tables(&cos, &sin, half)?;
        let alloc = |n: usize| dev.alloc::<f32>(n);
        let s = Scratch {
            x: alloc(d)?,
            h: alloc(d)?,
            q: alloc(nh * hd)?,
            k: alloc(width)?,
            v: alloc(width)?,
            attn: alloc(nh * hd)?,
            proj: alloc(d)?,
            gate: alloc(ff)?,
            up: alloc(ff)?,
            act: alloc(ff)?,
            logits: alloc(head.rows())?,
            scores: alloc(nh.checked_mul(context).ok_or_else(|| Error::Config("GpuDecoder: the context is too large".into()))?)?,
            inv: alloc(nh)?,
            rstd: alloc(1)?,
            rstd_q: alloc(nh)?,
            rstd_k: alloc(nkv)?,
            xd: ops.q8_vector(d)?,
            xa: ops.q8_vector(nh * hd)?,
            xf: ops.q8_vector(ff)?,
        };
        let compile = |name: &str, row: bool| {
            let mut defines = vec![(name, "1"), ("WG", "64u")];
            if row {
                defines.push(("ROW_REDUCE", "1"));
            }
            dev.compile(&source(DECODE), &format!("decode.comp ({name})"), &defines)
        };
        ops.compile_decoder()?;
        let kernels = Kernels { store: compile("KV_STORE", false)?, scores: compile("ATTN_SCORES", false)?, softmax: compile("ATTN_SOFTMAX", true)?, values: compile("ATTN_VALUES", false)? };
        Ok(Self {
            model,
            ops,
            kernels,
            layers,
            norm: dev.upload(model.final_norm())?,
            head,
            head_ids: ids.map(<[u32]>::to_vec),
            rope,
            s,
            embedding: vec![0.0; d],
            context,
            len: 0,
        })
    }

    /// Tokens processed so far (the next token's position).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions the KV cache holds.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Keeps at most the first `len` positions; the next token goes to position
    /// `min(len, self.len())`.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Forgets every token (a new conversation).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Runs `token` at position [`GpuDecoder::len`] through the model, stores its keys and
    /// values, and returns its logits (`vocab_size` values; with a limited output vocabulary
    /// the other logits are `−∞`, as on the CPU).
    ///
    /// # Errors
    /// [`Error::Config`] if `token` is outside the embedding table or the KV cache is full;
    /// [`Error::Vulkan`] if the device fails. Nothing is changed on error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let c = self.model.config();
        if self.len == self.context {
            return Err(Error::Config(format!("GpuDecoder: the KV cache is full ({} positions)", self.context)));
        }
        self.model.embedding().row(token as usize, &mut self.embedding).map_err(|e| Error::Config(format!("GpuDecoder: token {token}: {e}")))?;
        self.s.x.copy_from_host(&self.embedding)?;
        let mut cmd = self.ops.device().commands()?;
        for layer in &self.layers {
            self.record_layer(&mut cmd, layer)?;
        }
        let (ops, s) = (self.ops, &self.s);
        ops.rms_norm(&mut cmd, &s.x, &self.norm, &s.h, &s.rstd, c.rms_norm_eps)?;
        ops.q8_quantize(&mut cmd, &s.h, &s.xd)?;
        ops.q8_matvec(&mut cmd, &self.head, &s.xd, &s.logits)?;
        cmd.submit()?;
        let kept = s.logits.download()?;
        self.len += 1;
        Ok(match &self.head_ids {
            None => kept,
            Some(ids) => {
                let mut logits = vec![f32::NEG_INFINITY; c.vocab_size];
                for (&id, &v) in ids.iter().zip(&kept) {
                    logits[id as usize] = v;
                }
                logits
            }
        })
    }

    /// Records one layer for the token at position `self.len`.
    fn record_layer(&self, cmd: &mut Commands, l: &Layer) -> Result<()> {
        let c = self.model.config();
        let (ops, s, eps) = (self.ops, &self.s, c.rms_norm_eps);
        let (hd, nh, nkv) = (c.head_dim, c.num_heads, c.num_kv_heads);
        let width = nkv * hd;
        let (pos, visible) = (self.len, self.len + 1);
        // attention
        ops.rms_norm(cmd, &s.x, &l.input_norm, &s.h, &s.rstd, eps)?;
        ops.q8_quantize(cmd, &s.h, &s.xd)?;
        ops.q8_matvec(cmd, &l.q, &s.xd, &s.q)?;
        ops.q8_matvec(cmd, &l.k, &s.xd, &s.k)?;
        ops.q8_matvec(cmd, &l.v, &s.xd, &s.v)?;
        if let Some((qn, kn)) = &l.qk_norm {
            ops.rms_norm(cmd, &s.q, qn, &s.q, &s.rstd_q, eps)?;
            ops.rms_norm(cmd, &s.k, kn, &s.k, &s.rstd_k, eps)?;
        }
        ops.rope(cmd, &s.q, &self.rope, [1, 1, nh, hd], pos, false)?;
        ops.rope(cmd, &s.k, &self.rope, [1, 1, nkv, hd], pos, false)?;
        let k = &self.kernels;
        let groups = |n: usize| [n.div_ceil(GROUP).clamp(1, MAX_GROUPS) as u32, 1, 1];
        let (n, offset, ctx) = (u32_of("width", width)?, u32_of("offset", pos * width)?, u32_of("context", self.context)?);
        cmd.dispatch(&k.store, groups(width), &[s.k.arg(), s.v.arg(), l.keys.arg(), l.values.arg(), n.into(), offset.into()])?;
        let dims = [u32_of("heads", nh)?, u32_of("group", nh / nkv)?, u32_of("head_dim", hd)?, n, u32_of("positions", visible)?, ctx];
        let scale = 1.0 / (hd as f32).sqrt();
        let mut args = vec![s.q.arg(), l.keys.arg(), s.scores.arg()];
        args.extend(dims.map(KernelArg::from));
        args.push(scale.into());
        cmd.dispatch(&k.scores, groups(nh * visible), &args)?;
        cmd.dispatch(&k.softmax, [nh.min(MAX_GROUPS) as u32, 1, 1], &[s.scores.arg(), s.inv.arg(), dims[0].into(), dims[4].into(), ctx.into()])?;
        let mut args = vec![s.scores.arg(), l.values.arg(), s.inv.arg(), s.attn.arg()];
        args.extend(dims.map(KernelArg::from));
        cmd.dispatch(&k.values, groups(nh * hd), &args)?;
        ops.q8_quantize(cmd, &s.attn, &s.xa)?;
        ops.q8_matvec(cmd, &l.o, &s.xa, &s.proj)?;
        ops.add_assign(cmd, &s.x, &s.proj)?;
        // feed-forward
        ops.rms_norm(cmd, &s.x, &l.post_norm, &s.h, &s.rstd, eps)?;
        ops.q8_quantize(cmd, &s.h, &s.xd)?;
        ops.q8_matvec(cmd, &l.gate, &s.xd, &s.gate)?;
        ops.q8_matvec(cmd, &l.up, &s.xd, &s.up)?;
        ops.silu_mul(cmd, &s.gate, &s.up, &s.act)?;
        ops.q8_quantize(cmd, &s.act, &s.xf)?;
        ops.q8_matvec(cmd, &l.down, &s.xf, &s.proj)?;
        ops.add_assign(cmd, &s.x, &s.proj)
    }
}

/// `generate` and `chat` of `rustllm-vk` run on this engine. Tokens go through one by one (no
/// batched prompt yet). Errors become `rust_llm` errors: argument errors stay
/// [`rust_llm::Error::Config`] (a chat reports them and goes on), device errors become
/// [`rust_llm::Error::Io`] (they end the program).
impl rust_llm::session::Engine for GpuDecoder<'_> {
    fn forward(&mut self, tokens: &[u32]) -> rust_llm::Result<Vec<f32>> {
        let Some((&last, first)) = tokens.split_last() else {
            return Err(rust_llm::Error::Config("GpuDecoder: no tokens to run".into()));
        };
        if self.len + tokens.len() > self.context {
            return Err(rust_llm::Error::Config(format!(
                "GpuDecoder: {} tokens do not fit: {} of {} positions are used",
                tokens.len(),
                self.len,
                self.context
            )));
        }
        let llm = to_llm;
        for &t in first {
            GpuDecoder::forward(self, t).map_err(llm)?;
        }
        GpuDecoder::forward(self, last).map_err(llm)
    }

    fn truncate(&mut self, len: usize) -> usize {
        GpuDecoder::truncate(self, len);
        self.len
    }
}

/// A `rust_llm` error for `e`: argument errors stay [`rust_llm::Error::Config`], everything
/// else (device failures, Vulkan unavailable) becomes [`rust_llm::Error::Io`].
pub(crate) fn to_llm(e: Error) -> rust_llm::Error {
    match e {
        Error::Config(m) => rust_llm::Error::Config(m),
        Error::Llm(e) => e,
        other => rust_llm::Error::Io(other.to_string()),
    }
}
