//! A model as a graph of operations (SPEC §5i, stage E1): built once from an `.rglm` file by an
//! architecture builder, then run by an executor. The CPU executor is here; the CUDA and Vulkan
//! executors (stages E2, E6) run the same graph with their own kernels, so a new architecture is
//! a new builder and a new operation is one kernel per backend, instead of a new model per backend.
//!
//! Every value is a `t × width` matrix of `f32` (`t` = tokens in the call, row-major). Nodes are
//! in execution order and read only earlier nodes. The CPU executor calls the very functions
//! [`Qwen3`](crate::qwen3::Qwen3) uses, in the same order, so a graph built from a Qwen3 or Llama
//! file gives `Qwen3::forward`'s logits bit for bit (`tests/graph_test.rs`).

use crate::qwen3::{attend_f32, causal_conv_silu, delta_rule, rms_norm, rope, sigmoid, silu, Architecture, DeltaNetConfig, LayerKind, Matrix, Qwen3Config, read_matrix, read_vector, rope_frequencies};
use crate::rglm::Rglm;
use crate::session::{Backend, Engine, Model};
use crate::{Error, Result};

/// The index of a node, which is also the value it produces.
pub type ValueId = usize;
/// The index of a weight in [`Graph::weights`].
pub type WeightId = usize;

/// One operation. Widths are per row; `t` rows go through every node.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// The rows of the input tokens in an embedding table (`vocab × width`).
    Embed {
        /// The table.
        table: WeightId,
    },
    /// RMSNorm of every group of `group` values (a whole row, or one head): `x / √(mean(x²) + eps) ⊙ w`,
    /// the mean in `f64`.
    RmsNorm {
        /// Input.
        x: ValueId,
        /// The weight vector (`group` values).
        weight: WeightId,
        /// ε.
        eps: f32,
        /// Values per group.
        group: usize,
    },
    /// `x · Wᵀ` with a stored matrix (`out × in`), as `Matrix::matmul`: one token through the
    /// 8-bit-input product for `Q8`/`Q4`.
    MatMul {
        /// Input.
        x: ValueId,
        /// The matrix.
        w: WeightId,
    },
    /// Rotate-half RoPE on the first `rotary` values of every head of `head_dim` values with the
    /// frequencies [`Graph::rope_tables`]`[table]`; row `i` is at position `start + i`.
    Rope {
        /// Input.
        x: ValueId,
        /// Values per head.
        head_dim: usize,
        /// Rotated values per head.
        rotary: usize,
        /// The frequency table (Gemma 3: 0 global layers, 1 sliding ones; others only 0).
        table: usize,
    },
    /// `x · factor` (Gemma 3's embedding scale).
    Scale {
        /// Input.
        x: ValueId,
        /// The factor.
        factor: f32,
    },
    /// `gelu_tanh(gate) ⊙ up` (Gemma 3's MLP; PyTorch's `gelu(approximate="tanh")`).
    GeluMul {
        /// Gate.
        gate: ValueId,
        /// Up projection.
        up: ValueId,
    },
    /// Causal softmax attention with grouped key/value heads; appends `k` and `v` to KV cache
    /// `cache` and attends over the cached positions (the last `window` of them, if given),
    /// scores `q·k` times `scale`.
    Attention {
        /// Queries (`heads · head_dim`).
        q: ValueId,
        /// Keys (`kv_heads · head_dim`).
        k: ValueId,
        /// Values (`kv_heads · head_dim`).
        v: ValueId,
        /// Query heads.
        heads: usize,
        /// Key/value heads.
        kv_heads: usize,
        /// Values per head.
        head_dim: usize,
        /// The KV cache of this node.
        cache: usize,
        /// Multiplies the scores (1/√head_dim in most models).
        scale: f32,
        /// Positions a query sees, itself included (sliding window); `None` = all.
        window: Option<usize>,
    },
    /// A mixture of experts (Qwen3-MoE, Mixtral). Per row: one logit per expert from `router`
    /// (`experts × width`, as [`Op::MatMul`]), their softmax (in `f64`), the `top_k` largest (ties:
    /// the lower index) with weights `p` (divided by their sum when `normalize`), then
    /// `Σ w · down(silu(gate · x) ⊙ up · x)` over the chosen experts, added in ascending expert
    /// order. The rows an expert is chosen for go through its matrices together.
    Moe {
        /// Input.
        x: ValueId,
        /// The router (`experts × width`).
        router: WeightId,
        /// Each expert's gate, up and down matrices.
        experts: Vec<[WeightId; 3]>,
        /// Experts per row.
        top_k: usize,
        /// Whether the chosen weights are divided by their sum.
        normalize: bool,
    },
    /// `silu(gate) ⊙ up`.
    SiluMul {
        /// Gate.
        gate: ValueId,
        /// Up projection.
        up: ValueId,
    },
    /// `a + b`.
    Add {
        /// Left.
        a: ValueId,
        /// Right.
        b: ValueId,
    },
    /// The last row only (`t` becomes 1 for the nodes reading it).
    LastRow {
        /// Input.
        x: ValueId,
    },
    /// Every row cut into chunks of `2 · chunk` values; keeps part `part` (0: the first `chunk`,
    /// 1: the second) of each (Qwen3.5's query/gate pairs per head).
    Deinterleave {
        /// Input.
        x: ValueId,
        /// Values per part.
        chunk: usize,
        /// 0 or 1.
        part: usize,
    },
    /// `x ⊙ sigmoid(gate)`.
    SigmoidMul {
        /// Input.
        x: ValueId,
        /// Gate.
        gate: ValueId,
    },
    /// Per group of `group` values: RMSNorm with `weight`, then `⊙ silu(gate)` (DeltaNet's output).
    GatedRmsNorm {
        /// Input.
        x: ValueId,
        /// Gate (same width).
        gate: ValueId,
        /// The weight vector (`group` values).
        weight: WeightId,
        /// ε.
        eps: f32,
        /// Values per group.
        group: usize,
    },
    /// A causal depthwise convolution over the kept rows of state `state` and the new rows, then
    /// SiLU; the state keeps the last `kernel − 1` rows.
    CausalConvSilu {
        /// Input.
        x: ValueId,
        /// Taps `[channels][kernel]`.
        taps: WeightId,
        /// Taps per channel.
        kernel: usize,
        /// The state slot (`(kernel − 1) × channels` values).
        state: usize,
    },
    /// The gated delta rule (Qwen3.5's Gated DeltaNet) over the convolved `qkv`, with update
    /// strengths `b` and decays `a`; state slot `state` holds the per-head matrices.
    DeltaRule {
        /// Queries, keys and values after the convolution.
        qkv: ValueId,
        /// Update strengths (before the sigmoid), one per value head.
        b: ValueId,
        /// Decays (before softplus), one per value head.
        a: ValueId,
        /// `A_log` per value head.
        a_log: WeightId,
        /// `dt_bias` per value head.
        dt_bias: WeightId,
        /// Head counts and widths.
        sizes: DeltaSizes,
        /// The state slot (`value_heads × key_dim × value_dim` values).
        state: usize,
    },
}

impl Op {
    /// The values the operation reads, in argument order.
    pub fn inputs(&self) -> Vec<ValueId> {
        match *self {
            Op::Embed { .. } => Vec::new(),
            Op::RmsNorm { x, .. } | Op::MatMul { x, .. } | Op::Rope { x, .. } | Op::Scale { x, .. } | Op::LastRow { x } | Op::Deinterleave { x, .. } | Op::CausalConvSilu { x, .. } => vec![x],
            Op::GeluMul { gate, up } | Op::SiluMul { gate, up } => vec![gate, up],
            Op::Add { a, b } => vec![a, b],
            Op::SigmoidMul { x, gate } | Op::GatedRmsNorm { x, gate, .. } => vec![x, gate],
            Op::Attention { q, k, v, .. } => vec![q, k, v],
            Op::Moe { x, .. } => vec![x],
            Op::DeltaRule { qkv, b, a, .. } => vec![qkv, b, a],
        }
    }
}

/// The head counts and widths of a DeltaNet layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaSizes {
    /// Query/key heads.
    pub key_heads: usize,
    /// Value heads.
    pub value_heads: usize,
    /// Width of a query/key head.
    pub key_dim: usize,
    /// Width of a value head.
    pub value_dim: usize,
}

impl DeltaSizes {
    fn config(self, kernel: usize) -> DeltaNetConfig {
        DeltaNetConfig { key_heads: self.key_heads, value_heads: self.value_heads, key_dim: self.key_dim, value_dim: self.value_dim, conv_kernel: kernel }
    }
}

/// A weight: a stored matrix or an `f32` vector.
#[derive(Debug, Clone)]
pub enum Weight {
    /// A matrix in its stored type.
    Matrix(Matrix),
    /// A vector.
    Vector(Vec<f32>),
}

/// A node: an operation and the width of the value it produces.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// The operation.
    pub op: Op,
    /// Values per row of its output.
    pub width: usize,
}

/// A model as a graph. The last node's rows are the logits of the output vocabulary: all
/// `vocab` token ids, or the sorted [`Graph::output_ids`] (the other logits are `−∞`).
#[derive(Debug, Clone)]
pub struct Graph {
    /// Nodes in execution order.
    pub nodes: Vec<Node>,
    /// The weights the nodes refer to.
    pub weights: Vec<Weight>,
    /// KV caches (one per attention node).
    pub caches: usize,
    /// Rotary frequency tables (`f64`, as the CPU computes the angles), one per RoPE base.
    pub rope_tables: Vec<Vec<f64>>,
    /// Vocabulary size.
    pub vocab: usize,
    /// The token ids of the output rows, if the output vocabulary is limited.
    pub output_ids: Option<Vec<u32>>,
    /// The longest context the model supports.
    pub max_positions: usize,
    /// Sizes of the recurrent state slots (DeltaNet), in slot order.
    pub states: Vec<usize>,
}

/// Builds graphs node by node.
#[derive(Debug, Default)]
struct Builder {
    nodes: Vec<Node>,
    weights: Vec<Weight>,
    caches: usize,
    states: Vec<usize>,
}

impl Builder {
    fn node(&mut self, op: Op, width: usize) -> ValueId {
        self.nodes.push(Node { op, width });
        self.nodes.len() - 1
    }

    fn weight(&mut self, w: Weight) -> WeightId {
        self.weights.push(w);
        self.weights.len() - 1
    }

    fn matmul(&mut self, x: ValueId, m: Matrix) -> ValueId {
        let rows = m.rows();
        let w = self.weight(Weight::Matrix(m));
        self.node(Op::MatMul { x, w }, rows)
    }

    fn rms(&mut self, x: ValueId, weight: Vec<f32>, eps: f32, group: usize) -> ValueId {
        let width = self.nodes[x].width;
        let w = self.weight(Weight::Vector(weight));
        self.node(Op::RmsNorm { x, weight: w, eps, group }, width)
    }
}

impl Graph {
    /// Builds the graph of an `.rglm` model, with the output vocabulary limited to `vocab` if
    /// given (as `Qwen3::set_output_vocab`). Supported: Qwen3 and Llama (stage E1), Qwen3.5 (E3),
    /// Mistral and Gemma 3 (E4).
    ///
    /// # Errors
    /// [`Error::Config`] for another architecture, a missing tensor, or an empty or
    /// out-of-range `vocab`; [`Error::Format`]/[`Error::Io`] for a bad file.
    pub fn load(file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        let config = Qwen3Config::from_rglm(file)?;
        match config.architecture {
            Architecture::Qwen3 | Architecture::Llama | Architecture::Qwen35 | Architecture::Mistral | Architecture::Phi3 | Architecture::Qwen3Moe | Architecture::Mixtral => decoder(file, &config, vocab),
            Architecture::Gemma3 => gemma3(file, &config, vocab),
        }
    }

    /// A fresh state (KV caches) for the CPU executor.
    pub fn new_state(&self) -> CpuState {
        CpuState {
            keys: vec![Vec::new(); self.caches],
            values: vec![Vec::new(); self.caches],
            len: 0,
            work: Vec::new(),
            states: self.states.iter().map(|&n| vec![0.0; n]).collect(),
            saved: Vec::new(),
        }
    }

    fn vector(&self, w: WeightId) -> &[f32] {
        match &self.weights[w] {
            Weight::Vector(v) => v,
            Weight::Matrix(_) => unreachable!("built with a vector"),
        }
    }

    fn matrix(&self, w: WeightId) -> &Matrix {
        match &self.weights[w] {
            Weight::Matrix(m) => m,
            Weight::Vector(_) => unreachable!("built with a matrix"),
        }
    }

    /// [`Op::Moe`] on `rows` rows of `input` into `out` (zeroed, `rows × width`).
    #[allow(clippy::too_many_arguments)]
    fn moe_cpu(&self, input: &[f32], rows: usize, router: WeightId, experts: &[[WeightId; 3]], top_k: usize, normalize: bool, out: &mut [f32]) {
        let (n, d) = (experts.len(), input.len() / rows.max(1));
        let mut logits = vec![0.0f32; rows * n];
        self.matrix(router).matmul(input, &mut logits);
        // per row: the chosen experts (ascending) and their weights
        let mut chosen: Vec<Vec<(usize, f32)>> = Vec::with_capacity(rows);
        for l in logits.chunks_exact(n) {
            let (picked, weights) = route(l, top_k, normalize);
            chosen.push(picked.into_iter().zip(weights).collect());
        }
        for (e, [gate, up, down]) in experts.iter().enumerate() {
            let members: Vec<(usize, f32)> = chosen.iter().enumerate().filter_map(|(r, c)| c.iter().find(|(x, _)| *x == e).map(|&(_, w)| (r, w))).collect();
            if members.is_empty() {
                continue;
            }
            let x: Vec<f32> = members.iter().flat_map(|&(r, _)| input[r * d..(r + 1) * d].iter().copied()).collect();
            let (gm, um, dm) = (self.matrix(*gate), self.matrix(*up), self.matrix(*down));
            let ff = gm.rows();
            let (mut g, mut u) = (vec![0.0f32; members.len() * ff], vec![0.0f32; members.len() * ff]);
            gm.matmul(&x, &mut g);
            um.matmul(&x, &mut u);
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
            let mut y = vec![0.0f32; members.len() * d];
            dm.matmul(&act, &mut y);
            for (&(r, wgt), yr) in members.iter().zip(y.chunks_exact(d)) {
                for (o, &v) in out[r * d..(r + 1) * d].iter_mut().zip(yr) {
                    *o += wgt * v;
                }
            }
        }
    }

    /// Runs `tokens` (positions `state.len()..`) on the CPU and returns the logits of the last
    /// token (`vocab` values).
    ///
    /// # Errors
    /// [`Error::Config`] for no tokens, a token outside the vocabulary or a context beyond
    /// [`Graph::max_positions`]. The state is unchanged on error.
    pub fn run_cpu(&self, tokens: &[u32], state: &mut CpuState) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::Config("no tokens to process".into()));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(Error::Config(format!("token id {bad} is outside the embedding table ({})", self.vocab)));
        }
        if state.len + tokens.len() > self.max_positions {
            return Err(Error::Config(format!("the context would exceed {} positions", self.max_positions)));
        }
        if state.keys.len() != self.caches {
            return Err(Error::Config("the state belongs to another graph".into()));
        }
        let (t, start) = (tokens.len(), state.len);
        // recurrent states change only if the whole call succeeds: work on copies
        let mut state_slots = state.states.clone();
        // (rows, values) per node
        let mut values: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let w = node.width;
            let out = match &node.op {
                Op::Embed { table } => {
                    let m = self.matrix(*table);
                    let mut x = vec![0.0f32; t * w];
                    for (row, &tok) in x.chunks_exact_mut(w).zip(tokens) {
                        m.row_into(tok as usize, row);
                    }
                    (t, x)
                }
                Op::RmsNorm { x, weight, eps, group } => {
                    let (rows, mut h) = values[*x].clone();
                    let wv = self.vector(*weight);
                    h.chunks_exact_mut(*group).for_each(|g| rms_norm(g, wv, *eps));
                    (rows, h)
                }
                Op::MatMul { x, w: m } => {
                    let (rows, input) = &values[*x];
                    let mut out = vec![0.0f32; rows * w];
                    self.matrix(*m).matmul(input, &mut out);
                    (*rows, out)
                }
                Op::Rope { x, head_dim, rotary, table } => {
                    let (rows, mut h) = values[*x].clone();
                    let heads = w / head_dim;
                    for (j, head) in h.chunks_exact_mut(*head_dim).enumerate() {
                        rope(&mut head[..*rotary], start + j / heads, &self.rope_tables[*table]);
                    }
                    (rows, h)
                }
                Op::Scale { x, factor } => {
                    let (rows, v) = &values[*x];
                    (*rows, v.iter().map(|&v| v * factor).collect())
                }
                Op::GeluMul { gate, up } => {
                    let (rows, g) = &values[*gate];
                    (*rows, g.iter().zip(&values[*up].1).map(|(&g, &u)| gelu_tanh(g) * u).collect())
                }
                Op::Attention { q, k, v, heads, kv_heads, head_dim, cache, scale, window } => {
                    state.keys[*cache].extend_from_slice(&values[*k].1);
                    state.values[*cache].extend_from_slice(&values[*v].1);
                    let mut attn = vec![0.0f32; t * w];
                    attend_f32(&values[*q].1, &state.keys[*cache], &state.values[*cache], &mut state.work, t, start, *heads, *kv_heads, *head_dim, *scale, *window, &mut attn);
                    (t, attn)
                }
                Op::Moe { x, router, experts, top_k, normalize } => {
                    let (rows, input) = &values[*x];
                    let mut out = vec![0.0f32; rows * w];
                    self.moe_cpu(input, *rows, *router, experts, *top_k, *normalize, &mut out);
                    (*rows, out)
                }
                Op::SiluMul { gate, up } => {
                    let (rows, g) = &values[*gate];
                    let u = &values[*up].1;
                    (*rows, g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect())
                }
                Op::Add { a, b } => {
                    let (rows, x) = &values[*a];
                    (*rows, x.iter().zip(&values[*b].1).map(|(a, b)| a + b).collect())
                }
                Op::LastRow { x } => {
                    let (rows, v) = &values[*x];
                    (1, v[(rows - 1) * w..].to_vec())
                }
                Op::Deinterleave { x, chunk, part } => {
                    let (rows, v) = &values[*x];
                    (*rows, v.chunks_exact(2 * chunk).flat_map(|pair| &pair[part * chunk..][..*chunk]).copied().collect())
                }
                Op::SigmoidMul { x, gate } => {
                    let (rows, v) = &values[*x];
                    (*rows, v.iter().zip(&values[*gate].1).map(|(&o, &g)| o * sigmoid(g)).collect())
                }
                Op::GatedRmsNorm { x, gate, weight, eps, group } => {
                    let (rows, mut o) = values[*x].clone();
                    let wv = self.vector(*weight);
                    for (oh, zh) in o.chunks_exact_mut(*group).zip(values[*gate].1.chunks_exact(*group)) {
                        rms_norm(oh, wv, *eps);
                        oh.iter_mut().zip(zh).for_each(|(v, &g)| *v *= silu(g));
                    }
                    (rows, o)
                }
                Op::CausalConvSilu { x, taps, kernel, state } => {
                    let (rows, v) = &values[*x];
                    (*rows, causal_conv_silu(v, self.vector(*taps), &mut state_slots[*state], w, *kernel))
                }
                Op::DeltaRule { qkv, b, a, a_log, dt_bias, sizes, state } => {
                    let (rows, mut q) = values[*qkv].clone();
                    let neg_a: Vec<f64> = self.vector(*a_log).iter().map(|&v| -f64::from(v).exp()).collect();
                    (rows, delta_rule(&mut q, &values[*b].1, &values[*a].1, &neg_a, self.vector(*dt_bias), &mut state_slots[*state], sizes.config(0)))
                }
            };
            values.push(out);
        }
        state.len += t;
        state.states = state_slots;
        // as `KvCache`: after a call with several tokens the recurrent states are kept, so that
        // a later truncation can return to this length
        if t > 1 && !state.states.is_empty() {
            if state.saved.len() == SAVED_STATES {
                state.saved.remove(0);
            }
            state.saved.push((state.len, state.states.clone()));
        }
        let (rows, last) = values.pop().expect("a graph has nodes");
        debug_assert_eq!(rows, 1);
        Ok(match &self.output_ids {
            None => last,
            Some(ids) => {
                let mut logits = vec![f32::NEG_INFINITY; self.vocab];
                for (&id, &v) in ids.iter().zip(&last) {
                    logits[id as usize] = v;
                }
                logits
            }
        })
    }
}

/// The KV caches of a graph on the CPU.
#[derive(Debug, Clone, Default)]
pub struct CpuState {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
    work: Vec<f32>,
    /// Recurrent state slots.
    states: Vec<Vec<f32>>,
    /// States saved after calls with several tokens: (length, states).
    saved: Vec<(usize, Vec<Vec<f32>>)>,
}

/// A router's choice for one row of `logits` (one per expert): the `top_k` largest softmax
/// probabilities (computed in `f64`; ties go to the lower index), in ascending expert order, with
/// their weights (`p`, or `p / Σ p` over the chosen when `normalize`) rounded to `f32`.
pub fn route(logits: &[f32], top_k: usize, normalize: bool) -> (Vec<usize>, Vec<f32>) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&l| (l as f64 - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // stable: equal probabilities keep the lower index first
    order.sort_by(|&a, &b| exps[b].total_cmp(&exps[a]));
    let mut picked: Vec<usize> = order[..top_k.min(order.len())].to_vec();
    picked.sort_unstable();
    let chosen: f64 = picked.iter().map(|&e| exps[e]).sum();
    let weights = picked.iter().map(|&e| (if normalize { exps[e] / chosen } else { exps[e] / total }) as f32).collect();
    (picked, weights)
}

/// Recurrent states kept for truncation, as `KvCache` keeps them.
const SAVED_STATES: usize = 2;

impl CpuState {
    /// Tokens processed.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps the first `len` positions (at most the current length) and returns the length
    /// kept. A graph with recurrent states (DeltaNet) cannot go back token by token: it returns
    /// to the latest state saved at or before `len`, else to 0, as `KvCache::truncate`.
    pub fn truncate(&mut self, len: usize, widths: &[usize]) -> usize {
        if len >= self.len {
            return self.len;
        }
        let keep = if self.states.is_empty() {
            len
        } else {
            self.saved.retain(|(at, _)| *at <= len);
            match self.saved.last() {
                Some((at, states)) => {
                    self.states.clone_from(states);
                    *at
                }
                None => {
                    self.states.iter_mut().for_each(|s| s.fill(0.0));
                    0
                }
            }
        };
        self.len = keep;
        for ((k, v), &w) in self.keys.iter_mut().zip(&mut self.values).zip(widths) {
            k.truncate(keep * w);
            v.truncate(keep * w);
        }
        keep
    }
}

/// Qwen3, Llama, Mistral, Phi-3 and Qwen3.5: pre-norm blocks of a mixer (attention, with per-head
/// q/k RMSNorm for Qwen3/Qwen3.5, an output gate for Qwen3.5 and a sliding window for Mistral and
/// Phi-3; or Qwen3.5's Gated DeltaNet) and SwiGLU. Phi-3's fused `qkv_proj` and `gate_up_proj`
/// are split by rows into the same matrices (q, k, v; gate, up) when loaded.
fn decoder(file: &Rglm, c: &Qwen3Config, vocab: Option<&[u32]>) -> Result<Graph> {
    let (d, hd, nh, nkv, ff, eps) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size, c.rms_norm_eps);
    let prefix = c.tensor_prefix();
    let qwen35 = c.architecture == Architecture::Qwen35;
    let phi3 = c.architecture == Architecture::Phi3;
    let matrix = |name: &str, rows: usize, cols: usize| read_matrix(file, name, rows, cols);
    // rows `first .. first + n` of a fused matrix as a matrix of its own
    let rows_of = |m: &Matrix, first: usize, n: usize| m.select_rows(&(first..first + n).collect::<Vec<_>>());
    let plain = |name: &str, len: usize| read_vector(file, name, len);
    // Qwen3.5 stores RMSNorm weights as offsets from 1 (not DeltaNet's gated norm).
    let vector = |name: &str, len: usize| -> Result<Vec<f32>> {
        let mut w = read_vector(file, name, len)?;
        if qwen35 {
            w.iter_mut().for_each(|v| *v += 1.0);
        }
        Ok(w)
    };
    let mut b = Builder::default();
    let table = b.weight(Weight::Matrix(matrix(&format!("{prefix}embed_tokens.weight"), c.vocab_size, d)?));
    let mut x = b.node(Op::Embed { table }, d);
    for i in 0..c.num_layers {
        let p = |s: &str| format!("{prefix}layers.{i}.{s}");
        let h = b.rms(x, vector(&p("input_layernorm.weight"), d)?, eps, d);
        let o = match (c.layer_kinds[i], c.delta_net) {
            (LayerKind::DeltaNet, Some(dn)) => {
                let (ch, vd, kern) = (dn.conv_channels(), dn.value_heads * dn.value_dim, dn.conv_kernel);
                let conv = file.get(&p("linear_attn.conv1d.weight")).ok_or_else(|| Error::Config(format!("missing tensor {}", p("linear_attn.conv1d.weight"))))?;
                if conv.shape != [ch, 1, kern] {
                    return Err(Error::Format(format!("tensor {} has shape {:?}, expected [{ch}, 1, {kern}]", p("linear_attn.conv1d.weight"), conv.shape)));
                }
                let qkv = b.matmul(h, matrix(&p("linear_attn.in_proj_qkv.weight"), ch, d)?);
                let taps = b.weight(Weight::Vector(file.read_f32(&p("linear_attn.conv1d.weight"))?));
                let conv_state = b.states.len();
                b.states.push((kern - 1) * ch);
                let conv = b.node(Op::CausalConvSilu { x: qkv, taps, kernel: kern, state: conv_state }, ch);
                let z = b.matmul(h, matrix(&p("linear_attn.in_proj_z.weight"), vd, d)?);
                let bb = b.matmul(h, matrix(&p("linear_attn.in_proj_b.weight"), dn.value_heads, d)?);
                let aa = b.matmul(h, matrix(&p("linear_attn.in_proj_a.weight"), dn.value_heads, d)?);
                let a_log = b.weight(Weight::Vector(plain(&p("linear_attn.A_log"), dn.value_heads)?));
                let dt_bias = b.weight(Weight::Vector(plain(&p("linear_attn.dt_bias"), dn.value_heads)?));
                let sizes = DeltaSizes { key_heads: dn.key_heads, value_heads: dn.value_heads, key_dim: dn.key_dim, value_dim: dn.value_dim };
                let state = b.states.len();
                b.states.push(dn.value_heads * dn.key_dim * dn.value_dim);
                let rule = b.node(Op::DeltaRule { qkv: conv, b: bb, a: aa, a_log, dt_bias, sizes, state }, vd);
                let norm = b.weight(Weight::Vector(plain(&p("linear_attn.norm.weight"), dn.value_dim)?));
                let gated = b.node(Op::GatedRmsNorm { x: rule, gate: z, weight: norm, eps, group: dn.value_dim }, vd);
                b.matmul(gated, matrix(&p("linear_attn.out_proj.weight"), d, vd)?)
            }
            _ => {
                // Phi-3: one qkv_proj holding the rows of q, then k, then v
                let (wq, wk, wv) = if phi3 {
                    let qkv = matrix(&p("self_attn.qkv_proj.weight"), (nh + 2 * nkv) * hd, d)?;
                    (rows_of(&qkv, 0, nh * hd)?, rows_of(&qkv, nh * hd, nkv * hd)?, rows_of(&qkv, (nh + nkv) * hd, nkv * hd)?)
                } else {
                    (matrix(&p("self_attn.q_proj.weight"), nh * hd * if qwen35 { 2 } else { 1 }, d)?, matrix(&p("self_attn.k_proj.weight"), nkv * hd, d)?, matrix(&p("self_attn.v_proj.weight"), nkv * hd, d)?)
                };
                let (mut q, mut gates) = (b.matmul(h, wq), None);
                if qwen35 {
                    // each head's query is followed by its output gate
                    gates = Some(b.node(Op::Deinterleave { x: q, chunk: hd, part: 1 }, nh * hd));
                    q = b.node(Op::Deinterleave { x: q, chunk: hd, part: 0 }, nh * hd);
                }
                let mut k = b.matmul(h, wk);
                let v = b.matmul(h, wv);
                if matches!(c.architecture, Architecture::Qwen3 | Architecture::Qwen35 | Architecture::Qwen3Moe) {
                    q = b.rms(q, vector(&p("self_attn.q_norm.weight"), hd)?, eps, hd);
                    k = b.rms(k, vector(&p("self_attn.k_norm.weight"), hd)?, eps, hd);
                }
                q = b.node(Op::Rope { x: q, head_dim: hd, rotary: c.rotary_dim, table: 0 }, nh * hd);
                k = b.node(Op::Rope { x: k, head_dim: hd, rotary: c.rotary_dim, table: 0 }, nkv * hd);
                let cache = b.caches;
                b.caches += 1;
                let scale = 1.0 / (hd as f32).sqrt();
                let mut attn = b.node(Op::Attention { q, k, v, heads: nh, kv_heads: nkv, head_dim: hd, cache, scale, window: c.windows[i] }, nh * hd);
                if let Some(g) = gates {
                    attn = b.node(Op::SigmoidMul { x: attn, gate: g }, nh * hd);
                }
                b.matmul(attn, matrix(&p("self_attn.o_proj.weight"), d, nh * hd)?)
            }
        };
        x = b.node(Op::Add { a: x, b: o }, d);
        let h = b.rms(x, vector(&p("post_attention_layernorm.weight"), d)?, eps, d);
        if let Some(moe) = c.moe.as_ref().filter(|m| m.sparse[i]) {
            // Qwen3-MoE: mlp.gate (router), mlp.experts.N.{gate,up,down}_proj; Mixtral:
            // block_sparse_moe.gate, block_sparse_moe.experts.N.{w1,w3,w2}
            let mixtral = c.architecture == Architecture::Mixtral;
            let (block, names) = if mixtral { ("block_sparse_moe", ["w1", "w3", "w2"]) } else { ("mlp", ["gate_proj", "up_proj", "down_proj"]) };
            let router = b.weight(Weight::Matrix(matrix(&p(&format!("{block}.gate.weight")), moe.experts, d)?));
            let mut experts = Vec::with_capacity(moe.experts);
            for e in 0..moe.experts {
                let name = |k: usize| p(&format!("{block}.experts.{e}.{}.weight", names[k]));
                let es = moe.expert_size;
                experts.push([
                    b.weight(Weight::Matrix(matrix(&name(0), es, d)?)),
                    b.weight(Weight::Matrix(matrix(&name(1), es, d)?)),
                    b.weight(Weight::Matrix(matrix(&name(2), d, es)?)),
                ]);
            }
            let mixed = b.node(Op::Moe { x: h, router, experts, top_k: moe.top_k, normalize: moe.normalize }, d);
            x = b.node(Op::Add { a: x, b: mixed }, d);
            continue;
        }
        // Phi-3: one gate_up_proj, gate rows first (transformers' chunk(2))
        let (wg, wu) = if phi3 {
            let gu = matrix(&p("mlp.gate_up_proj.weight"), 2 * ff, d)?;
            (rows_of(&gu, 0, ff)?, rows_of(&gu, ff, ff)?)
        } else {
            (matrix(&p("mlp.gate_proj.weight"), ff, d)?, matrix(&p("mlp.up_proj.weight"), ff, d)?)
        };
        let gate = b.matmul(h, wg);
        let up = b.matmul(h, wu);
        let act = b.node(Op::SiluMul { gate, up }, ff);
        let down = b.matmul(act, matrix(&p("mlp.down_proj.weight"), d, ff)?);
        x = b.node(Op::Add { a: x, b: down }, d);
    }
    let last = b.node(Op::LastRow { x }, d);
    let normed = b.rms(last, vector(&format!("{prefix}norm.weight"), d)?, eps, d);
    let output_ids = output_head(&mut b, file, c, normed, table, vocab)?;
    Ok(Graph { nodes: b.nodes, weights: b.weights, caches: b.caches, rope_tables: vec![c.inv_freq()], vocab: c.vocab_size, output_ids, max_positions: c.max_position_embeddings, states: b.states })
}

/// The output layer after the final norm `normed`: the embedding table itself when tied (no copy),
/// or `lm_head`; only the rows of a limited vocabulary, whose sorted ids it returns.
fn output_head(b: &mut Builder, file: &Rglm, c: &Qwen3Config, normed: ValueId, table: WeightId, vocab: Option<&[u32]>) -> Result<Option<Vec<u32>>> {
    let d = c.hidden_size;
    let output_ids = vocab.map(|ids| sorted_ids(ids, c.vocab_size)).transpose()?;
    let full = if c.tie_word_embeddings { None } else { Some(read_matrix(file, "lm_head.weight", c.vocab_size, d)?) };
    match (&output_ids, full) {
        (None, None) => {
            b.node(Op::MatMul { x: normed, w: table }, c.vocab_size);
        }
        (None, Some(m)) => {
            b.matmul(normed, m);
        }
        (Some(ids), full) => {
            let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
            let m = match &full {
                Some(m) => m.select_rows(&rows)?,
                None => match &b.weights[table] {
                    Weight::Matrix(e) => e.select_rows(&rows)?,
                    Weight::Vector(_) => unreachable!("the table is a matrix"),
                },
            };
            b.matmul(normed, m);
        }
    }
    Ok(output_ids)
}

/// Gemma 3: the embedding times √hidden_size; per layer
///
/// ```text
/// h = RMSNorm(x);  q, k, v = Wq·h, Wk·h, Wv·h;  q, k = RMSNorm per head, then RoPE
/// x += RMSNorm(Wo · attention(q, k, v))        (scores · query_pre_attn_scalar^(−1/2))
/// x += RMSNorm(W_down · (gelu_tanh(W_gate·h') ⊙ W_up·h')),  h' = RMSNorm(x)
/// ```
///
/// every RMSNorm weight stored as an offset from 1. Sliding layers see a window and use the local
/// RoPE base (frequency table 1), global ones the global base (table 0).
fn gemma3(file: &Rglm, c: &Qwen3Config, vocab: Option<&[u32]>) -> Result<Graph> {
    let g = c.gemma.as_ref().ok_or_else(|| Error::Config("a Gemma 3 configuration without its settings".into()))?;
    let (d, hd, nh, nkv, ff, eps) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size, c.rms_norm_eps);
    let prefix = c.tensor_prefix();
    let matrix = |name: &str, rows: usize, cols: usize| read_matrix(file, name, rows, cols);
    let vector = |name: &str, len: usize| -> Result<Vec<f32>> {
        let mut w = read_vector(file, name, len)?;
        w.iter_mut().for_each(|v| *v += 1.0);
        Ok(w)
    };
    let mut b = Builder::default();
    let table = b.weight(Weight::Matrix(matrix(&format!("{prefix}embed_tokens.weight"), c.vocab_size, d)?));
    let embedded = b.node(Op::Embed { table }, d);
    // transformers: torch.tensor(hidden_size ** 0.5), an f32
    let mut x = b.node(Op::Scale { x: embedded, factor: (d as f64).sqrt() as f32 }, d);
    let scale = g.query_pre_attn_scalar.powf(-0.5) as f32;
    for i in 0..c.num_layers {
        let p = |s: &str| format!("{prefix}layers.{i}.{s}");
        let h = b.rms(x, vector(&p("input_layernorm.weight"), d)?, eps, d);
        let q = b.matmul(h, matrix(&p("self_attn.q_proj.weight"), nh * hd, d)?);
        let k = b.matmul(h, matrix(&p("self_attn.k_proj.weight"), nkv * hd, d)?);
        let v = b.matmul(h, matrix(&p("self_attn.v_proj.weight"), nkv * hd, d)?);
        let q = b.rms(q, vector(&p("self_attn.q_norm.weight"), hd)?, eps, hd);
        let k = b.rms(k, vector(&p("self_attn.k_norm.weight"), hd)?, eps, hd);
        let rope_table = usize::from(g.sliding[i]);
        let q = b.node(Op::Rope { x: q, head_dim: hd, rotary: hd, table: rope_table }, nh * hd);
        let k = b.node(Op::Rope { x: k, head_dim: hd, rotary: hd, table: rope_table }, nkv * hd);
        let cache = b.caches;
        b.caches += 1;
        let attn = b.node(Op::Attention { q, k, v, heads: nh, kv_heads: nkv, head_dim: hd, cache, scale, window: c.windows[i] }, nh * hd);
        let o = b.matmul(attn, matrix(&p("self_attn.o_proj.weight"), d, nh * hd)?);
        let o = b.rms(o, vector(&p("post_attention_layernorm.weight"), d)?, eps, d);
        x = b.node(Op::Add { a: x, b: o }, d);
        let h = b.rms(x, vector(&p("pre_feedforward_layernorm.weight"), d)?, eps, d);
        let gate = b.matmul(h, matrix(&p("mlp.gate_proj.weight"), ff, d)?);
        let up = b.matmul(h, matrix(&p("mlp.up_proj.weight"), ff, d)?);
        let act = b.node(Op::GeluMul { gate, up }, ff);
        let down = b.matmul(act, matrix(&p("mlp.down_proj.weight"), d, ff)?);
        let down = b.rms(down, vector(&p("post_feedforward_layernorm.weight"), d)?, eps, d);
        x = b.node(Op::Add { a: x, b: down }, d);
    }
    let last = b.node(Op::LastRow { x }, d);
    let normed = b.rms(last, vector(&format!("{prefix}norm.weight"), d)?, eps, d);
    let output_ids = output_head(&mut b, file, c, normed, table, vocab)?;
    let rope_tables = vec![rope_frequencies(g.global_theta, hd, g.global_factor), rope_frequencies(g.local_theta, hd, g.local_factor)];
    Ok(Graph { nodes: b.nodes, weights: b.weights, caches: b.caches, rope_tables, vocab: c.vocab_size, output_ids, max_positions: c.max_position_embeddings, states: b.states })
}

/// PyTorch's `gelu(x, approximate="tanh")`: `x/2 · (1 + tanh(√(2/π) · (x + 0.044715 x³)))`.
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Sorted, deduplicated output ids, checked as `Qwen3::set_output_vocab` does.
fn sorted_ids(ids: &[u32], vocab: usize) -> Result<Vec<u32>> {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.is_empty() {
        return Err(Error::Config("the output vocabulary is empty".into()));
    }
    if let Some(&bad) = sorted.last().filter(|&&id| id as usize >= vocab) {
        return Err(Error::Config(format!("token id {bad} is outside the vocabulary ({vocab})")));
    }
    Ok(sorted)
}

/// A graph with its configuration: a [`Model`] whose engines run the graph on the CPU.
#[derive(Debug, Clone)]
pub struct GraphModel {
    /// The graph.
    pub graph: Graph,
    config: Qwen3Config,
    /// Key/value widths of the caches, in cache order.
    widths: Vec<usize>,
}

impl GraphModel {
    /// Loads a model's graph (see [`Graph::load`]).
    ///
    /// # Errors
    /// As [`Graph::load`].
    pub fn load(file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        let graph = Graph::load(file, vocab)?;
        let mut widths = vec![0; graph.caches];
        for n in &graph.nodes {
            if let Op::Attention { kv_heads, head_dim, cache, .. } = n.op {
                widths[cache] = kv_heads * head_dim;
            }
        }
        Ok(Self { graph, config: Qwen3Config::from_rglm(file)?, widths })
    }
}

/// One conversation's state on a [`GraphModel`].
#[derive(Debug)]
pub struct GraphEngine<'m> {
    model: &'m GraphModel,
    state: CpuState,
}

impl Engine for GraphEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.model.graph.run_cpu(tokens, &mut self.state)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.state.truncate(len, &self.model.widths)
    }
}

impl Model for GraphModel {
    fn config(&self) -> &Qwen3Config {
        &self.config
    }

    fn engine(&self, _context: usize) -> Result<Box<dyn Engine + '_>> {
        Ok(Box::new(GraphEngine { model: self, state: self.graph.new_state() }))
    }
}

/// The graph engine on the CPU as a backend (`rustllm --engine graph`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GraphCpu;

impl Backend for GraphCpu {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&std::path::Path>, vocab: Option<&std::path::Path>) -> Result<Box<dyn Model + 'a>> {
        if adapter.is_some() {
            return Err(Error::Config("the graph engine does not take LoRA adapters yet: use the default engine for --adapter".into()));
        }
        let ids = vocab.map(crate::vocab::OutputVocab::load_ids).transpose()?;
        Ok(Box::new(GraphModel::load(file, ids.as_deref())?))
    }

    fn describe(&self) -> String {
        format!("{} threads, graph engine", rust_math::parallel::effective_threads())
    }
}
