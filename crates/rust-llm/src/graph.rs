//! A model as a graph of operations (SPEC §5i, stage E1): built once from an `.rglm` file by an
//! architecture builder, then run by an executor. The CPU executor is here; the CUDA and Vulkan
//! executors (stages E2, E6) run the same graph with their own kernels, so a new architecture is
//! a new builder and a new operation is one kernel per backend, instead of a new model per backend.
//!
//! Every value is a `t × width` matrix of `f32` (`t` = tokens in the call, row-major). Nodes are
//! in execution order and read only earlier nodes. The CPU executor calls the very functions
//! [`Qwen3`](crate::qwen3::Qwen3) uses, in the same order, so a graph built from a Qwen3 or Llama
//! file gives `Qwen3::forward`'s logits bit for bit (`tests/graph_test.rs`).

use crate::qwen3::{attend_f32, rms_norm, rope, silu, Architecture, Matrix, Qwen3Config, read_matrix, read_vector};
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
    /// Rotate-half RoPE on the first `rotary` values of every head of `head_dim` values; row `i`
    /// is at position `start + i`.
    Rope {
        /// Input.
        x: ValueId,
        /// Values per head.
        head_dim: usize,
        /// Rotated values per head.
        rotary: usize,
    },
    /// Causal softmax attention with grouped key/value heads; appends `k` and `v` to KV cache
    /// `cache` and attends over every cached position.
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
    /// Rotary frequencies (`f64`, as the CPU computes the angles).
    pub inv_freq: Vec<f64>,
    /// Vocabulary size.
    pub vocab: usize,
    /// The token ids of the output rows, if the output vocabulary is limited.
    pub output_ids: Option<Vec<u32>>,
    /// The longest context the model supports.
    pub max_positions: usize,
}

/// Builds graphs node by node.
#[derive(Debug, Default)]
struct Builder {
    nodes: Vec<Node>,
    weights: Vec<Weight>,
    caches: usize,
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
    /// given (as `Qwen3::set_output_vocab`). Supported: Qwen3 and Llama (stage E1).
    ///
    /// # Errors
    /// [`Error::Config`] for another architecture, a missing tensor, or an empty or
    /// out-of-range `vocab`; [`Error::Format`]/[`Error::Io`] for a bad file.
    pub fn load(file: &Rglm, vocab: Option<&[u32]>) -> Result<Self> {
        let config = Qwen3Config::from_rglm(file)?;
        match config.architecture {
            Architecture::Qwen3 | Architecture::Llama => decoder(file, &config, vocab),
            Architecture::Qwen35 => Err(Error::Config("the graph engine does not run Qwen3.5 yet (SPEC §5i E3)".into())),
        }
    }

    /// A fresh state (KV caches) for the CPU executor.
    pub fn new_state(&self) -> CpuState {
        CpuState { keys: vec![Vec::new(); self.caches], values: vec![Vec::new(); self.caches], len: 0, work: Vec::new() }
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
                Op::Rope { x, head_dim, rotary } => {
                    let (rows, mut h) = values[*x].clone();
                    let heads = w / head_dim;
                    for (j, head) in h.chunks_exact_mut(*head_dim).enumerate() {
                        rope(&mut head[..*rotary], start + j / heads, &self.inv_freq);
                    }
                    (rows, h)
                }
                Op::Attention { q, k, v, heads, kv_heads, head_dim, cache } => {
                    state.keys[*cache].extend_from_slice(&values[*k].1);
                    state.values[*cache].extend_from_slice(&values[*v].1);
                    let mut attn = vec![0.0f32; t * w];
                    attend_f32(&values[*q].1, &state.keys[*cache], &state.values[*cache], &mut state.work, t, start, *heads, *kv_heads, *head_dim, &mut attn);
                    (t, attn)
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
            };
            values.push(out);
        }
        state.len += t;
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
}

impl CpuState {
    /// Tokens processed.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no token has been processed.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps the first `len` positions (at most the current length); returns the new length.
    pub fn truncate(&mut self, len: usize, widths: &[usize]) -> usize {
        self.len = self.len.min(len);
        for ((k, v), &w) in self.keys.iter_mut().zip(&mut self.values).zip(widths) {
            k.truncate(self.len * w);
            v.truncate(self.len * w);
        }
        self.len
    }
}

/// Qwen3 and Llama: pre-norm blocks of attention (Qwen3: per-head q/k RMSNorm) and SwiGLU.
fn decoder(file: &Rglm, c: &Qwen3Config, vocab: Option<&[u32]>) -> Result<Graph> {
    let (d, hd, nh, nkv, ff, eps) = (c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads, c.intermediate_size, c.rms_norm_eps);
    let prefix = c.tensor_prefix();
    let matrix = |name: &str, rows: usize, cols: usize| read_matrix(file, name, rows, cols);
    let vector = |name: &str, len: usize| read_vector(file, name, len);
    let mut b = Builder::default();
    let table = b.weight(Weight::Matrix(matrix(&format!("{prefix}embed_tokens.weight"), c.vocab_size, d)?));
    let mut x = b.node(Op::Embed { table }, d);
    for i in 0..c.num_layers {
        let p = |s: &str| format!("{prefix}layers.{i}.{s}");
        let h = b.rms(x, vector(&p("input_layernorm.weight"), d)?, eps, d);
        let mut q = b.matmul(h, matrix(&p("self_attn.q_proj.weight"), nh * hd, d)?);
        let mut k = b.matmul(h, matrix(&p("self_attn.k_proj.weight"), nkv * hd, d)?);
        let v = b.matmul(h, matrix(&p("self_attn.v_proj.weight"), nkv * hd, d)?);
        if c.architecture == Architecture::Qwen3 {
            q = b.rms(q, vector(&p("self_attn.q_norm.weight"), hd)?, eps, hd);
            k = b.rms(k, vector(&p("self_attn.k_norm.weight"), hd)?, eps, hd);
        }
        q = b.node(Op::Rope { x: q, head_dim: hd, rotary: c.rotary_dim }, nh * hd);
        k = b.node(Op::Rope { x: k, head_dim: hd, rotary: c.rotary_dim }, nkv * hd);
        let cache = b.caches;
        b.caches += 1;
        let attn = b.node(Op::Attention { q, k, v, heads: nh, kv_heads: nkv, head_dim: hd, cache }, nh * hd);
        let o = b.matmul(attn, matrix(&p("self_attn.o_proj.weight"), d, nh * hd)?);
        x = b.node(Op::Add { a: x, b: o }, d);
        let h = b.rms(x, vector(&p("post_attention_layernorm.weight"), d)?, eps, d);
        let gate = b.matmul(h, matrix(&p("mlp.gate_proj.weight"), ff, d)?);
        let up = b.matmul(h, matrix(&p("mlp.up_proj.weight"), ff, d)?);
        let act = b.node(Op::SiluMul { gate, up }, ff);
        let down = b.matmul(act, matrix(&p("mlp.down_proj.weight"), d, ff)?);
        x = b.node(Op::Add { a: x, b: down }, d);
    }
    let last = b.node(Op::LastRow { x }, d);
    let normed = b.rms(last, vector(&format!("{prefix}norm.weight"), d)?, eps, d);
    let output_ids = vocab.map(|ids| sorted_ids(ids, c.vocab_size)).transpose()?;
    // the output table: the embedding table itself when tied (no copy), or lm_head; only the
    // rows of a limited vocabulary
    let full = if c.tie_word_embeddings { None } else { Some(matrix("lm_head.weight", c.vocab_size, d)?) };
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
    Ok(Graph { nodes: b.nodes, weights: b.weights, caches: b.caches, inv_freq: c.inv_freq(), vocab: c.vocab_size, output_ids, max_positions: c.max_position_embeddings })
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
