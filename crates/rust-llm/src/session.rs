//! A conversation with a model: the message history, the KV cache that is reused between
//! turns, and the generation loop. [`Backend`], [`Model`] and [`Engine`] let another crate
//! (rust-vulkan's GPU decoder) load and run the model for `generate` and `chat`; [`Cpu`] is
//! this crate's own.

use std::path::Path;
use std::time::{Duration, Instant};

use rust_gpt::sampling::Sampler;
use rust_gpt::tokenizer::Utf8Stream;
use rust_math::Rng;

use crate::generation::{penalize_presence, penalize_repetition};
use crate::speculative::{decode, DecodeSetup, Drafter, DraftStats, ModelDraft, PromptLookup};
use crate::finetune::Adapter;
use crate::qwen3::{KvCache, KvPrecision, Qwen3, Qwen3Config};
use crate::rglm::Rglm;
use crate::vocab::OutputVocab;
use crate::tokenizer::chat::{ChatTemplate, Message, Role};
use crate::tokenizer::Tokenizer;
use crate::tools::{find_tool, parse_tool_calls, Tool, ToolCall};
use crate::{Error, Result};

/// Most rounds of tool calls in one reply; the next reply is then an ordinary answer.
pub const MAX_TOOL_ROUNDS: usize = 4;

/// Runs a model token by token over its own KV cache: the CPU's [`KvCache`] ([`CpuEngine`]) or
/// another device's.
pub trait Engine {
    /// Runs `tokens` (at least one) after the cached ones and returns the logits of the last
    /// (`vocab_size` values; `−∞` outside a limited output vocabulary).
    ///
    /// # Errors
    /// Errors of the model: a token outside the embedding table, a full cache, a device failure.
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;

    /// Like [`Engine::forward`], but returns the logits of **every** token
    /// (`tokens.len() × vocab_size`, row by row): speculative decoding checks a draft with
    /// it. The default runs the tokens one at a time.
    ///
    /// # Errors
    /// As [`Engine::forward`].
    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut all = Vec::new();
        for &t in tokens {
            all.extend(self.forward(&[t])?);
        }
        Ok(all)
    }

    /// Keeps at most the first `len` cached tokens and returns how many it kept (fewer if the
    /// cache cannot go back exactly there, as [`KvCache::truncate`]).
    fn truncate(&mut self, len: usize) -> usize;
}

/// The CPU engine: [`Qwen3::forward`] on a [`KvCache`].
pub struct CpuEngine<'m> {
    model: &'m Qwen3,
    cache: KvCache,
}

impl<'m> CpuEngine<'m> {
    /// An engine with an empty cache.
    pub fn new(model: &'m Qwen3) -> Self {
        Self { model, cache: model.new_cache() }
    }

    /// An engine whose empty cache already has room for `context` tokens (it does not
    /// reallocate while it grows up to that; the memory is touched only as it fills).
    pub fn with_context(model: &'m Qwen3, context: usize) -> Self {
        let mut cache = model.new_cache();
        cache.reserve(context);
        Self { model, cache }
    }
}

impl Engine for CpuEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.model.forward(tokens, &mut self.cache)
    }

    fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.model.forward_all(tokens, &mut self.cache)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.cache.truncate(len)
    }
}

/// A loaded model that makes [`Engine`]s.
pub trait Model {
    /// The model's configuration.
    fn config(&self) -> &Qwen3Config;

    /// An engine with an empty cache that has room for `context` tokens.
    ///
    /// # Errors
    /// [`Error::Config`] if the context is not supported; the backend's errors (memory).
    fn engine(&self, context: usize) -> Result<Box<dyn Engine + '_>>;

    /// How the engines made from now on store keys and values.
    ///
    /// # Errors
    /// [`Error::Config`] if the backend does not support `precision` (by default only
    /// [`KvPrecision::F32`] is).
    fn set_kv_precision(&mut self, precision: KvPrecision) -> Result<()> {
        match precision {
            KvPrecision::F32 => Ok(()),
            other => Err(Error::Config(format!("this backend keeps an f32 KV cache, not {other:?}"))),
        }
    }
}

/// The CPU model: [`CpuEngine`]s whose caches reserve room for `context` tokens.
impl Model for Qwen3 {
    fn config(&self) -> &Qwen3Config {
        Qwen3::config(self)
    }

    fn engine(&self, context: usize) -> Result<Box<dyn Engine + '_>> {
        Ok(Box::new(CpuEngine::with_context(self, context)))
    }

    fn set_kv_precision(&mut self, precision: KvPrecision) -> Result<()> {
        Qwen3::set_kv_precision(self, precision);
        Ok(())
    }
}

/// Loads models for the commands that generate (`rustllm generate | chat`).
pub trait Backend {
    /// Loads the model of `file`, with a LoRA adapter file and an output vocabulary file
    /// ([`OutputVocab::load_ids`]) if given.
    ///
    /// # Errors
    /// [`Error::Config`] if the backend cannot run this model or option; file errors.
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> Result<Box<dyn Model + 'a>>;

    /// Names the backend for the status line, e.g. `2 threads`.
    fn describe(&self) -> String;
}

/// Loads a [`Qwen3`] for the CPU, with a LoRA adapter and an output vocabulary if given.
///
/// # Errors
/// Errors of [`Qwen3::load`], [`Adapter::load`], [`OutputVocab::load_ids`],
/// [`Qwen3::set_adapter`] and [`Qwen3::set_output_vocab`].
pub fn load_qwen3(file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> Result<Qwen3> {
    let mut model = Qwen3::load(file)?;
    if let Some(path) = adapter {
        let adapter = Adapter::load(path, model.config())?;
        model.set_adapter(&adapter)?;
    }
    if let Some(path) = vocab {
        model.set_output_vocab(Some(&OutputVocab::load_ids(path)?))?;
    }
    Ok(model)
}

/// The CPU backend: [`load_qwen3`], or the graph engine ([`crate::graph::GraphCpu`]) for the
/// families only it runs ([`crate::qwen3::Architecture::graph_only`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct Cpu;

impl Backend for Cpu {
    fn load<'a>(&'a self, file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> Result<Box<dyn Model + 'a>> {
        if Qwen3Config::from_rglm(file)?.architecture.graph_only() {
            return crate::graph::GraphCpu.load(file, adapter, vocab);
        }
        Ok(Box::new(load_qwen3(file, adapter, vocab)?))
    }

    fn describe(&self) -> String {
        format!("{} threads", rust_math::parallel::effective_threads())
    }
}

/// How a [`ChatSession`] generates.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatOptions {
    /// The model's chat template.
    pub template: ChatTemplate,
    /// Instructions that stay at the start of the conversation.
    pub system: Option<String>,
    /// Let the model reason before it answers.
    pub think: bool,
    /// Most tokens in one reply.
    pub max_reply: usize,
    /// Most tokens in the whole context; must exceed `max_reply`. Bounds the cache's memory.
    pub context: usize,
    /// Sampling settings.
    pub sampler: Sampler,
    /// Repetition penalty over the last [`ChatOptions::penalty_window`] tokens of the
    /// current reply (1 = none). Earlier messages do not count: an answer should be free to use
    /// the words of the question. (transformers penalises the whole prompt.)
    pub repetition_penalty: f32,
    /// See `repetition_penalty`.
    pub penalty_window: usize,
    /// Subtracted from the logit of every token already in the current reply (0 = none),
    /// after the repetition penalty and before sampling, as vLLM's `presence_penalty`: the
    /// whole reply counts (reasoning included), no window, the prompt does not.
    pub presence_penalty: f32,
    /// Tokens that end a reply.
    pub stops: Vec<u32>,
    /// Random seed.
    pub seed: u64,
    /// Most draft tokens of speculative decoding with drafts from the context
    /// ([`PromptLookup`]) or from a draft model ([`ChatSession::set_draft_engine`]); 0 = off. The reply is the same as without it on `Q8`/`Q4`
    /// weights (see [`crate::speculative`]); not for DeltaNet models.
    pub draft: usize,
    /// Tools the model may call ([`crate::tools`]); empty = none. Only for the Qwen3 and
    /// farabi templates.
    pub tools: Vec<Tool>,
}

/// One tool call made while answering, and the result sent back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolUse {
    /// The call.
    pub call: ToolCall,
    /// The `tool` message's text.
    pub result: String,
}

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model produced a stop token.
    Stop,
    /// `max_reply` tokens were produced.
    Length,
}

/// A finished reply. With tools it may take several rounds (a call, the result, the model
/// again): `text`, `finish`, `prompt_tokens` and `reused_tokens` are the last round's, the
/// other counts and times are summed over all rounds.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// Its text (reasoning included).
    pub text: String,
    /// Why it ended.
    pub finish: Finish,
    /// Tokens in the prompt.
    pub prompt_tokens: usize,
    /// How many of them were already in the cache.
    pub reused_tokens: usize,
    /// Tokens produced, without the stop tokens.
    pub tokens: usize,
    /// Old messages dropped to make room.
    pub dropped_messages: usize,
    /// Time spent on the prompt.
    pub prefill: Duration,
    /// Time spent producing the reply.
    pub decode: Duration,
    /// Speculative decoding: draft tokens checked, kept, and model calls while producing.
    pub drafts: DraftStats,
    /// The tool calls made before the answer, in order.
    pub tool_calls: Vec<ToolUse>,
}

/// A conversation.
pub struct ChatSession<'a> {
    config: Qwen3Config,
    tok: &'a Tokenizer,
    options: ChatOptions,
    messages: Vec<Message>,
    engine: Box<dyn Engine + 'a>,
    /// The tokens in `engine`'s cache.
    cached: Vec<u32>,
    rng: Rng,
    /// Drafts from a smaller model instead of the context.
    draft_model: Option<ModelDraft<'a>>,
}

impl<'a> ChatSession<'a> {
    /// Starts a conversation on the CPU ([`CpuEngine`]).
    ///
    /// # Errors
    /// [`Error::Config`] if the tokenizer has more tokens than the model, or the options
    /// are invalid: sampler settings, a repetition penalty that is not positive, a presence
    /// penalty that is not finite, `max_reply = 0`,
    /// `context ≤ max_reply`, a context longer than the model supports, or a draft length
    /// above [`crate::speculative::MAX_DRAFT`] or on a model with DeltaNet layers.
    pub fn new(model: &'a Qwen3, tok: &'a Tokenizer, options: ChatOptions) -> Result<Self> {
        Self::with_engine(model.config(), tok, options, Box::new(CpuEngine::new(model)))
    }

    /// Starts a conversation that runs a model with configuration `config` on `engine`, whose
    /// cache must be empty and hold `options.context` tokens.
    ///
    /// # Errors
    /// As [`ChatSession::new`].
    pub fn with_engine(config: &Qwen3Config, tok: &'a Tokenizer, options: ChatOptions, engine: Box<dyn Engine + 'a>) -> Result<Self> {
        let c = config;
        tok.check_embeddings(c.vocab_size)?;
        options.sampler.validate().map_err(|e| Error::Config(e.to_string()))?;
        if !(options.repetition_penalty.is_finite() && options.repetition_penalty > 0.0) {
            return Err(Error::Config(format!("the repetition penalty must be positive, not {}", options.repetition_penalty)));
        }
        if !options.presence_penalty.is_finite() {
            return Err(Error::Config(format!("the presence penalty must be finite, not {}", options.presence_penalty)));
        }
        if options.max_reply == 0 || options.context <= options.max_reply {
            return Err(Error::Config(format!(
                "the context ({}) must be longer than one reply ({}), and a reply at least 1 token",
                options.context, options.max_reply
            )));
        }
        if options.context > c.max_position_embeddings {
            return Err(Error::Config(format!("the model supports a context of at most {} tokens", c.max_position_embeddings)));
        }
        if !options.tools.is_empty() && !options.template.supports_tools() {
            return Err(Error::Config(format!("tools are supported only with the qwen3 and farabi templates, not {:?}", options.template)));
        }
        if options.draft > 0 {
            PromptLookup::new(options.draft).validate()?;
            if c.delta_net.is_some() {
                return Err(Error::Config("speculative decoding does not support models with DeltaNet layers (Qwen3.5)".into()));
            }
        }
        let rng = Rng::new(options.seed);
        let mut session = Self { tok, options, messages: Vec::new(), engine, cached: Vec::new(), rng, config: c.clone(), draft_model: None };
        session.clear();
        Ok(session)
    }

    /// Takes drafts of up to [`ChatOptions::draft`] tokens from a smaller model with the same
    /// tokenizer running on `engine` (empty cache, room for [`ChatOptions::context`] tokens)
    /// instead of from the context. Replies stay the same (see [`crate::speculative`]).
    ///
    /// # Errors
    /// [`Error::Config`] if `options.draft` is 0.
    pub fn set_draft_engine(&mut self, engine: Box<dyn Engine + 'a>) -> Result<()> {
        if self.options.draft == 0 {
            return Err(Error::Config("a draft model needs a draft length (--draft N)".into()));
        }
        self.draft_model = Some(ModelDraft::new(engine, self.options.draft, self.tok.len())?);
        Ok(())
    }

    /// Forgets the conversation (the system message stays).
    pub fn clear(&mut self) {
        self.messages = self.options.system.iter().map(|s| Message::new(Role::System, s.clone())).collect();
    }

    /// The conversation so far.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Answers `text`, passing the reply's text to `on_text` as it is produced.
    ///
    /// The oldest exchanges are dropped when the prompt and a full reply would not fit into
    /// the context. The prompt is rendered anew every time, as the template prescribes, and
    /// the part that equals the cached tokens is not computed again.
    ///
    /// With [`ChatOptions::tools`], a reply that calls tools ([`parse_tool_calls`]) is kept
    /// as an assistant message with those calls, each call's result (`on_text` also gets it,
    /// as `→ result` on a line of its own) goes in as a `tool` message, and the model goes on,
    /// at most [`MAX_TOOL_ROUNDS`] times. A call of an unknown tool gets an `error:` result.
    ///
    /// # Errors
    /// [`Error::Config`] if this message alone does not fit; errors of the model and of
    /// `on_text`. The conversation is then unchanged.
    pub fn reply(&mut self, text: &str, on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<Reply> {
        let mut messages = self.messages.clone();
        messages.push(Message::new(Role::User, text));
        let mut total: Option<Reply> = None;
        let mut uses = Vec::new();
        let mut round = 0;
        loop {
            let mut r = self.turn(&mut messages, on_text)?;
            if let Some(t) = &total {
                r.tokens += t.tokens;
                r.dropped_messages += t.dropped_messages;
                r.prefill += t.prefill;
                r.decode += t.decode;
                r.drafts.drafted += t.drafts.drafted;
                r.drafts.accepted += t.drafts.accepted;
                r.drafts.calls += t.drafts.calls;
                r.drafts.drafting += t.drafts.drafting;
            }
            let calls = if self.options.tools.is_empty() || r.finish != Finish::Stop || round == MAX_TOOL_ROUNDS { None } else { parse_tool_calls(&r.text) };
            let Some((content, calls)) = calls else {
                messages.push(Message::new(Role::Assistant, r.text.clone()));
                self.messages = messages;
                r.tool_calls = uses;
                return Ok(r);
            };
            messages.push(Message::tool_calls(content, calls.clone()));
            for call in calls {
                let result = match find_tool(&self.options.tools, &call.name) {
                    Some(tool) => tool.run(&call.arguments),
                    None => format!("error: there is no tool {:?}", call.name),
                };
                on_text(&format!("\n→ {result}\n"))?;
                messages.push(Message::new(Role::Tool, result.clone()));
                uses.push(ToolUse { call, result });
            }
            total = Some(r);
            round += 1;
        }
    }

    /// One round: renders `messages` (dropping old exchanges from it if needed), feeds what
    /// the cache lacks and produces one assistant message, which is not added to `messages`.
    fn turn(&mut self, messages: &mut Vec<Message>, on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<Reply> {
        let room = self.options.context - self.options.max_reply;
        let first = usize::from(self.options.system.is_some());
        let mut dropped = 0;
        let ids = loop {
            let ids = self.encode(messages, true)?;
            if ids.len() <= room {
                break ids;
            }
            // the oldest exchange: a user message and everything up to the next one
            let current = messages.iter().rposition(|m| m.role == Role::User).unwrap_or(0);
            if first >= current {
                return Err(Error::Config(format!("the message needs {} tokens of context, but only {room} are left beside the reply", ids.len())));
            }
            let next = messages[first + 1..].iter().position(|m| m.role == Role::User).map_or(current, |p| first + 1 + p);
            messages.drain(first..next);
            dropped += next - first;
        };
        // At least the last token is processed again: its logits are needed.
        let common = ids.iter().zip(&self.cached).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        // A model with DeltaNet layers may go back further (to a saved state).
        let common = self.engine.truncate(common);
        self.cached.truncate(common);
        let start = Instant::now();
        // Such a model saves its state after each call with several tokens: the history
        // and the generation prompt go in separately, so the next turn, whose prompt
        // renders this reply differently, can return to the end of the history.
        let history = if self.config.delta_net.is_some() {
            let h = self.encode(messages, false)?;
            if ids.starts_with(&h) { h.len() } else { common }
        } else {
            common
        };
        let logits = if history >= common + 2 && history + 2 <= ids.len() {
            self.feed(&ids[common..history])?;
            self.feed(&ids[history..])?
        } else {
            self.feed(&ids[common..])?
        };
        let prefill = start.elapsed();

        let start = Instant::now();
        let mut stream = Utf8Stream::new();
        let mut reply = String::new();
        let setup = DecodeSetup { vocab: self.tok.len(), max_tokens: self.options.max_reply, stops: &self.options.stops };
        let mut lookup = PromptLookup::new(self.options.draft);
        let drafter: Option<&mut dyn Drafter> = match &mut self.draft_model {
            Some(m) => Some(m),
            None if self.options.draft > 0 => Some(&mut lookup),
            None => None,
        };
        let (opts, rng, tok) = (&self.options, &mut self.rng, self.tok);
        let mut choose = |logits: &mut [f32], produced: &[u32]| -> Result<u32> {
            let recent = &produced[produced.len().saturating_sub(opts.penalty_window)..];
            penalize_repetition(logits, recent, opts.repetition_penalty);
            penalize_presence(logits, produced, opts.presence_penalty);
            Ok(opts.sampler.sample(logits, rng).map_err(|e| Error::Config(e.to_string()))? as u32)
        };
        let mut on_token = |next: u32| -> Result<()> {
            let piece = stream.push(tok.token_bytes(next).unwrap_or_default());
            if !piece.is_empty() {
                on_text(&piece)?;
                reply.push_str(&piece);
            }
            Ok(())
        };
        let (produced, finish, drafts) = decode(self.engine.as_mut(), &mut self.cached, logits, &setup, drafter, &mut choose, &mut on_token)?;
        let rest = stream.finish();
        if !rest.is_empty() {
            on_text(&rest)?;
            reply.push_str(&rest);
        }
        Ok(Reply {
            text: reply,
            finish,
            prompt_tokens: ids.len(),
            reused_tokens: common,
            tokens: produced.len(),
            dropped_messages: dropped,
            prefill,
            decode: start.elapsed(),
            drafts,
            tool_calls: Vec::new(),
        })
    }

    /// The prompt for `messages`, with the tool definitions.
    fn encode(&self, messages: &[Message], add_generation_prompt: bool) -> Result<Vec<u32>> {
        let tools: Vec<&str> = self.options.tools.iter().map(|t| t.definition()).collect();
        self.options.template.encode_with_tools(self.tok, messages, &tools, add_generation_prompt, self.options.think)
    }

    /// Runs `tokens` through the model, keeping `cached` in step with the cache.
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let logits = self.engine.forward(tokens)?;
        self.cached.extend_from_slice(tokens);
        Ok(logits)
    }
}
