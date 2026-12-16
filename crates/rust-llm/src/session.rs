//! A conversation with a model: the message history, the KV cache that is reused between
//! turns, and the generation loop. [`Engine`] and [`Backend`] let another crate (rust-vulkan's
//! GPU decoder) run the model for `generate` and `chat`; [`Cpu`] is this crate's own.

use std::time::{Duration, Instant};

use rust_gpt::sampling::Sampler;
use rust_gpt::tokenizer::Utf8Stream;
use rust_math::Rng;

use crate::generation::{penalize_presence, penalize_repetition};
use crate::qwen3::{KvCache, Qwen3};
use crate::tokenizer::chat::{ChatTemplate, Message, Role};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Runs a model token by token over its own KV cache: the CPU's [`KvCache`] ([`CpuEngine`]) or
/// another device's.
pub trait Engine {
    /// Runs `tokens` (at least one) after the cached ones and returns the logits of the last
    /// (`vocab_size` values; `−∞` outside a limited output vocabulary).
    ///
    /// # Errors
    /// Errors of the model: a token outside the embedding table, a full cache, a device failure.
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>>;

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
}

impl Engine for CpuEngine<'_> {
    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.model.forward(tokens, &mut self.cache)
    }

    fn truncate(&mut self, len: usize) -> usize {
        self.cache.truncate(len)
    }
}

/// Makes [`Engine`]s for the commands that generate (`rustllm generate | chat`).
pub trait Backend {
    /// An engine for `model` with room for `context` tokens.
    ///
    /// # Errors
    /// [`Error::Config`] if the backend cannot run this model or context.
    fn engine<'a>(&'a self, model: &'a Qwen3, context: usize) -> Result<Box<dyn Engine + 'a>>;

    /// Names the backend for the status line, e.g. `2 threads`.
    fn describe(&self) -> String;
}

/// The CPU backend ([`CpuEngine`]; `context` only bounds what callers feed).
#[derive(Debug, Clone, Copy, Default)]
pub struct Cpu;

impl Backend for Cpu {
    fn engine<'a>(&'a self, model: &'a Qwen3, _context: usize) -> Result<Box<dyn Engine + 'a>> {
        Ok(Box::new(CpuEngine::new(model)))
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
}

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model produced a stop token.
    Stop,
    /// `max_reply` tokens were produced.
    Length,
}

/// A finished reply.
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
    /// Tokens produced, without the stop token.
    pub tokens: usize,
    /// Old messages dropped to make room.
    pub dropped_messages: usize,
    /// Time spent on the prompt.
    pub prefill: Duration,
    /// Time spent producing the reply.
    pub decode: Duration,
}

/// A conversation.
pub struct ChatSession<'a> {
    model: &'a Qwen3,
    tok: &'a Tokenizer,
    options: ChatOptions,
    messages: Vec<Message>,
    engine: Box<dyn Engine + 'a>,
    /// The tokens in `engine`'s cache.
    cached: Vec<u32>,
    rng: Rng,
}

impl<'a> ChatSession<'a> {
    /// Starts a conversation on the CPU ([`CpuEngine`]).
    ///
    /// # Errors
    /// [`Error::Config`] if the tokenizer has more tokens than the model, or the options
    /// are invalid: sampler settings, a repetition penalty that is not positive, a presence
    /// penalty that is not finite, `max_reply = 0`,
    /// `context ≤ max_reply`, or a context longer than the model supports.
    pub fn new(model: &'a Qwen3, tok: &'a Tokenizer, options: ChatOptions) -> Result<Self> {
        Self::with_engine(model, tok, options, Box::new(CpuEngine::new(model)))
    }

    /// Starts a conversation that runs `model` on `engine`, whose cache must be empty and hold
    /// `options.context` tokens.
    ///
    /// # Errors
    /// As [`ChatSession::new`].
    pub fn with_engine(model: &'a Qwen3, tok: &'a Tokenizer, options: ChatOptions, engine: Box<dyn Engine + 'a>) -> Result<Self> {
        let c = model.config();
        if tok.len() > c.vocab_size {
            return Err(Error::Config(format!("the tokenizer has {} tokens but the model only {} embeddings", tok.len(), c.vocab_size)));
        }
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
        let rng = Rng::new(options.seed);
        let mut session = Self { model, tok, options, messages: Vec::new(), engine, cached: Vec::new(), rng };
        session.clear();
        Ok(session)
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
    /// # Errors
    /// [`Error::Config`] if this message alone does not fit; errors of the model and of
    /// `on_text`. The conversation is then unchanged.
    pub fn reply(&mut self, text: &str, on_text: &mut dyn FnMut(&str) -> Result<()>) -> Result<Reply> {
        let mut messages = self.messages.clone();
        messages.push(Message::new(Role::User, text));
        let room = self.options.context - self.options.max_reply;
        let first = usize::from(self.options.system.is_some());
        let mut dropped = 0;
        let ids = loop {
            let ids = self.options.template.encode(self.tok, &messages, true, self.options.think);
            if ids.len() <= room {
                break ids;
            }
            if messages.len() <= first + 1 {
                return Err(Error::Config(format!("the message needs {} tokens of context, but only {room} are left beside the reply", ids.len())));
            }
            messages.drain(first..first + 2); // a user message and its answer
            dropped += 2;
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
        let history = if self.model.config().delta_net.is_some() {
            let h = self.options.template.encode(self.tok, &messages, false, self.options.think);
            if ids.starts_with(&h) { h.len() } else { common }
        } else {
            common
        };
        let mut logits = if history >= common + 2 && history + 2 <= ids.len() {
            self.feed(&ids[common..history])?;
            self.feed(&ids[history..])?
        } else {
            self.feed(&ids[common..])?
        };
        let prefill = start.elapsed();

        let start = Instant::now();
        let mut produced: Vec<u32> = Vec::new();
        let mut stream = Utf8Stream::new();
        let mut reply = String::new();
        let finish = loop {
            // Only real tokens can be sampled (the table may be padded past the vocabulary).
            let logits_now = &mut logits[..self.tok.len()];
            let recent = &produced[produced.len().saturating_sub(self.options.penalty_window)..];
            penalize_repetition(logits_now, recent, self.options.repetition_penalty);
            penalize_presence(logits_now, &produced, self.options.presence_penalty);
            let next = self.options.sampler.sample(logits_now, &mut self.rng).map_err(|e| Error::Config(e.to_string()))? as u32;
            if self.options.stops.contains(&next) {
                break Finish::Stop;
            }
            produced.push(next);
            let piece = stream.push(self.tok.token_bytes(next).unwrap_or_default());
            if !piece.is_empty() {
                on_text(&piece)?;
                reply.push_str(&piece);
            }
            if produced.len() == self.options.max_reply {
                break Finish::Length;
            }
            logits = self.feed(&[next])?;
        };
        let rest = stream.finish();
        if !rest.is_empty() {
            on_text(&rest)?;
            reply.push_str(&rest);
        }
        messages.push(Message::new(Role::Assistant, reply.clone()));
        self.messages = messages;
        Ok(Reply {
            text: reply,
            finish,
            prompt_tokens: ids.len(),
            reused_tokens: common,
            tokens: produced.len(),
            dropped_messages: dropped,
            prefill,
            decode: start.elapsed(),
        })
    }

    /// Runs `tokens` through the model, keeping `cached` in step with the cache.
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let logits = self.engine.forward(tokens)?;
        self.cached.extend_from_slice(tokens);
        Ok(logits)
    }
}
