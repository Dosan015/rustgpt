//! Chat: conversations as token sequences with the chat tokens of
//! [`AnyTokenizer::Chat`], the masked dataset for
//! supervised fine-tuning, and replies that stop at `<|end|>`.
//!
//! A conversation is encoded as
//!
//! ```text
//! <|user|> question <|end|> <|assistant|> reply <|end|> <|user|> … <|end|> <|assistant|> …
//! ```
//!
//! (after `<|doc|><|chat|>` for a model with [`AnyTokenizer::Special`] tokens). Fine-tuning learns only the assistant's replies and their `<|end|>` (the mask of
//! [`encode_conversation`]); the user's text and the role tokens are context.

use std::path::Path;

use rust_math::{Float, Rng};

use crate::dataset::json::{self, Json};
use crate::dataset::{load_txt, TokenDataset};
use crate::inference::Decoder;
use crate::model::Gpt;
use crate::sampling::{Penalties, Sampler};
use crate::tokenizer::{AnyTokenizer, ChatIds, Tokenizer};
use crate::{Error, Result};

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The person.
    User,
    /// The model.
    Assistant,
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Its author.
    pub role: Role,
    /// Its text.
    pub content: String,
}

impl Message {
    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: Role::User, content: content.into() }
    }

    /// An assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: Role::Assistant, content: content.into() }
    }
}

/// The chat token ids of `tokenizer`.
///
/// # Errors
/// [`Error::Config`] if the tokenizer has no chat tokens.
pub fn chat_ids(tokenizer: &AnyTokenizer) -> Result<ChatIds> {
    tokenizer.chat_ids().ok_or_else(|| Error::Config("the model has no chat tokens: fine-tune it with `rustgpt sft` first".into()))
}

/// Token ids of `messages` and, for each id, whether fine-tuning trains on it (the
/// assistant's text and its `<|end|>`).
///
/// # Errors
/// [`Error::Config`] if the tokenizer has no chat tokens; encoding errors.
pub fn encode_conversation(tokenizer: &AnyTokenizer, messages: &[Message]) -> Result<(Vec<usize>, Vec<bool>)> {
    let ids = chat_ids(tokenizer)?;
    let mut tokens: Vec<usize> = ids.opening.into_iter().flatten().collect();
    let mut mask = vec![false; tokens.len()];
    for m in messages {
        let (start, learn) = match m.role {
            Role::User => (ids.user, false),
            Role::Assistant => (ids.assistant, true),
        };
        tokens.push(start);
        mask.push(false);
        let text = tokenizer.encode(&m.content)?;
        mask.extend(std::iter::repeat_n(learn, text.len() + 1));
        tokens.extend(text);
        tokens.push(ids.end);
    }
    Ok((tokens, mask))
}

/// The prompt that asks for the next assistant reply: `messages` followed by `<|assistant|>`.
///
/// # Errors
/// As [`encode_conversation`].
pub fn reply_prompt(tokenizer: &AnyTokenizer, messages: &[Message]) -> Result<Vec<usize>> {
    let mut tokens = encode_conversation(tokenizer, messages)?.0;
    tokens.push(chat_ids(tokenizer)?.assistant);
    Ok(tokens)
}

/// Parses conversations from JSON lines: `{"messages": [{"role": "user"|"assistant",
/// "content": "…"}, …]}`. Other fields are ignored; blank lines are skipped.
///
/// # Errors
/// [`Error::Parse`] with the line number for malformed JSON, a missing or empty `messages`
/// array, an unknown role or a non-string content.
pub fn parse_conversations(text: &str) -> Result<Vec<Vec<Message>>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |reason: &str| Error::Parse { line: i + 1, reason: reason.to_string() };
        let value = json::parse(line).map_err(|e| bad(&e))?;
        let messages = value.get("messages").and_then(Json::as_array).filter(|m| !m.is_empty()).ok_or_else(|| bad("missing \"messages\" array"))?;
        let conversation = messages
            .iter()
            .map(|m| {
                let role = match m.get("role").and_then(Json::as_str) {
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    other => return Err(bad(&format!("unknown role {other:?}"))),
                };
                let content = m.get("content").and_then(Json::as_str).ok_or_else(|| bad("\"content\" is not a string"))?;
                Ok(Message { role, content: content.to_string() })
            })
            .collect::<Result<Vec<_>>>()?;
        out.push(conversation);
    }
    Ok(out)
}

/// Reads conversations from a JSON lines file (see [`parse_conversations`]).
///
/// # Errors
/// [`Error::Io`] or [`Error::Parse`].
pub fn load_conversations(path: impl AsRef<Path>) -> Result<Vec<Vec<Message>>> {
    parse_conversations(&load_txt(path)?)
}

/// All conversations back to back as one masked token stream (see
/// [`TokenDataset::with_mask`]) whose training windows begin at conversations (see
/// [`TokenDataset::with_starts`]), so every trained reply has its question in the window;
/// encoded on [`rust_math::parallel`]'s threads, in order.
///
/// # Errors
/// As [`encode_conversation`].
pub fn chat_dataset(tokenizer: &AnyTokenizer, conversations: &[Vec<Message>]) -> Result<TokenDataset> {
    chat_ids(tokenizer)?;
    type Encoded = Option<Result<(Vec<usize>, Vec<bool>)>>;
    let mut parts: Vec<Encoded> = vec![None; conversations.len()];
    let per = conversations.len().div_ceil(64).max(1);
    rust_math::parallel::for_each_chunk(&mut parts, per, |k, chunk| {
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = Some(encode_conversation(tokenizer, &conversations[k * per + i]));
        }
    });
    let (mut tokens, mut mask, mut starts) = (Vec::new(), Vec::new(), Vec::new());
    for part in parts {
        let (t, m) = part.expect("every conversation is encoded")?;
        if !t.is_empty() {
            starts.push(tokens.len());
        }
        tokens.extend(t);
        mask.extend(m);
    }
    TokenDataset::with_mask(tokens, mask)?.with_starts(starts)
}

/// Generates the assistant's reply to `prompt` (from [`reply_prompt`]): samples until
/// `<|end|>` or a new `<|doc|>` (not returned), `max_tokens` tokens, or the end of the context window, calling
/// `on_token` with each token of the reply. Prompts longer than the context keep their last
/// `block_size - 1` tokens.
///
/// # Errors
/// [`Error::Config`] for an empty prompt, an invalid sampler or a tokenizer without chat
/// tokens; model errors.
pub fn reply<T: Float>(
    gpt: &Gpt<T>,
    ids: ChatIds,
    prompt: &[usize],
    max_tokens: usize,
    sampler: &Sampler,
    rng: &mut Rng,
    on_token: impl FnMut(usize),
) -> Result<Vec<usize>> {
    reply_with(&mut Decoder::new(gpt), ids, prompt, max_tokens, sampler, rng, on_token)
}

/// [`reply`] on a given (e.g. [`Decoder::with_bf16_weights`]) decoder, which is reset first.
///
/// # Errors
/// As [`reply`].
pub fn reply_with<T: Float>(
    decoder: &mut Decoder<'_, T>,
    ids: ChatIds,
    prompt: &[usize],
    max_tokens: usize,
    sampler: &Sampler,
    rng: &mut Rng,
    on_token: impl FnMut(usize),
) -> Result<Vec<usize>> {
    reply_penalized(decoder, ids, prompt, max_tokens, sampler, &Penalties::NONE, rng, on_token)
}

/// [`reply_with`] whose logits get `penalties` for the reply's tokens so far before each draw
/// (the prompt is not penalised). With [`Penalties::NONE`] the reply is [`reply_with`]'s, bit
/// for bit.
///
/// # Errors
/// As [`reply`]; [`Error::Config`] for invalid penalties.
#[allow(clippy::too_many_arguments)]
pub fn reply_penalized<T: Float>(
    decoder: &mut Decoder<'_, T>,
    ids: ChatIds,
    prompt: &[usize],
    max_tokens: usize,
    sampler: &Sampler,
    penalties: &Penalties,
    rng: &mut Rng,
    mut on_token: impl FnMut(usize),
) -> Result<Vec<usize>> {
    if prompt.is_empty() {
        return Err(Error::Config("prompt must contain at least one token".into()));
    }
    sampler.validate()?;
    penalties.validate()?;
    let block = decoder.block_size();
    decoder.reset();
    decoder.feed_all(&prompt[prompt.len().saturating_sub(block - 1).min(prompt.len() - 1)..])?;
    let mut out = Vec::new();
    let mut logits = Vec::new();
    while out.len() < max_tokens {
        let next = if penalties.is_none() {
            sampler.sample(decoder.logits(), rng)?
        } else {
            logits.clear();
            logits.extend_from_slice(decoder.logits());
            penalties.apply(&mut logits, &out);
            sampler.sample(&logits, rng)?
        };
        if next == ids.end || ids.opening.is_some_and(|o| next == o[0]) {
            break;
        }
        on_token(next);
        out.push(next);
        if decoder.is_full() {
            break;
        }
        decoder.feed(next)?;
    }
    Ok(out)
}
