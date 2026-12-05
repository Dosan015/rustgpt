//! Training examples.

use rust_gpt::dataset::json::{self, Json};

use crate::tokenizer::chat::{ChatTemplate, Message, Role};
use crate::tokenizer::{AddedTokens, Tokenizer};
use crate::{Error, Result};

/// A tokenized example: the model learns to predict `tokens[first_target..]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Example {
    /// All tokens.
    pub tokens: Vec<u32>,
    /// Index of the first token that counts.
    pub first_target: usize,
}

impl Example {
    /// Number of tokens that count.
    pub fn targets(&self) -> usize {
        self.tokens.len() - self.first_target.max(1)
    }
}

/// The examples of a file, and how many records were longer than the limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Examples {
    /// Usable examples.
    pub examples: Vec<Example>,
    /// Conversations left out because they are too long.
    pub too_long: usize,
    /// Records left out because the question or the answer is empty.
    pub empty: usize,
}

/// Reads examples from JSON: an array of records, or one record per line (JSONL). A record is
/// * `{"messages": [{"role": …, "content": …}, …]}`, ending with an assistant message;
/// * `{"instruction": …, "input": …, "output": …}` (`input` may be absent or empty); or
/// * `{"text": …}`: plain text, cut into windows of `max_len` tokens, all of which count
///   (after the BOS token, if the tokenizer has one).
///
/// In conversations only the last answer and its end-of-turn token (`<|im_end|>`, Llama 3's
/// `<|eot_id|>`) count, after exactly the prompt
/// that `rustllm chat` uses without thinking. Conversations longer than `max_len` tokens are
/// left out, not cut: a cut answer would teach the model to stop early or not at all.
///
/// # Errors
/// [`Error::Format`] (with the record's number) for invalid JSON or an unknown record;
/// [`Error::Config`] if the tokenizer has no end-of-turn token or `max_len < 2`.
pub fn parse_examples(text: &str, tok: &Tokenizer, template: ChatTemplate, max_len: usize) -> Result<Examples> {
    let end_name = template.end_of_turn();
    let end = tok.added_token_id(end_name).ok_or_else(|| Error::Config(format!("the tokenizer has no {end_name}")))?;
    if max_len < 2 {
        return Err(Error::Config("the maximum length must be at least 2 tokens".into()));
    }
    let bad = |n: usize, what: &str| Error::Format(format!("record {}: {what}", n + 1));
    let records = if text.trim_start().starts_with('[') {
        match json::parse(text) {
            Ok(Json::Array(items)) => items,
            Ok(_) => unreachable!("starts with ["),
            Err(e) => return Err(Error::Format(format!("not valid JSON: {e}"))),
        }
    } else {
        let lines = text.lines().filter(|l| !l.trim().is_empty()).enumerate();
        lines.map(|(n, l)| json::parse(l).map_err(|e| bad(n, &e))).collect::<Result<Vec<_>>>()?
    };
    let mut out = Examples { examples: Vec::new(), too_long: 0, empty: 0 };
    for (n, record) in records.iter().enumerate() {
        if let Some(text) = record.get("text").and_then(Json::as_str) {
            let ids = tok.encode(text, AddedTokens::AsText);
            let bos = tok.bos_token();
            let windows = ids.chunks(max_len - usize::from(bos.is_some())).map(|w| bos.into_iter().chain(w.iter().copied()).collect::<Vec<u32>>());
            out.examples.extend(windows.filter(|w| w.len() >= 2).map(|tokens| Example { tokens, first_target: 1 }));
            continue;
        }
        let mut messages = messages(record).map_err(|e| bad(n, e))?;
        let Some(answer) = messages.pop().filter(|m| m.role == Role::Assistant) else {
            return Err(bad(n, "does not end with an answer"));
        };
        if answer.content.trim().is_empty() || messages.last().is_none_or(|m| m.content.trim().is_empty()) {
            out.empty += 1;
            continue;
        }
        let mut tokens = template.encode(tok, &messages, true, false);
        let first_target = tokens.len();
        tokens.extend(tok.encode(answer.content.trim(), AddedTokens::AsText));
        tokens.push(end);
        if tokens.len() > max_len {
            out.too_long += 1;
        } else {
            out.examples.push(Example { tokens, first_target });
        }
    }
    Ok(out)
}

fn messages(record: &Json) -> std::result::Result<Vec<Message>, &'static str> {
    let field = |key: &str| record.get(key).and_then(Json::as_str).map(str::trim);
    if let Some(list) = record.get("messages") {
        let list = list.as_array().ok_or("messages is not a list")?;
        let parse = |m: &Json| {
            let role = match m.get("role").and_then(Json::as_str) {
                Some("system") => Role::System,
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                _ => return Err("a message has an unknown role"),
            };
            Ok(Message::new(role, m.get("content").and_then(Json::as_str).ok_or("a message has no content")?))
        };
        return list.iter().map(parse).collect();
    }
    let (Some(question), Some(answer)) = (field("instruction"), field("output")) else {
        return Err("needs messages, instruction and output, or text");
    };
    let question = match field("input") {
        Some(input) if !input.is_empty() => format!("{question}\n\n{input}"),
        _ => question.to_string(),
    };
    Ok(vec![Message::new(Role::User, question), Message::new(Role::Assistant, answer)])
}
