//! Text ↔ token ids.

mod bpe;
mod byte_bpe;
pub mod case;
mod char;
mod parallel;
mod phrases;
mod pretokenize;
pub mod special;
mod unigram;
mod vocab;

pub use bpe::BpeTokenizer;
pub use byte_bpe::{ByteBpeTokenizer, Utf8Stream};
pub use case::Case;
pub use char::CharTokenizer;
pub use parallel::encode_parallel;
pub use pretokenize::Pretokenizer;
pub use unigram::UnigramTokenizer;
pub use vocab::Vocab;

use crate::dataset::json::{self, Json};
use crate::{Error, Result};

/// Converts between text and token ids.
pub trait Tokenizer {
    /// Splits `text` into token ids.
    ///
    /// # Errors
    /// [`Error::UnknownToken`] if `text` contains something
    /// the vocabulary cannot represent.
    fn encode(&self, text: &str) -> Result<Vec<usize>>;

    /// Joins token ids back into text.
    ///
    /// # Errors
    /// [`Error::UnknownId`] for an id outside the vocabulary.
    fn decode(&self, ids: &[usize]) -> Result<String>;

    /// Joins token ids into raw bytes. Differs from `decode(ids).into_bytes()` only for
    /// byte-level tokenizers, where a token can hold part of a UTF-8 character.
    ///
    /// # Errors
    /// [`Error::UnknownId`] for an id outside the vocabulary.
    fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        self.decode(ids).map(String::into_bytes)
    }

    /// Number of distinct tokens.
    fn vocab_size(&self) -> usize;

    /// The token that starts a document, if the vocabulary has one.
    fn document_start(&self) -> Option<usize> {
        None
    }

    /// Whether a token can span several words of a line (phrases): a large text may then be
    /// cut for threads only at line breaks.
    fn joins_words(&self) -> bool {
        false
    }
}

/// Either tokenizer, chosen at runtime (e.g. when loading `vocab.json`).
#[derive(Debug, Clone, PartialEq)]
pub enum AnyTokenizer {
    /// One token per character.
    Char(CharTokenizer),
    /// Character-level byte-pair encoding.
    Bpe(BpeTokenizer),
    /// Byte-level byte-pair encoding (encodes any text).
    ByteBpe(ByteBpeTokenizer),
    /// Byte-level unigram language model (encodes any text).
    Unigram(UnigramTokenizer),
    /// Another tokenizer plus the chat tokens [`CHAT_TOKENS`] at ids `base.vocab_size()..+3`.
    /// Text never encodes to them (no control-token injection): only
    /// [`crate::chat`] puts them into a sequence.
    Chat(Box<AnyTokenizer>),
    /// Another tokenizer plus the [`special::SPECIAL_TOKENS`] after its vocabulary, for models
    /// trained with them from the start. They include the chat tokens. Text never encodes to
    /// them: only [`crate::chat`] and [`special::encode_corpus`] put them into a sequence.
    Special(Box<AnyTokenizer>),
}

/// The chat tokens of [`AnyTokenizer::Chat`], in id order: a user turn starts, an assistant
/// turn starts, a turn ends.
pub const CHAT_TOKENS: [&str; 3] = ["<|user|>", "<|assistant|>", "<|end|>"];

/// The ids of the chat tokens in a tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatIds {
    /// `<|user|>`
    pub user: usize,
    /// `<|assistant|>`
    pub assistant: usize,
    /// `<|end|>`
    pub end: usize,
    /// `<|doc|>` and `<|chat|>`, which open a conversation ([`AnyTokenizer::Special`] only).
    pub opening: Option<[usize; 2]>,
}

impl AnyTokenizer {
    /// Adds the chat tokens (unchanged if it has them already).
    pub fn with_chat_tokens(self) -> Self {
        match self {
            Self::Chat(_) | Self::Special(_) => self,
            t => Self::Chat(Box::new(t)),
        }
    }

    /// Adds the [`special::SPECIAL_TOKENS`] (unchanged if it has them already).
    ///
    /// # Errors
    /// [`Error::Config`] for a tokenizer with the chat tokens of fine-tuning.
    pub fn with_special_tokens(self) -> Result<Self> {
        match self {
            Self::Special(_) => Ok(self),
            Self::Chat(_) => Err(Error::Config("the tokenizer already has chat tokens".into())),
            t => Ok(Self::Special(Box::new(t))),
        }
    }

    /// The id of the special token `name` (e.g. `"<|doc|>"`), if this tokenizer has it.
    fn special_id(&self, name: &str) -> Option<usize> {
        match self {
            Self::Special(base) => special::index(name).map(|i| base.vocab_size() + i),
            _ => None,
        }
    }

    /// The ids of the chat tokens, if this tokenizer has them.
    pub fn chat_ids(&self) -> Option<ChatIds> {
        match self {
            Self::Chat(base) => {
                let n = base.vocab_size();
                Some(ChatIds { user: n, assistant: n + 1, end: n + 2, opening: None })
            }
            Self::Special(_) => Some(ChatIds {
                user: self.special_id(CHAT_TOKENS[0])?,
                assistant: self.special_id(CHAT_TOKENS[1])?,
                end: self.special_id(CHAT_TOKENS[2])?,
                opening: Some([self.special_id("<|doc|>")?, self.special_id("<|chat|>")?]),
            }),
            _ => None,
        }
    }

    /// The tokenizer of ordinary text (itself unless it is [`AnyTokenizer::Chat`] or [`AnyTokenizer::Special`]).
    pub fn base(&self) -> &AnyTokenizer {
        match self {
            Self::Chat(base) | Self::Special(base) => base,
            t => t,
        }
    }

    /// Decodes runs of ordinary ids with the base tokenizer and the added tokens as their names.
    fn decode_named(base: &AnyTokenizer, names: &[&str], ids: &[usize]) -> Result<Vec<u8>> {
        let n = base.vocab_size();
        let mut out = Vec::new();
        for run in ids.split_inclusive(|&id| id >= n) {
            let (text, special) = match run.split_last() {
                Some((&last, text)) if last >= n => (text, Some(last)),
                _ => (run, None),
            };
            out.extend(base.decode_bytes(text)?);
            if let Some(id) = special {
                let name = names.get(id - n).ok_or(Error::UnknownId(id))?;
                out.extend(name.as_bytes());
            }
        }
        Ok(out)
    }
}

impl AnyTokenizer {
    /// Serialises as `{"type":"char","tokens":[…]}`,
    /// `{"type":"bpe","tokens":[…],"merges":[[a,b,id],…]}` or
    /// `{"type":"byte_bpe","merges":[[a,b,id],…]}` (byte tokens are implicit) or
    /// `{"type":"unigram","tokens":[[byte,…],…],"scores":[…]}` (tokens from id 256, scores of
    /// all ids). Tokenizers add `"pretokenizer":"words"` unless they use
    /// [`Pretokenizer::Space`], `"phrases":[id,…]` if they have phrases and `"case":"marker"` unless [`Case::Keep`], so older files
    /// are unchanged.
    pub fn to_json(&self) -> String {
        self.to_value().to_string()
    }

    fn to_value(&self) -> Json {
        let tokens = |v: &Vocab| Json::Array(v.tokens().iter().cloned().map(Json::String).collect());
        let num = |n: usize| Json::Number(n as f64);
        let merges = |m: &[((usize, usize), usize)]| {
            Json::Array(m.iter().map(|&((a, b), id)| Json::Array(vec![num(a), num(b), num(id)])).collect())
        };
        let pre = |p: Pretokenizer| match p {
            Pretokenizer::Space => vec![],
            p => vec![("pretokenizer".to_string(), Json::String(p.name().into()))],
        };
        let case = |c: Case| match c {
            Case::Keep => vec![],
            c => vec![("case".to_string(), Json::String(c.name().into()))],
        };
        match self {
            Self::Char(t) => Json::Object(vec![
                ("type".into(), Json::String("char".into())),
                ("tokens".into(), tokens(t.vocab())),
            ]),
            Self::Bpe(t) => Json::Object(
                [
                    vec![
                        ("type".into(), Json::String("bpe".into())),
                        ("tokens".into(), tokens(t.vocab())),
                        ("merges".into(), merges(t.merges())),
                    ],
                    pre(t.pretokenizer()),
                ]
                .concat(),
            ),
            Self::ByteBpe(t) => Json::Object(
                [vec![("type".into(), Json::String("byte_bpe".into())), ("merges".into(), merges(t.merges()))], pre(t.pretokenizer()), case(t.case())]
                    .concat(),
            ),
            Self::Unigram(t) => Json::Object(
                [
                    vec![
                        ("type".into(), Json::String("unigram".into())),
                        ("tokens".into(), Json::Array(t.learned().iter().map(|b| Json::Array(b.iter().map(|&x| num(usize::from(x))).collect())).collect())),
                        ("scores".into(), Json::Array(t.scores().iter().map(|&x| Json::Number(x)).collect())),
                    ],
                    pre(t.pretokenizer()),
                    case(t.case()),
                    match t.phrase_ids() {
                        ids if ids.is_empty() => vec![],
                        ids => vec![("phrases".into(), Json::Array(ids.into_iter().map(num).collect()))],
                    },
                ]
                .concat(),
            ),
            Self::Chat(base) => Json::Object(vec![("type".into(), Json::String("chat".into())), ("base".into(), base.to_value())]),
            Self::Special(base) => Json::Object(vec![
                ("type".into(), Json::String("special".into())),
                ("base".into(), base.to_value()),
                ("tokens".into(), Json::Array(special::SPECIAL_TOKENS.iter().map(|t| Json::String((*t).into())).collect())),
            ]),
        }
    }

    /// Parses the format written by [`AnyTokenizer::to_json`].
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or an unexpected structure.
    pub fn from_json(text: &str) -> Result<Self> {
        let value = json::parse(text).map_err(|e| Error::Format(format!("vocab.json: {e}")))?;
        Self::from_value(&value, true)
    }

    fn from_value(value: &Json, outer: bool) -> Result<Self> {
        let bad = |what: &str| Error::Format(format!("vocab.json: {what}"));
        let vocab = || -> Result<Vocab> {
            let tokens = value
                .get("tokens")
                .and_then(Json::as_array)
                .ok_or_else(|| bad("missing \"tokens\" array"))?
                .iter()
                .map(|t| t.as_str().map(str::to_string).ok_or_else(|| bad("token is not a string")))
                .collect::<Result<Vec<_>>>()?;
            Vocab::from_tokens(tokens).map_err(|_| bad("duplicate token"))
        };
        let merges = || -> Result<Vec<((usize, usize), usize)>> {
            value
                .get("merges")
                .and_then(Json::as_array)
                .ok_or_else(|| bad("missing \"merges\" array"))?
                .iter()
                .map(|m| match m.as_array().map(|a| a.iter().map(Json::as_usize).collect::<Vec<_>>()) {
                    Some(ids) if ids.len() == 3 && ids.iter().all(Option::is_some) => {
                        Ok(((ids[0].unwrap(), ids[1].unwrap()), ids[2].unwrap()))
                    }
                    _ => Err(bad("merge must be [left, right, id]")),
                })
                .collect()
        };
        let pre = || -> Result<Pretokenizer> {
            match value.get("pretokenizer") {
                None => Ok(Pretokenizer::Space),
                Some(p) => Pretokenizer::from_name(p.as_str().ok_or_else(|| bad("\"pretokenizer\" is not a string"))?).map_err(|_| bad("unknown pretokenizer")),
            }
        };
        let case = || -> Result<Case> {
            match value.get("case") {
                None => Ok(Case::Keep),
                Some(c) => Case::from_name(c.as_str().ok_or_else(|| bad("\"case\" is not a string"))?).map_err(|_| bad("unknown case mode")),
            }
        };
        let config = |e: Error| match e {
            Error::Config(m) => bad(&m),
            e => e,
        };
        match value.get("type").and_then(Json::as_str) {
            Some("char") => Ok(Self::Char(CharTokenizer::from_vocab(vocab()?)?)),
            Some("bpe") => Ok(Self::Bpe(BpeTokenizer::from_parts(vocab()?, merges()?)?.with_pretokenizer(pre()?))),
            Some("byte_bpe") => Ok(Self::ByteBpe(ByteBpeTokenizer::from_merges(merges()?)?.with_pretokenizer(pre()?).with_case(case()?).map_err(config)?)),
            Some("unigram") => {
                let learned = value
                    .get("tokens")
                    .and_then(Json::as_array)
                    .ok_or_else(|| bad("missing \"tokens\" array"))?
                    .iter()
                    .map(|t| {
                        t.as_array()
                            .and_then(|a| a.iter().map(|b| b.as_usize().and_then(|b| u8::try_from(b).ok())).collect::<Option<Vec<u8>>>())
                            .ok_or_else(|| bad("a unigram token must be an array of bytes"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let scores = value
                    .get("scores")
                    .and_then(Json::as_array)
                    .ok_or_else(|| bad("missing \"scores\" array"))?
                    .iter()
                    .map(|x| x.as_f64().ok_or_else(|| bad("a score is not a number")))
                    .collect::<Result<Vec<_>>>()?;
                let phrases = match value.get("phrases") {
                    None => vec![],
                    Some(p) => p.as_array().and_then(|a| a.iter().map(Json::as_usize).collect::<Option<Vec<_>>>()).ok_or_else(|| bad("\"phrases\" must be an array of ids"))?,
                };
                let t = UnigramTokenizer::from_parts(learned, scores, pre()?, case()?).and_then(|t| t.with_phrases(&phrases)).map_err(|e| match e {
                    Error::Format(m) => bad(&m),
                    e => config(e),
                })?;
                Ok(Self::Unigram(t))
            }
            Some("chat") if outer => {
                let base = value.get("base").ok_or_else(|| bad("missing \"base\" tokenizer"))?;
                Ok(Self::Chat(Box::new(Self::from_value(base, false)?)))
            }
            Some("special") if outer => {
                let base = value.get("base").ok_or_else(|| bad("missing \"base\" tokenizer"))?;
                let names = value.get("tokens").and_then(Json::as_array).ok_or_else(|| bad("missing \"tokens\" array"))?;
                if !names.iter().map(Json::as_str).eq(special::SPECIAL_TOKENS.iter().map(|t| Some(*t))) {
                    return Err(bad("unknown special tokens"));
                }
                Ok(Self::Special(Box::new(Self::from_value(base, false)?)))
            }
            other => Err(bad(&format!("unknown tokenizer type {other:?}"))),
        }
    }
}

impl Tokenizer for AnyTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        match self {
            Self::Char(t) => t.encode(text),
            Self::Bpe(t) => t.encode(text),
            Self::ByteBpe(t) => t.encode(text),
            Self::Unigram(t) => t.encode(text),
            Self::Chat(base) | Self::Special(base) => base.encode(text),
        }
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        match self {
            Self::Char(t) => t.decode(ids),
            Self::Bpe(t) => t.decode(ids),
            Self::ByteBpe(t) => t.decode(ids),
            Self::Unigram(t) => t.decode(ids),
            Self::Chat(_) | Self::Special(_) => Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned()),
        }
    }

    fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        match self {
            Self::Char(t) => t.decode_bytes(ids),
            Self::Bpe(t) => t.decode_bytes(ids),
            Self::ByteBpe(t) => t.decode_bytes(ids),
            Self::Unigram(t) => t.decode_bytes(ids),
            Self::Chat(base) => Self::decode_named(base, &CHAT_TOKENS, ids),
            Self::Special(base) => Self::decode_named(base, &special::SPECIAL_TOKENS, ids),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Char(t) => t.vocab_size(),
            Self::Bpe(t) => t.vocab_size(),
            Self::ByteBpe(t) => t.vocab_size(),
            Self::Unigram(t) => t.vocab_size(),
            Self::Chat(base) => base.vocab_size() + CHAT_TOKENS.len(),
            Self::Special(base) => base.vocab_size() + special::SPECIAL_TOKENS.len(),
        }
    }

    fn document_start(&self) -> Option<usize> {
        self.special_id("<|doc|>")
    }

    fn joins_words(&self) -> bool {
        match self.base() {
            Self::Unigram(t) => t.joins_words(),
            _ => false,
        }
    }
}
