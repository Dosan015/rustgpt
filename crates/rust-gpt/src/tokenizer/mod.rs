//! Text ↔ token ids.

mod bpe;
mod byte_bpe;
pub mod case;
mod char;
mod parallel;
mod pretokenize;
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
}

impl AnyTokenizer {
    /// Serialises as `{"type":"char","tokens":[…]}`,
    /// `{"type":"bpe","tokens":[…],"merges":[[a,b,id],…]}` or
    /// `{"type":"byte_bpe","merges":[[a,b,id],…]}` (byte tokens are implicit) or
    /// `{"type":"unigram","tokens":[[byte,…],…],"scores":[…]}` (tokens from id 256, scores of
    /// all ids). Tokenizers add `"pretokenizer":"words"` unless they use
    /// [`Pretokenizer::Space`] and `"case":"marker"` unless [`Case::Keep`], so older files
    /// are unchanged.
    pub fn to_json(&self) -> String {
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
        let value = match self {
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
                ]
                .concat(),
            ),
        };
        value.to_string()
    }

    /// Parses the format written by [`AnyTokenizer::to_json`].
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or an unexpected structure.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |what: &str| Error::Format(format!("vocab.json: {what}"));
        let value = json::parse(text).map_err(|e| bad(&e))?;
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
                let t = UnigramTokenizer::from_parts(learned, scores, pre()?, case()?).map_err(|e| match e {
                    Error::Format(m) => bad(&m),
                    e => config(e),
                })?;
                Ok(Self::Unigram(t))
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
        }
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        match self {
            Self::Char(t) => t.decode(ids),
            Self::Bpe(t) => t.decode(ids),
            Self::ByteBpe(t) => t.decode(ids),
            Self::Unigram(t) => t.decode(ids),
        }
    }

    fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        match self {
            Self::Char(t) => t.decode_bytes(ids),
            Self::Bpe(t) => t.decode_bytes(ids),
            Self::ByteBpe(t) => t.decode_bytes(ids),
            Self::Unigram(t) => t.decode_bytes(ids),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Char(t) => t.vocab_size(),
            Self::Bpe(t) => t.vocab_size(),
            Self::ByteBpe(t) => t.vocab_size(),
            Self::Unigram(t) => t.vocab_size(),
        }
    }
}
