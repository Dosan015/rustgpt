//! Hugging Face `tokenizer.json` tokenizers: byte-level BPE with the Qwen, Llama 3 or
//! Qwen3.5 pre-tokenizer, and SentencePiece BPE as Hugging Face converts it (Llama 2 and
//! llama2.c's models, [`Tokenizer::is_sentencepiece`]).
//!
//! Encoding follows the Hugging Face pipeline:
//! 1. added tokens matched on the raw text (`<|im_start|>`, …: `normalized: false`) are
//!    cut out first;
//! 2. each remaining piece is NFC-normalised (if the file asks for it), and added tokens
//!    matched on normalised text (`normalized: true`, such as the 16 000 Kazakh words of
//!    Qwen3.5-Kazakh) are cut out of it, anywhere, even inside a word, as Hugging Face does;
//! 3. the rest is pre-tokenized ([`pretokenize::split_with`]);
//! 4. each piece's UTF-8 bytes become byte-level symbols ([`byte_level`]) and are merged
//!    by BPE in rank order.
//!
//! Both cuts take the leftmost match, and the longest one at that position.
//!
//! SentencePiece files differ in steps 2–4: the normaliser writes every space as `▁` and
//! puts one `▁` in front of each piece, there is no pre-tokenizer (the whole piece is one
//! BPE word), the symbols are characters, and a character outside the vocabulary falls back
//! to its UTF-8 bytes as `<0xXX>` tokens. Decoding turns `▁` back into spaces, joins byte
//! tokens (an invalid UTF-8 run becomes one U+FFFD per byte, as Hugging Face's
//! `ByteFallback` decoder does) and strips one leading space.
//!
//! Only the configurations Qwen2/Qwen3, Llama 3, Qwen3.5 and Llama 2 use are accepted; anything
//! else (a different pre-tokenizer pattern, byte fallback without the SentencePiece
//! normaliser, a post-processor that does more than put one token first, …) is rejected
//! with [`Error::Config`] instead of being tokenized differently.
//!
//! [`Tokenizer::encode`] never adds that first token (Llama 3's `<|begin_of_text|>`), like
//! `add_special_tokens = False`; [`Tokenizer::encode_document`] does.

pub mod byte_level;
mod bpe;
pub mod chat;
pub mod pretokenize;

use std::collections::HashMap;
use std::path::Path;

use rust_gpt::dataset::json::{self, Json};

use crate::unicode::nfc;
use crate::{Error, Result};
use bpe::Merges;
use pretokenize::Pattern;

/// A token added on top of the BPE vocabulary, matched literally in the input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    /// Token id.
    pub id: u32,
    /// Literal text.
    pub content: String,
    /// Whether it is a control token (dropped by `decode(…, skip_special = true)`).
    pub special: bool,
    /// Whether it is matched on normalised text: an ordinary word added to the vocabulary,
    /// not a control token.
    pub normalized: bool,
}

/// Whether [`Tokenizer::encode`] recognises control tokens in the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddedTokens {
    /// `<|im_start|>` in the text becomes that token (for prompts built by the program).
    Recognise,
    /// Control tokens are encoded as ordinary text (for untrusted user input): only added
    /// tokens that are vocabulary words (`normalized` and not `special`) are recognised.
    AsText,
}

/// How text becomes BPE symbols, and token strings bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scheme {
    /// GPT-2's byte-level alphabet after this pre-tokenizer.
    ByteLevel(Pattern),
    /// SentencePiece: `▁` for spaces, characters with `<0xXX>` byte fallback.
    SentencePiece,
}

/// The SentencePiece word boundary, `▁` (U+2581).
const SPACE_MARK: char = '\u{2581}';

/// The byte of a `<0xXX>` byte-fallback token, recognised as Hugging Face's decoder does.
fn byte_token(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

/// A trie node: the sorted outgoing bytes and their nodes, and the token ending here.
type TrieNode = (Vec<(u8, u32)>, Option<u32>);

/// A byte trie over added tokens, for leftmost-longest matching.
#[derive(Debug, Clone, Default)]
struct Trie {
    nodes: Vec<TrieNode>,
}

impl Trie {
    /// A trie of `(index, content)` pairs.
    fn new<'a>(tokens: impl Iterator<Item = (usize, &'a str)>) -> Self {
        let mut nodes: Vec<TrieNode> = vec![(Vec::new(), None)];
        for (index, content) in tokens {
            let mut node = 0usize;
            for &b in content.as_bytes() {
                node = match nodes[node].0.binary_search_by_key(&b, |e| e.0) {
                    Ok(k) => nodes[node].0[k].1 as usize,
                    Err(k) => {
                        let next = nodes.len();
                        nodes[node].0.insert(k, (b, next as u32));
                        nodes.push((Vec::new(), None));
                        next
                    }
                };
            }
            nodes[node].1 = Some(index as u32);
        }
        Self { nodes }
    }

    /// The leftmost token in `text` that `allow` accepts, the longest one at that
    /// position: `(byte position, byte length, index)`.
    fn find(&self, text: &str, allow: impl Fn(usize) -> bool) -> Option<(usize, usize, usize)> {
        if self.nodes[0].0.is_empty() {
            return None;
        }
        let bytes = text.as_bytes();
        for (start, _) in text.char_indices() {
            let (mut node, mut best) = (0usize, None);
            for (k, b) in bytes[start..].iter().enumerate() {
                let Ok(e) = self.nodes[node].0.binary_search_by_key(b, |e| e.0) else { break };
                node = self.nodes[node].0[e].1 as usize;
                if let Some(index) = self.nodes[node].1.filter(|&i| allow(i as usize)) {
                    best = Some((k + 1, index as usize));
                }
            }
            if let Some((len, index)) = best {
                return Some((start, len, index));
            }
        }
        None
    }
}

/// A byte-level BPE tokenizer loaded from `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Byte-level token string → id (BPE vocabulary only).
    vocab: HashMap<String, u32>,
    /// id → the bytes it stands for.
    bytes: Vec<Vec<u8>>,
    /// id → whether it is a special added token.
    special: Vec<bool>,
    merges: Merges,
    /// Id of each single-byte symbol.
    byte_ids: [u32; 256],
    /// The byte-level character of each byte.
    byte_chars: [char; 256],
    /// Added tokens, longest content first.
    added: Vec<AddedToken>,
    /// Indices into `added` of the tokens matched on raw text.
    raw_trie: Trie,
    /// Indices into `added` of the tokens matched on normalised text.
    normalized_trie: Trie,
    nfc: bool,
    ignore_merges: bool,
    scheme: Scheme,
    /// The token the post-processor puts before every text.
    bos: Option<u32>,
}

fn unsupported(what: String) -> Error {
    Error::Config(format!("unsupported tokenizer: {what}"))
}

fn malformed(what: String) -> Error {
    Error::Format(format!("tokenizer.json: {what}"))
}

/// `value` is absent, `null`, `false`, or the empty string.
fn is_unset(value: Option<&Json>) -> bool {
    matches!(value, None | Some(Json::Null) | Some(Json::Bool(false))) || value.and_then(Json::as_str) == Some("")
}

fn type_of(value: &Json) -> Option<&str> {
    value.get("type").and_then(Json::as_str)
}

impl Tokenizer {
    /// Reads a tokenizer from a `tokenizer.json` file.
    ///
    /// # Errors
    /// [`Error::Io`] if the file cannot be read; otherwise as [`Tokenizer::from_json`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// Reads the tokenizer from wherever a model keeps it: a `tokenizer.json` file, a
    /// model directory holding one, or an `.rglm` file that stores it as metadata.
    ///
    /// # Errors
    /// [`Error::Config`] if `path` is none of these; otherwise as [`Tokenizer::from_json`]
    /// and [`Rglm::open`](crate::rglm::Rglm::open).
    pub fn from_model_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::from_file(path.join("tokenizer.json"));
        }
        if crate::rglm::is_rglm(path) {
            let model = crate::rglm::Rglm::open(path)?;
            let json = model
                .meta("tokenizer.json")
                .ok_or_else(|| Error::Config(format!("{} does not contain tokenizer.json", path.display())))?;
            return Self::from_json(json);
        }
        Self::from_file(path)
    }

    /// Parses the contents of a `tokenizer.json`.
    ///
    /// # Errors
    /// * [`Error::Format`] for invalid JSON, missing or mistyped fields, repeated or
    ///   inconsistent ids, ids that do not cover `0..len` exactly, vocabulary entries
    ///   outside the byte-level alphabet, a missing single-byte token, or a merge whose
    ///   parts or result are not in the vocabulary.
    /// * [`Error::Config`] for a configuration this crate does not implement.
    pub fn from_json(text: &str) -> Result<Self> {
        let root = json::parse(text).map_err(|e| malformed(format!("not valid JSON: {e}")))?;
        let (nfc, sentencepiece) = match root.get("normalizer") {
            None | Some(Json::Null) => (false, false),
            Some(n) if type_of(n) == Some("NFC") => (true, false),
            Some(n) if is_sentencepiece_normalizer(n) => (false, true),
            Some(n) => return Err(unsupported(format!("normalizer {n}"))),
        };
        let scheme = if sentencepiece {
            if !matches!(root.get("pre_tokenizer"), None | Some(Json::Null)) {
                return Err(unsupported(format!("pre_tokenizer {} with the SentencePiece normalizer", root.get("pre_tokenizer").expect("set"))));
            }
            Scheme::SentencePiece
        } else {
            Scheme::ByteLevel(check_pre_tokenizer(root.get("pre_tokenizer"))?)
        };
        let decoder_ok = match root.get("decoder") {
            Some(d) if sentencepiece => is_sentencepiece_decoder(d),
            Some(d) => type_of(d) == Some("ByteLevel"),
            None => false,
        };
        if !decoder_ok {
            return Err(unsupported(format!("decoder {}", root.get("decoder").map_or("null".into(), Json::to_string))));
        }
        let bos_name = post_processor_prefix(root.get("post_processor"))?;
        let model = root.get("model").ok_or_else(|| malformed("missing \"model\"".into()))?;
        if type_of(model) != Some("BPE") {
            return Err(unsupported(format!("model type {:?}", type_of(model))));
        }
        // SentencePiece needs byte fallback; its unknown token is never produced then (every
        // byte has a token) and only has to exist.
        let unset_keys: &[&str] = if sentencepiece {
            &["dropout", "continuing_subword_prefix", "end_of_word_suffix", "ignore_merges"]
        } else {
            &["dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "byte_fallback"]
        };
        for key in unset_keys {
            if !is_unset(model.get(key)) {
                return Err(unsupported(format!("model.{key} = {}", model.get(key).expect("set"))));
            }
        }
        if sentencepiece && !matches!(model.get("byte_fallback"), Some(Json::Bool(true))) {
            return Err(unsupported("the SentencePiece normalizer without model.byte_fallback".into()));
        }
        let ignore_merges = matches!(model.get("ignore_merges"), Some(Json::Bool(true)));

        let Some(Json::Object(entries)) = model.get("vocab") else {
            return Err(malformed("model.vocab is not an object".into()));
        };
        let mut vocab = HashMap::with_capacity(entries.len());
        let mut by_id: HashMap<u32, String> = HashMap::with_capacity(entries.len());
        for (token, id) in entries {
            let id = id.as_usize().and_then(|i| u32::try_from(i).ok()).ok_or_else(|| malformed(format!("id of {token:?} is not a valid id")))?;
            if vocab.insert(token.clone(), id).is_some() {
                return Err(malformed(format!("token {token:?} appears twice")));
            }
            if by_id.insert(id, token.clone()).is_some() {
                return Err(malformed(format!("id {id} is used twice")));
            }
        }
        let mut added = Vec::new();
        for item in root.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
            let id = item.get("id").and_then(Json::as_usize).and_then(|i| u32::try_from(i).ok());
            let content = item.get("content").and_then(Json::as_str);
            let (Some(id), Some(content)) = (id, content) else {
                return Err(malformed(format!("added token {item} needs an id and a content")));
            };
            if content.is_empty() {
                return Err(malformed(format!("added token {id} is empty")));
            }
            for flag in ["single_word", "lstrip", "rstrip"] {
                if matches!(item.get(flag), Some(Json::Bool(true))) {
                    return Err(unsupported(format!("added token {content:?} with {flag} = true")));
                }
            }
            match by_id.get(&id) {
                Some(existing) if *existing != content => {
                    return Err(malformed(format!("id {id} is both {existing:?} and added token {content:?}")));
                }
                Some(_) => {}
                None => {
                    by_id.insert(id, content.to_string());
                }
            }
            if added.iter().any(|a: &AddedToken| a.content == content) {
                return Err(malformed(format!("added token {content:?} appears twice")));
            }
            let special = matches!(item.get("special"), Some(Json::Bool(true)));
            let normalized = matches!(item.get("normalized"), Some(Json::Bool(true)));
            // Hugging Face matches these on normalised text, so it normalises them too.
            if normalized && nfc && crate::unicode::nfc(content) != content {
                return Err(unsupported(format!("added token {content:?} is not in NFC")));
            }
            added.push(AddedToken { id, content: content.to_string(), special, normalized });
        }
        let len = by_id.len();
        if (0..len as u32).any(|id| !by_id.contains_key(&id)) {
            return Err(malformed(format!("the {len} ids are not exactly 0..{len}")));
        }

        // id → bytes: BPE tokens through the byte-level alphabet (SentencePiece: `▁` is a
        // space, `<0xXX>` one byte), added tokens as UTF-8.
        let inverse = byte_level::char_to_byte();
        let mut bytes = vec![Vec::new(); len];
        let mut special = vec![false; len];
        for (token, &id) in &vocab {
            bytes[id as usize] = if sentencepiece {
                byte_token(token).map_or_else(|| token.replace(SPACE_MARK, " ").into_bytes(), |b| vec![b])
            } else {
                let decoded: Option<Vec<u8>> = token.chars().map(|c| inverse.get(c as usize).copied().flatten()).collect();
                decoded.ok_or_else(|| malformed(format!("token {token:?} is not in the byte-level alphabet")))?
            };
        }
        if let Some(unk) = model.get("unk_token").filter(|u| !is_unset(Some(u))) {
            match unk.as_str() {
                Some(name) if vocab.contains_key(name) => {}
                _ => return Err(malformed(format!("model.unk_token {unk} is not in the vocabulary"))),
            }
        }
        for a in &added {
            bytes[a.id as usize] = a.content.as_bytes().to_vec();
            special[a.id as usize] = a.special;
        }
        let mut byte_ids = [0u32; 256];
        for (b, c) in byte_level::byte_to_char().into_iter().enumerate() {
            let name = if sentencepiece { format!("<0x{b:02X}>") } else { c.to_string() };
            byte_ids[b] = *vocab.get(&name).ok_or_else(|| malformed(format!("no token for byte {b:#04x} ({name:?})")))?;
        }

        let raw = model.get("merges").and_then(Json::as_array).ok_or_else(|| malformed("model.merges is not an array".into()))?;
        let mut merges = Merges::with_capacity(raw.len());
        for (rank, m) in raw.iter().enumerate() {
            let (a, b) = match m {
                Json::String(s) => s.split_once(' ').ok_or_else(|| malformed(format!("merge {s:?} is not \"a b\"")))?,
                Json::Array(parts) => match parts.as_slice() {
                    [Json::String(a), Json::String(b)] => (a.as_str(), b.as_str()),
                    _ => return Err(malformed(format!("merge {m} is not a pair of strings"))),
                },
                _ => return Err(malformed(format!("merge {m} is not a string or a pair"))),
            };
            let id = |t: &str| vocab.get(t).copied().ok_or_else(|| malformed(format!("merge {a:?} {b:?}: {t:?} is not in the vocabulary")));
            let (ia, ib, merged) = (id(a)?, id(b)?, id(&format!("{a}{b}"))?);
            if merges.insert((ia, ib), (rank as u32, merged)).is_some() {
                return Err(malformed(format!("merge {a:?} {b:?} appears twice")));
            }
        }
        let bos = match bos_name {
            None => None,
            Some((name, id)) => match added.iter().find(|a| a.content == name) {
                Some(a) if a.id == id => Some(id),
                _ => return Err(malformed(format!("post_processor: {name:?} is not added token {id}"))),
            },
        };
        added.sort_by(|x, y| y.content.len().cmp(&x.content.len()).then(x.id.cmp(&y.id)));
        let byte_chars = byte_level::byte_to_char();
        let trie = |normalized: bool| Trie::new(added.iter().enumerate().filter(|(_, a)| a.normalized == normalized).map(|(i, a)| (i, a.content.as_str())));
        let (raw_trie, normalized_trie) = (trie(false), trie(true));
        Ok(Self { vocab, bytes, special, merges, byte_ids, byte_chars, added, raw_trie, normalized_trie, nfc, ignore_merges, scheme, bos })
    }

    /// Number of token ids (`0..len`).
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether there are no tokens (never true for a loaded tokenizer).
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Whether this is a SentencePiece tokenizer (Llama 2): see the [module](self) notes.
    pub fn is_sentencepiece(&self) -> bool {
        self.scheme == Scheme::SentencePiece
    }

    /// The token put before every text by Hugging Face's `tokenizer(text)` (Llama 3's
    /// `<|begin_of_text|>`), if any.
    pub fn bos_token(&self) -> Option<u32> {
        self.bos
    }

    /// Encodes a whole document as Hugging Face's `tokenizer(text)` does: the
    /// [`bos_token`](Self::bos_token) if there is one, then `text` with control tokens as
    /// plain text ([`AddedTokens::AsText`]).
    pub fn encode_document(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = self.bos.into_iter().collect();
        self.encode_piece(text, AddedTokens::AsText, &mut ids);
        ids
    }

    /// The added tokens, longest content first.
    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added
    }

    /// The id of an added token, e.g. `"<|im_end|>"`.
    pub fn added_token_id(&self, content: &str) -> Option<u32> {
        self.added.iter().find(|a| a.content == content).map(|a| a.id)
    }

    /// The bytes token `id` stands for (not necessarily valid UTF-8 on its own).
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).map(Vec::as_slice)
    }

    /// Whether `id` is a special added token.
    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// Encodes `text` to token ids.
    pub fn encode(&self, text: &str, added: AddedTokens) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        if added == AddedTokens::Recognise {
            while let Some((pos, len, index)) = self.raw_trie.find(rest, |_| true) {
                self.encode_piece(&rest[..pos], added, &mut ids);
                ids.push(self.added[index].id);
                rest = &rest[pos + len..];
            }
        }
        self.encode_piece(rest, added, &mut ids);
        ids
    }

    /// A piece without raw-matched added tokens: normalised, then split at the added
    /// tokens matched on normalised text.
    fn encode_piece(&self, text: &str, added: AddedTokens, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let normalized = match self.scheme {
            Scheme::SentencePiece => std::borrow::Cow::Owned(format!("{SPACE_MARK}{}", text.replace(' ', "\u{2581}"))),
            Scheme::ByteLevel(_) if self.nfc => nfc(text),
            Scheme::ByteLevel(_) => std::borrow::Cow::Borrowed(text),
        };
        let allow = |i: usize| added == AddedTokens::Recognise || !self.added[i].special;
        let mut rest: &str = &normalized;
        while let Some((pos, len, index)) = self.normalized_trie.find(rest, allow) {
            self.encode_normalized(&rest[..pos], ids);
            ids.push(self.added[index].id);
            rest = &rest[pos + len..];
        }
        self.encode_normalized(rest, ids);
    }

    /// Pre-tokenizes and merges already normalised text.
    fn encode_normalized(&self, text: &str, ids: &mut Vec<u32>) {
        let mut symbols = Vec::new();
        let pattern = match self.scheme {
            Scheme::ByteLevel(pattern) => pattern,
            Scheme::SentencePiece => {
                // One word: characters, or their bytes when the vocabulary lacks them.
                let mut buf = [0u8; 4];
                for c in text.chars() {
                    let s = c.encode_utf8(&mut buf);
                    match self.vocab.get(s as &str) {
                        Some(&id) => symbols.push(id),
                        None => symbols.extend(s.bytes().map(|b| self.byte_ids[b as usize])),
                    }
                }
                bpe::merge(&mut symbols, &self.merges);
                ids.extend_from_slice(&symbols);
                return;
            }
        };
        for piece in pretokenize::split_with(text, pattern) {
            if self.ignore_merges {
                let chars: String = piece.bytes().map(|b| self.byte_chars[b as usize]).collect();
                if let Some(&id) = self.vocab.get(&chars) {
                    ids.push(id);
                    continue;
                }
            }
            symbols.clear();
            symbols.extend(piece.bytes().map(|b| self.byte_ids[b as usize]));
            bpe::merge(&mut symbols, &self.merges);
            ids.extend_from_slice(&symbols);
        }
    }

    /// Decodes ids to text. Byte sequences that are not valid UTF-8 become U+FFFD
    /// (SentencePiece: one per byte token of an invalid run, and one leading space is
    /// stripped, as Hugging Face's decoder does).
    ///
    /// # Errors
    /// [`Error::Config`] for an id outside `0..len`.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let mut out = Vec::new();
        let mut run = Vec::new(); // SentencePiece: pending byte tokens
        let flush = |run: &mut Vec<u8>, out: &mut Vec<u8>| {
            match std::str::from_utf8(run) {
                Ok(s) => out.extend_from_slice(s.as_bytes()),
                Err(_) => out.extend("\u{FFFD}".repeat(run.len()).bytes()),
            }
            run.clear();
        };
        for &id in ids {
            let b = self.token_bytes(id).ok_or_else(|| Error::Config(format!("token id {id} is outside the vocabulary ({})", self.len())))?;
            if skip_special && self.is_special(id) {
                continue;
            }
            if self.scheme == Scheme::SentencePiece {
                if b.len() == 1 && self.byte_ids[b[0] as usize] == id {
                    run.push(b[0]);
                    continue;
                }
                flush(&mut run, &mut out);
            }
            out.extend_from_slice(b);
        }
        if self.scheme == Scheme::SentencePiece {
            flush(&mut run, &mut out);
            if out.first() == Some(&b' ') {
                out.remove(0);
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}

/// Whether `n` is Llama 2's normalizer: `Sequence[Prepend("▁"), Replace(" " → "▁")]`.
fn is_sentencepiece_normalizer(n: &Json) -> bool {
    let mark = SPACE_MARK.to_string();
    let Some([prepend, replace]) = n.get("normalizers").and_then(Json::as_array).filter(|_| type_of(n) == Some("Sequence")) else {
        return false;
    };
    type_of(prepend) == Some("Prepend")
        && prepend.get("prepend").and_then(Json::as_str) == Some(&mark)
        && type_of(replace) == Some("Replace")
        && replace.get("pattern").and_then(|p| p.get("String")).and_then(Json::as_str) == Some(" ")
        && replace.get("content").and_then(Json::as_str) == Some(&mark)
}

/// Whether `d` is Llama 2's decoder: `Sequence[Replace("▁" → " "), ByteFallback, Fuse,
/// Strip(" ", 1, 0)]`.
fn is_sentencepiece_decoder(d: &Json) -> bool {
    let mark = SPACE_MARK.to_string();
    let Some([replace, fallback, fuse, strip]) = d.get("decoders").and_then(Json::as_array).filter(|_| type_of(d) == Some("Sequence")) else {
        return false;
    };
    type_of(replace) == Some("Replace")
        && replace.get("pattern").and_then(|p| p.get("String")).and_then(Json::as_str) == Some(&mark)
        && replace.get("content").and_then(Json::as_str) == Some(" ")
        && type_of(fallback) == Some("ByteFallback")
        && type_of(fuse) == Some("Fuse")
        && type_of(strip) == Some("Strip")
        && strip.get("content").and_then(Json::as_str) == Some(" ")
        && strip.get("start").and_then(Json::as_usize) == Some(1)
        && strip.get("stop").and_then(Json::as_usize) == Some(0)
}

/// Accepts exactly the Qwen or Llama 3 pre-tokenizer: the split pattern, then byte-level
/// mapping.
fn check_pre_tokenizer(value: Option<&Json>) -> Result<Pattern> {
    let describe = || value.map_or("null".to_string(), Json::to_string);
    let steps = value.filter(|v| type_of(v) == Some("Sequence")).and_then(|v| v.get("pretokenizers")).and_then(Json::as_array);
    let Some([split, byte_level]) = steps else {
        return Err(unsupported(format!("pre_tokenizer {}", describe())));
    };
    let pattern = split.get("pattern").and_then(|p| p.get("Regex")).and_then(Json::as_str).and_then(Pattern::from_regex);
    let split_ok = type_of(split) == Some("Split")
        && split.get("behavior").and_then(Json::as_str) == Some("Isolated")
        && is_unset(split.get("invert"));
    let byte_ok = type_of(byte_level) == Some("ByteLevel") && is_unset(byte_level.get("add_prefix_space")) && is_unset(byte_level.get("use_regex"));
    match pattern {
        Some(p) if split_ok && byte_ok => Ok(p),
        _ => Err(unsupported(format!("pre_tokenizer {}", describe()))),
    }
}

/// Accepts a post-processor that changes no token or puts one special token first (Llama
/// 3: `Sequence[ByteLevel, TemplateProcessing]`); returns that token's name and id. The
/// `ByteLevel` post-processor only adjusts offsets, and pair templates are never used.
fn post_processor_prefix(value: Option<&Json>) -> Result<Option<(String, u32)>> {
    let bad = || unsupported(format!("post_processor {}", value.map_or("null".to_string(), Json::to_string)));
    let steps: Vec<&Json> = match value {
        None | Some(Json::Null) => return Ok(None),
        Some(p) if type_of(p) == Some("Sequence") => p.get("processors").and_then(Json::as_array).ok_or_else(bad)?.iter().collect(),
        Some(p) => vec![p],
    };
    let mut prefix = None;
    for step in steps {
        match type_of(step) {
            Some("ByteLevel") => {}
            Some("TemplateProcessing") if prefix.is_none() => {
                let single = step.get("single").and_then(Json::as_array).ok_or_else(bad)?;
                let is_sequence_a = |item: &Json| item.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str) == Some("A");
                let name = match single {
                    [only] if is_sequence_a(only) => continue,
                    [first, second] if is_sequence_a(second) => first.get("SpecialToken").and_then(|t| t.get("id")).and_then(Json::as_str).ok_or_else(bad)?,
                    _ => return Err(bad()),
                };
                let ids = step.get("special_tokens").and_then(|t| t.get(name)).and_then(|t| t.get("ids")).and_then(Json::as_array).ok_or_else(bad)?;
                let [id] = ids else { return Err(bad()) };
                let id = id.as_usize().and_then(|i| u32::try_from(i).ok()).ok_or_else(bad)?;
                prefix = Some((name.to_string(), id));
            }
            _ => return Err(bad()),
        }
    }
    Ok(prefix)
}
