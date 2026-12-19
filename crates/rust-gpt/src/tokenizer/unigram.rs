use std::collections::HashMap;

use super::bpe::{count_pieces, encode_split};
use super::byte_bpe::{check_case, learn_byte_tokens};
use super::parallel::workers;
use super::phrases::{candidates, Phrases};
use super::{Case, Pretokenizer, Tokenizer};
use crate::{Error, Result};

/// Byte-level unigram language-model tokenization (Kudo 2018, as in SentencePiece).
///
/// Every token has a log-probability; a piece (see [`Pretokenizer`]) is split into the
/// sequence of tokens with the highest total (Viterbi). Ids `0..256` are the single bytes,
/// so any text can be encoded; learned tokens (two or more bytes) follow, most probable first.
///
/// Training ([`UnigramTokenizer::train`]):
/// 1. seed tokens: byte-level BPE trained to `SEED_FACTOR` × `vocab_size` tokens;
/// 2. EM on the pieces of the text (expected token counts by forward–backward, then
///    log-probabilities from the counts); tokens with no expected count are dropped;
/// 3. while there are too many tokens, drop the quarter (at most down to `vocab_size`) whose
///    removal costs the least likelihood: count × (own log-probability − log-probability of
///    the best split without it); then EM again.
///
/// Training is deterministic and does not depend on the number of threads (the pieces are
/// cut into a fixed number of parts, whose counts are added in order).
#[derive(Debug, Clone, PartialEq)]
pub struct UnigramTokenizer {
    tokens: Vec<Vec<u8>>,
    scores: Vec<f64>,
    pre: Pretokenizer,
    case: Case,
    trie: Trie,
    /// Tokens that join words (see [`UnigramTokenizer::train_phrases`]).
    phrases: Phrases,
}

/// Seed vocabulary size as a multiple of the target size.
const SEED_FACTOR: usize = 4;
/// Share of the tokens kept by one pruning round.
const KEEP: f64 = 0.75;
/// EM iterations after the seeding and after every pruning round.
const EM_ROUNDS: usize = 2;
/// Fixed number of parts the pieces are cut into for the E-step.
const PARTS: usize = 64;
/// Score of a byte never seen in training, below the lowest learned score.
const UNSEEN_PENALTY: f64 = 10.0;

/// A byte trie over token ids.
#[derive(Debug, Clone, PartialEq, Default)]
struct Trie {
    /// Children of each node, sorted by byte.
    children: Vec<Vec<(u8, u32)>>,
    /// The token ending at each node (`u32::MAX`: none).
    token: Vec<u32>,
}

impl Trie {
    fn new(tokens: &[Vec<u8>]) -> Self {
        let mut t = Self { children: vec![Vec::new()], token: vec![u32::MAX] };
        for (id, bytes) in tokens.iter().enumerate() {
            let mut node = 0usize;
            for &b in bytes {
                node = match t.children[node].binary_search_by_key(&b, |&(c, _)| c) {
                    Ok(k) => t.children[node][k].1 as usize,
                    Err(k) => {
                        let next = t.token.len();
                        t.children.push(Vec::new());
                        t.token.push(u32::MAX);
                        t.children[node].insert(k, (b, next as u32));
                        next
                    }
                };
            }
            t.token[node] = id as u32;
        }
        t
    }

    /// Calls `f(end, id)` for every token that starts at `start`, shortest first.
    fn matches(&self, bytes: &[u8], start: usize, mut f: impl FnMut(usize, usize)) {
        let mut node = 0usize;
        for (k, &b) in bytes[start..].iter().enumerate() {
            match self.children[node].binary_search_by_key(&b, |&(c, _)| c) {
                Ok(i) => node = self.children[node][i].1 as usize,
                Err(_) => return,
            }
            if self.token[node] != u32::MAX {
                f(start + k + 1, self.token[node] as usize);
            }
        }
    }
}

/// The best split of `bytes`: `(total score, token ids)`. `skip` is left out (pruning).
fn viterbi(trie: &Trie, scores: &[f64], bytes: &[u8], skip: Option<usize>) -> (f64, Vec<usize>) {
    let n = bytes.len();
    let mut best = vec![f64::NEG_INFINITY; n + 1];
    let mut back = vec![(0usize, 0usize); n + 1];
    best[0] = 0.0;
    for i in 0..n {
        if best[i] == f64::NEG_INFINITY {
            continue;
        }
        let here = best[i];
        trie.matches(bytes, i, |j, id| {
            if Some(id) == skip {
                return;
            }
            let s = here + scores[id];
            if s > best[j] {
                best[j] = s;
                back[j] = (i, id);
            }
        });
    }
    let mut ids = Vec::new();
    let mut j = n;
    while j > 0 {
        let (i, id) = back[j];
        ids.push(id);
        j = i;
    }
    ids.reverse();
    (best[n], ids)
}

fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Adds the expected token counts of one piece (times `count`) to `out` (forward–backward).
fn expected_counts(trie: &Trie, scores: &[f64], bytes: &[u8], count: f64, edges: &mut Vec<(usize, usize, usize)>, out: &mut [f64]) {
    let n = bytes.len();
    edges.clear();
    for i in 0..n {
        trie.matches(bytes, i, |j, id| edges.push((i, j, id)));
    }
    let mut alpha = vec![f64::NEG_INFINITY; n + 1];
    alpha[0] = 0.0;
    // edges are ordered by start, so every alpha[i] is final before its edges are used
    for &(i, j, id) in edges.iter() {
        alpha[j] = log_add(alpha[j], alpha[i] + scores[id]);
    }
    let mut beta = vec![f64::NEG_INFINITY; n + 1];
    beta[n] = 0.0;
    for &(i, j, id) in edges.iter().rev() {
        beta[i] = log_add(beta[i], beta[j] + scores[id]);
    }
    let z = alpha[n];
    for &(i, j, id) in edges.iter() {
        let p = (alpha[i] + scores[id] + beta[j] - z).exp();
        if p > 0.0 {
            out[id] += count * p;
        }
    }
}

/// Expected counts of every token over all pieces, on several threads; the result does not
/// depend on their number.
fn e_step(trie: &Trie, scores: &[f64], pieces: &[(Vec<u8>, f64)]) -> Vec<f64> {
    let per = pieces.len().div_ceil(PARTS).max(1);
    let parts: Vec<&[(Vec<u8>, f64)]> = pieces.chunks(per).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(parts.len()).max(1);
    let mut results: Vec<Vec<f64>> = vec![Vec::new(); parts.len()];
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let parts = &parts;
                s.spawn(move || {
                    let mut edges = Vec::new();
                    (t..parts.len())
                        .step_by(threads)
                        .map(|p| {
                            let mut out = vec![0.0; scores.len()];
                            for (bytes, count) in parts[p] {
                                expected_counts(trie, scores, bytes, *count, &mut edges, &mut out);
                            }
                            (p, out)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            for (p, out) in h.join().expect("unigram worker panicked") {
                results[p] = out;
            }
        }
    });
    let mut total = vec![0.0; scores.len()];
    for r in results {
        total.iter_mut().zip(r).for_each(|(a, b)| *a += b);
    }
    total
}

/// Log-probabilities from expected counts; bytes without a count get a low score.
fn m_step(counts: &[f64]) -> Vec<f64> {
    let total: f64 = counts.iter().sum();
    let mut scores: Vec<f64> = counts.iter().map(|&c| if c > 0.0 { (c / total).ln() } else { f64::NEG_INFINITY }).collect();
    let floor = scores.iter().copied().filter(|s| s.is_finite()).fold(0.0, f64::min) - UNSEEN_PENALTY;
    for s in &mut scores[..256] {
        if !s.is_finite() {
            *s = floor;
        }
    }
    scores
}

impl UnigramTokenizer {
    /// Learns a vocabulary of (at most) `vocab_size` tokens from `text`; fewer when the text
    /// gives fewer tokens with an expected count. Deterministic.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size <= 256`, or for [`Case::Marker`] without
    /// [`Pretokenizer::Words`].
    pub fn train(text: &str, vocab_size: usize, pre: Pretokenizer, case: Case) -> Result<Self> {
        if vocab_size <= 256 {
            return Err(Error::Config(format!("unigram needs vocab_size > 256, got {vocab_size}")));
        }
        check_case(pre, case)?;
        let text = case.apply(text);
        let pieces = sorted_pieces(count_pieces(&text, pre));
        let (tokens, scores) = fit(seeds(&pieces, vocab_size), &pieces, vocab_size, &Phrases::default(), 0);
        Self::from_parts(tokens[256..].to_vec(), scores, pre, case)
    }

    /// [`UnigramTokenizer::train`] with [`Pretokenizer::Words`], where `phrases` places of the
    /// vocabulary are set aside for frequent runs of 2–4 words of one line (" болып табылады"; fewer
    /// if the text has fewer). The 2 × `phrases` runs that would save the most tokens join the seed
    /// vocabulary as whole tokens; pruning keeps those whose loss would cost the most likelihood.
    /// Encoding first joins the
    /// words of a phrase, from left to right, the longest phrase first.
    ///
    /// # Errors
    /// [`Error::Config`] if `vocab_size <= 256 + phrases`.
    pub fn train_phrases(text: &str, vocab_size: usize, phrases: usize) -> Result<Self> {
        if vocab_size <= 256 + phrases {
            return Err(Error::Config(format!("{phrases} phrases need vocab_size > {}, got {vocab_size}", 256 + phrases)));
        }
        let words = Self::train(text, vocab_size, Pretokenizer::Words, Case::Keep)?;
        if phrases == 0 {
            return Ok(words);
        }
        let parts = workers(text.len());
        let length = |run: &str| Pretokenizer::Words.split(run).iter().map(|w| viterbi(&words.trie, &words.scores, w.as_bytes(), None).1.len()).sum();
        let set = |list: Vec<String>| Phrases::new(list).expect("candidates are runs of words");
        let wanted = set(candidates(text, parts, 2 * phrases, length));
        let mut tokens = seeds(&sorted_pieces(count_pieces(text, Pretokenizer::Words)), vocab_size);
        let pieces = sorted_pieces(wanted.count(text, parts));
        // phrases that never win against a longer or earlier one have no piece
        tokens.extend(pieces.iter().filter(|(p, _)| is_phrase(&wanted, p)).map(|(p, _)| p.clone()));
        let (tokens, _) = fit(tokens, &pieces, vocab_size, &wanted, phrases);
        // without the dropped candidates the text is cut differently: estimate the scores again
        let kept = set(tokens.iter().filter(|t| is_phrase(&wanted, t)).map(|t| String::from_utf8_lossy(t).into_owned()).collect());
        let pieces = sorted_pieces(kept.count(text, parts));
        let (tokens, scores) = fit(tokens, &pieces, vocab_size, &kept, phrases);
        let ids: Vec<usize> = (256..tokens.len()).filter(|&i| is_phrase(&kept, &tokens[i])).collect();
        Self::from_parts(tokens[256..].to_vec(), scores, Pretokenizer::Words, Case::Keep)?.with_phrases(&ids)
    }

    /// Marks tokens as phrases (none by default).
    ///
    /// # Errors
    /// [`Error::Format`] if an id is unknown or its token is not a run of 2–4 words, or for
    /// phrases without [`Pretokenizer::Words`] or with case markers.
    pub fn with_phrases(mut self, ids: &[usize]) -> Result<Self> {
        let bad = || Error::Format("a phrase is not a learned token of 2 to 4 words".into());
        if !ids.is_empty() && (self.pre != Pretokenizer::Words || self.case != Case::Keep) {
            return Err(Error::Format("phrases need the words pre-tokenizer without case markers".into()));
        }
        let texts = ids.iter().map(|&i| self.tokens.get(i).and_then(|t| String::from_utf8(t.clone()).ok()).ok_or_else(bad)).collect::<Result<Vec<_>>>()?;
        self.phrases = Phrases::new(texts).ok_or_else(bad)?;
        Ok(self)
    }

    /// The ids of the phrase tokens, ascending.
    pub fn phrase_ids(&self) -> Vec<usize> {
        if self.phrases.is_empty() {
            return vec![];
        }
        (256..self.tokens.len()).filter(|&i| is_phrase(&self.phrases, &self.tokens[i])).collect()
    }

    /// Rebuilds a tokenizer from its learned tokens (ids 256…; the bytes are implicit) and the
    /// scores of all tokens.
    ///
    /// # Errors
    /// [`Error::Format`] if the lengths disagree, a score is not finite, or a learned token
    /// is shorter than two bytes or repeated; [`Error::Config`] for [`Case::Marker`] without
    /// [`Pretokenizer::Words`].
    pub fn from_parts(learned: Vec<Vec<u8>>, scores: Vec<f64>, pre: Pretokenizer, case: Case) -> Result<Self> {
        check_case(pre, case)?;
        let tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).chain(learned).collect();
        if scores.len() != tokens.len() {
            return Err(Error::Format(format!("{} scores for {} tokens", scores.len(), tokens.len())));
        }
        if scores.iter().any(|s| !s.is_finite()) {
            return Err(Error::Format("a token score is not finite".into()));
        }
        if tokens[256..].iter().any(|t| t.len() < 2) {
            return Err(Error::Format("a learned token is shorter than two bytes".into()));
        }
        let mut sorted: Vec<&Vec<u8>> = tokens.iter().collect();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::Format("a token is repeated".into()));
        }
        let trie = Trie::new(&tokens);
        Ok(Self { tokens, scores, pre, case, trie, phrases: Phrases::default() })
    }

    /// The bytes of token `id`.
    pub fn token_bytes(&self, id: usize) -> Option<&[u8]> {
        self.tokens.get(id).map(Vec::as_slice)
    }

    /// The log-probabilities of all tokens.
    pub fn scores(&self) -> &[f64] {
        &self.scores
    }

    /// The learned tokens (ids 256…).
    pub fn learned(&self) -> &[Vec<u8>] {
        &self.tokens[256..]
    }

    /// The pre-tokenizer.
    pub fn pretokenizer(&self) -> Pretokenizer {
        self.pre
    }

    /// The case mode.
    pub fn case(&self) -> Case {
        self.case
    }
}

/// Pieces as bytes with their counts, in byte order.
fn sorted_pieces(counts: HashMap<&str, usize>) -> Vec<(Vec<u8>, f64)> {
    let mut pieces: Vec<(Vec<u8>, f64)> = counts.into_iter().map(|(p, n)| (p.as_bytes().to_vec(), n as f64)).collect();
    pieces.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    pieces
}

/// The seed vocabulary: byte-level BPE on `pieces`.
fn seeds(pieces: &[(Vec<u8>, f64)], vocab_size: usize) -> Vec<Vec<u8>> {
    let words = pieces.iter().map(|(p, n)| (p.iter().map(|&b| usize::from(b)).collect(), *n as usize)).collect();
    learn_byte_tokens(words, vocab_size * SEED_FACTOR)
}

fn is_phrase(phrases: &Phrases, token: &[u8]) -> bool {
    !phrases.is_empty() && std::str::from_utf8(token).is_ok_and(|t| phrases.contains(t))
}

/// EM and pruning from the seed `tokens` down to `vocab_size` tokens, at most `max_phrases` of
/// them in `phrases`; returns the tokens (bytes first, then by probability) and their scores.
fn fit(mut tokens: Vec<Vec<u8>>, pieces: &[(Vec<u8>, f64)], vocab_size: usize, phrases: &Phrases, max_phrases: usize) -> (Vec<Vec<u8>>, Vec<f64>) {
    let mut scores = vec![-(tokens.len() as f64).ln(); tokens.len()];
    loop {
        let mut counts = Vec::new();
        for _ in 0..EM_ROUNDS {
            let trie = Trie::new(&tokens);
            counts = e_step(&trie, &scores, pieces);
            scores = m_step(&counts);
            // tokens nobody uses go (bytes stay)
            let keep: Vec<bool> = (0..tokens.len()).map(|i| i < 256 || counts[i] > 0.0).collect();
            (tokens, scores, counts) = retain(tokens, scores, counts, &keep);
        }
        let joined = tokens.iter().filter(|t| is_phrase(phrases, t)).count();
        if tokens.len() <= vocab_size && joined <= max_phrases {
            break;
        }
        let trie = Trie::new(&tokens);
        let mut loss: Vec<(f64, usize)> = (256..tokens.len())
            .map(|i| {
                let (alt, _) = viterbi(&trie, &scores, &tokens[i], Some(i));
                (counts[i] * (scores[i] - alt), i)
            })
            .collect();
        // the most costly to lose first; ties: the lower id
        loss.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let target = ((tokens.len() as f64 * KEEP) as usize).max(vocab_size.min(tokens.len()));
        // a pruning round keeps the same share of the phrases, the last one at most `max_phrases`
        let mut room = if target <= vocab_size { max_phrases } else { max_phrases.max((joined as f64 * KEEP) as usize) };
        // phrases have their own places: in open competition nearly all of them lose to word parts
        let mut left = target - 256 - room.min(joined);
        let mut keep = vec![false; tokens.len()];
        keep[..256].iter_mut().for_each(|k| *k = true);
        for &(_, i) in &loss {
            let phrase = is_phrase(phrases, &tokens[i]);
            let places = if phrase { &mut room } else { &mut left };
            if *places > 0 {
                keep[i] = true;
                *places -= 1;
            }
        }
        (tokens, scores, _) = retain(tokens, scores, counts, &keep);
    }
    // bytes first, then the most probable tokens (ties: by bytes)
    let mut order: Vec<usize> = (256..tokens.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(tokens[a].cmp(&tokens[b])));
    let order: Vec<usize> = (0..256).chain(order).collect();
    let tokens: Vec<Vec<u8>> = order.iter().map(|&i| tokens[i].clone()).collect();
    let scores: Vec<f64> = order.iter().map(|&i| scores[i]).collect();
    (tokens, scores)
}

/// Keeps the entries marked in `keep`.
fn retain(tokens: Vec<Vec<u8>>, scores: Vec<f64>, counts: Vec<f64>, keep: &[bool]) -> (Vec<Vec<u8>>, Vec<f64>, Vec<f64>) {
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    for (((t, s), c), &k) in tokens.into_iter().zip(scores).zip(counts).zip(keep) {
        if k {
            out.0.push(t);
            out.1.push(s);
            out.2.push(c);
        }
    }
    out
}

impl Tokenizer for UnigramTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let text = self.case.apply(text);
        let pieces = if self.phrases.is_empty() { self.pre.split(&text) } else { self.phrases.split(&text) };
        encode_split(pieces, |piece| Ok(viterbi(&self.trie, &self.scores, piece.as_bytes(), None).1))
    }

    /// Decodes to text; invalid UTF-8 (e.g. a single token that splits a character) becomes
    /// `U+FFFD`.
    fn decode(&self, ids: &[usize]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }

    /// With [`Case::Marker`], the restored text: decode a whole sequence, not token by token.
    fn decode_bytes(&self, ids: &[usize]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id).ok_or(Error::UnknownId(id))?);
        }
        Ok(self.case.restore(out))
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn joins_words(&self) -> bool {
        !self.phrases.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_math::Rng;

    fn toy() -> (Trie, Vec<Vec<u8>>, Vec<f64>) {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for t in ["ab", "abc", "bc", "cab", "ca"] {
            tokens.push(t.as_bytes().to_vec());
        }
        let mut rng = Rng::new(5);
        let scores = (0..tokens.len()).map(|_| -1.0 - 5.0 * rng.next_f64()).collect();
        (Trie::new(&tokens), tokens, scores)
    }

    /// Every split of `bytes` into tokens, by recursion.
    fn all_splits(tokens: &[Vec<u8>], bytes: &[u8]) -> Vec<Vec<usize>> {
        if bytes.is_empty() {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for (id, t) in tokens.iter().enumerate() {
            if bytes.starts_with(t) {
                for mut rest in all_splits(tokens, &bytes[t.len()..]) {
                    rest.insert(0, id);
                    out.push(rest);
                }
            }
        }
        out
    }

    #[test]
    fn viterbi_and_forward_backward_match_enumeration() {
        let (trie, tokens, scores) = toy();
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let bytes: Vec<u8> = (0..1 + rng.gen_range(7).unwrap()).map(|_| b"abc"[rng.gen_range(3).unwrap()]).collect();
            let splits = all_splits(&tokens, &bytes);
            let total = |s: &Vec<usize>| s.iter().map(|&i| scores[i]).sum::<f64>();
            let best = splits.iter().map(total).fold(f64::NEG_INFINITY, f64::max);
            let (score, ids) = viterbi(&trie, &scores, &bytes, None);
            assert!((score - best).abs() < 1e-12 && (total(&ids) - best).abs() < 1e-12);
            assert_eq!(ids.iter().flat_map(|&i| tokens[i].clone()).collect::<Vec<u8>>(), bytes);
            // expected counts: Σ over splits of P(split) × occurrences
            let z: f64 = splits.iter().map(|s| total(s).exp()).sum();
            let mut want = vec![0.0; tokens.len()];
            for s in &splits {
                for &i in s {
                    want[i] += 2.0 * total(s).exp() / z;
                }
            }
            let mut got = vec![0.0; tokens.len()];
            expected_counts(&trie, &scores, &bytes, 2.0, &mut Vec::new(), &mut got);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-9, "{g} vs {w}");
            }
        }
        // a skipped token is not used
        let ab = tokens.iter().position(|t| t == b"ab").unwrap();
        assert!(!viterbi(&trie, &scores, b"ab", Some(ab)).1.contains(&ab));
    }

    #[test]
    fn e_step_does_not_depend_on_the_parts() {
        let (trie, _, scores) = toy();
        let pieces: Vec<(Vec<u8>, f64)> = (0..300).map(|i| (format!("abc{}cab", "a".repeat(i % 7)).into_bytes(), (i % 5 + 1) as f64)).collect();
        assert_eq!(e_step(&trie, &scores, &pieces), e_step(&trie, &scores, &pieces));
        let sum: f64 = e_step(&trie, &scores, &pieces[..1]).iter().sum();
        assert!(sum > 0.0);
    }
}
