//! Zero-shot benchmarks scored by log-likelihood: Belebele (reading comprehension) and
//! SIB-200 (topic classification) in Kazakh, and nats per character on a text.
//!
//! A multiple-choice item is a context and several continuations. The model scores each
//! continuation by the log-probability of its tokens after the context, and the item counts
//! as correct when the right continuation scores highest. Four rules are reported, as the
//! literature uses different ones and they rank small models differently:
//!
//! | Rule | Score of a continuation |
//! |---|---|
//! | `sum` | Σ log p (favours short answers) |
//! | `per token` | Σ log p / tokens (depends on the tokenizer) |
//! | `per char` | Σ log p / characters (tokenizer-independent) |
//! | `pmi` | Σ log p(after the context) − Σ log p(after a neutral prompt) |
//!
//! `pmi` (domain-conditional PMI, Holtzman et al. 2021) removes how likely a continuation
//! is anyway: without it a small model tends to pick the same, generally likely, label for
//! every item. The predicted-class counts show such collapse.
//!
//! Prompts (in Kazakh, the language of the data):
//!
//! * Belebele: `"{passage}\nСұрақ: {question}\nЖауап:"`, continuations `" {answer}"`,
//!   neutral prompt `"Жауап:"`.
//! * SIB-200: `"{sentence}\nТақырыбы:"`, continuations `" {topic}"` with the Kazakh topic
//!   names of [`SIB200_TOPICS`], neutral prompt `"Тақырыбы:"`.
//! * Nats per character: each text after `"\n"`, divided by its characters.
//!
//! Context and continuation are encoded separately and joined; a continuation starts with a
//! space, where the pre-tokenizer starts a new piece anyway. Contexts longer than the model's
//! window lose their first tokens. Characters the tokenizer cannot encode are removed from
//! the texts (and counted).

use std::collections::HashMap;
use std::path::Path;

use crate::dataset::json;
use crate::model::Gpt;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// SIB-200's topics with the Kazakh names used as continuations.
pub const SIB200_TOPICS: [(&str, &str); 7] = [
    ("science/technology", "ғылым және технология"),
    ("travel", "саяхат"),
    ("politics", "саясат"),
    ("sports", "спорт"),
    ("health", "денсаулық"),
    ("entertainment", "ойын-сауық"),
    ("geography", "география"),
];

/// One multiple-choice item.
#[derive(Debug, Clone, PartialEq)]
pub struct McItem {
    /// The prompt.
    pub context: String,
    /// The candidate continuations.
    pub choices: Vec<String>,
    /// The index of the right one.
    pub answer: usize,
}

/// A multiple-choice task: items and the neutral prompt for `pmi`.
#[derive(Debug, Clone, PartialEq)]
pub struct McTask {
    /// Task name for reports.
    pub name: String,
    /// The items.
    pub items: Vec<McItem>,
    /// The prompt that `pmi` scores the continuations after.
    pub neutral: String,
}

/// Reads Belebele items (one JSON object per line with `flores_passage`, `question`,
/// `mc_answer1`…`mc_answer4` and `correct_answer_num`, 1-based, a number or a string).
/// Also returns the distinct passages, in order of first appearance.
///
/// # Errors
/// [`Error::Io`] if the file cannot be read; [`Error::Parse`] with the line number for
/// malformed JSON, a missing field or an answer number outside 1–4.
pub fn load_belebele(path: impl AsRef<Path>) -> Result<(McTask, Vec<String>)> {
    let text = std::fs::read_to_string(path)?;
    let mut items = Vec::new();
    let mut passages: Vec<String> = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let bad = |what: &str| Error::Parse { line: i + 1, reason: format!("belebele: {what}") };
        let v = json::parse(line).map_err(|e| bad(&e))?;
        let field = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::trim).ok_or_else(|| bad(&format!("missing {k}")));
        let passage = field("flores_passage")?;
        let question = field("question")?;
        let choices = (1..=4).map(|k| field(&format!("mc_answer{k}")).map(|a| format!(" {a}"))).collect::<Result<Vec<_>>>()?;
        let answer = match v.get("correct_answer_num") {
            Some(x) => x.as_usize().or_else(|| x.as_str().and_then(|s| s.trim().parse().ok())),
            None => None,
        };
        let answer = answer.filter(|a| (1..=4).contains(a)).ok_or_else(|| bad("correct_answer_num must be 1–4"))? - 1;
        if !passages.iter().any(|p| p == passage) {
            passages.push(passage.to_string());
        }
        items.push(McItem { context: format!("{passage}\nСұрақ: {question}\nЖауап:"), choices, answer });
    }
    Ok((McTask { name: "Belebele".into(), items, neutral: "Жауап:".into() }, passages))
}

/// Reads a SIB-200 split (tab-separated `index_id`, `category`, `text` with a header line).
///
/// # Errors
/// [`Error::Io`] if the file cannot be read; [`Error::Parse`] with the line number for a
/// line without three fields or an unknown topic.
pub fn load_sib200(path: impl AsRef<Path>) -> Result<McTask> {
    let text = std::fs::read_to_string(path)?;
    let choices: Vec<String> = SIB200_TOPICS.iter().map(|(_, kk)| format!(" {kk}")).collect();
    let mut items = Vec::new();
    for (i, line) in text.lines().enumerate().skip(1).filter(|(_, l)| !l.trim().is_empty()) {
        let bad = |what: String| Error::Parse { line: i + 1, reason: format!("sib200: {what}") };
        let fields: Vec<&str> = line.splitn(3, '\t').collect();
        let [_, topic, sentence] = fields[..] else { return Err(bad("expected index_id, category and text".into())) };
        let answer = SIB200_TOPICS.iter().position(|(en, _)| *en == topic.trim()).ok_or_else(|| bad(format!("unknown topic {topic:?}")))?;
        items.push(McItem { context: format!("{}\nТақырыбы:", sentence.trim()), choices: choices.clone(), answer });
    }
    Ok(McTask { name: "SIB-200".into(), items, neutral: "Тақырыбы:".into() })
}

/// Log-probabilities of continuations under a model.
pub trait Scorer {
    /// The most tokens the model reads at once.
    fn window(&self) -> usize;

    /// For each `(context, continuation)`, the log-probability of every continuation token
    /// after the context and the tokens before it. Every pair has a non-empty context, a
    /// non-empty continuation and at most `window() + 1` tokens in all.
    ///
    /// # Errors
    /// The model's errors.
    fn logprobs(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f64>>>;
}

/// [`Scorer`] for a [`Gpt`] on the CPU: the requests of one call run as one padded batch.
#[derive(Debug)]
pub struct GptScorer<'a> {
    gpt: &'a Gpt<f32>,
}

impl<'a> GptScorer<'a> {
    /// Scores with `gpt`, switched to evaluation mode (no dropout).
    pub fn new(gpt: &'a Gpt<f32>) -> Self {
        gpt.set_training(false);
        Self { gpt }
    }
}

impl Scorer for GptScorer<'_> {
    fn window(&self) -> usize {
        self.gpt.config().block_size
    }

    fn logprobs(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f64>>> {
        // requests of very different lengths go to separate batches (less padding)
        let len = |i: usize| requests[i].0.len() + requests[i].1.len();
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(len(i)));
        let mut out = vec![Vec::new(); requests.len()];
        let mut start = 0;
        while start < order.len() {
            let longest = len(order[start]);
            let end = start + order[start..].iter().take_while(|&&i| 2 * len(i) > longest).count();
            let batch: Vec<(Vec<usize>, Vec<usize>)> = order[start..end].iter().map(|&i| requests[i].clone()).collect();
            for (&i, lp) in order[start..end].iter().zip(self.batch(&batch)?) {
                out[i] = lp;
            }
            start = end;
        }
        Ok(out)
    }
}

impl GptScorer<'_> {
    /// One padded forward pass over `requests`.
    fn batch(&self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f64>>> {
        let inputs: Vec<Vec<usize>> = requests.iter().map(|(c, x)| c.iter().chain(&x[..x.len() - 1]).copied().collect()).collect();
        let t = inputs.iter().map(Vec::len).max().unwrap_or(0);
        let v = self.gpt.config().vocab_size;
        // padding after a sequence does not change its (causal) logits
        let ids: Vec<usize> = inputs.iter().flat_map(|s| s.iter().copied().chain(std::iter::repeat_n(0, t - s.len()))).collect();
        let logits = rust_grad::no_grad(|| self.gpt.forward(&ids, requests.len()))?;
        let logits = logits.value();
        let all = logits.as_slice();
        Ok(requests
            .iter()
            .enumerate()
            .map(|(b, (c, x))| {
                (0..x.len())
                    .map(|j| {
                        let row = &all[(b * t + c.len() - 1 + j) * v..][..v];
                        log_softmax_at(row, x[j])
                    })
                    .collect()
            })
            .collect())
    }
}

/// [`Scorer`] through a [`Decoder`](crate::inference::Decoder), one token at a time: the path
/// generation takes (e.g. to measure a `bf16` key/value cache). Slower than [`GptScorer`].
#[derive(Debug)]
pub struct DecoderScorer<'a> {
    decoder: crate::inference::Decoder<'a, f32>,
}

impl<'a> DecoderScorer<'a> {
    /// Scores with `decoder` (it is reset for every request).
    pub fn new(decoder: crate::inference::Decoder<'a, f32>) -> Self {
        Self { decoder }
    }
}

impl Scorer for DecoderScorer<'_> {
    fn window(&self) -> usize {
        self.decoder.block_size()
    }

    fn logprobs(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> Result<Vec<Vec<f64>>> {
        requests
            .iter()
            .map(|(context, continuation)| {
                self.decoder.reset();
                let mut logits = self.decoder.feed_all(context)?;
                let mut out = Vec::with_capacity(continuation.len());
                for (j, &id) in continuation.iter().enumerate() {
                    out.push(log_softmax_at(logits, id));
                    if j + 1 < continuation.len() {
                        logits = self.decoder.feed(id)?;
                    }
                }
                Ok(out)
            })
            .collect()
    }
}

/// `log softmax(row)[i]` in f64.
fn log_softmax_at(row: &[f32], i: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&z| (z as f64 - max).exp()).sum();
    row[i] as f64 - max - sum.ln()
}

/// The scoring rules, in report order.
pub const RULES: [&str; 4] = ["sum", "per token", "per char", "pmi"];

/// Accuracy of one rule.
#[derive(Debug, Clone, PartialEq)]
pub struct RuleResult {
    /// Items answered right.
    pub correct: usize,
    /// How often each choice index was predicted.
    pub predicted: Vec<usize>,
}

/// The result of a multiple-choice task.
#[derive(Debug, Clone, PartialEq)]
pub struct McResult {
    /// Task name.
    pub name: String,
    /// Number of items.
    pub items: usize,
    /// Number of choices per item (the largest).
    pub choices: usize,
    /// How often each choice index is the right one.
    pub answers: Vec<usize>,
    /// One result per rule of [`RULES`].
    pub rules: Vec<RuleResult>,
    /// Characters removed because the tokenizer cannot encode them.
    pub dropped_chars: usize,
}

impl McResult {
    /// Accuracy of rule `r` and its 95% confidence half-width (normal approximation).
    pub fn accuracy(&self, r: usize) -> (f64, f64) {
        let n = self.items.max(1) as f64;
        let p = self.rules[r].correct as f64 / n;
        (p, 1.96 * (p * (1.0 - p) / n).sqrt())
    }

    /// The accuracy of always choosing the most common right answer.
    pub fn majority(&self) -> f64 {
        *self.answers.iter().max().unwrap_or(&0) as f64 / self.items.max(1) as f64
    }
}

/// Removes characters that `tokenizer` cannot encode (cached per character).
struct Cleaner<'t, T: Tokenizer + ?Sized> {
    tokenizer: &'t T,
    known: HashMap<char, bool>,
    dropped: usize,
}

impl<'t, T: Tokenizer + ?Sized> Cleaner<'t, T> {
    fn new(tokenizer: &'t T) -> Self {
        Self { tokenizer, known: HashMap::new(), dropped: 0 }
    }

    fn encode(&mut self, text: &str) -> Result<Vec<usize>> {
        if let Ok(ids) = self.tokenizer.encode(text) {
            return Ok(ids);
        }
        let mut clean = String::with_capacity(text.len());
        for c in text.chars() {
            let ok = *self.known.entry(c).or_insert_with(|| self.tokenizer.encode(c.encode_utf8(&mut [0; 4])).is_ok());
            if ok {
                clean.push(c);
            } else {
                self.dropped += 1;
            }
        }
        self.tokenizer.encode(&clean)
    }
}

/// `context` cut to the last tokens so that the model reads at most `window` tokens before
/// the last continuation token.
fn fit(mut context: Vec<usize>, continuation: &[usize], window: usize) -> Result<Vec<usize>> {
    if continuation.len() > window {
        return Err(Error::Config(format!("a continuation of {} tokens does not fit the window of {window}", continuation.len())));
    }
    let keep = (window + 1 - continuation.len()).min(context.len());
    context.drain(..context.len() - keep);
    if context.is_empty() {
        return Err(Error::Config("empty context".into()));
    }
    Ok(context)
}

/// Scores `task` with `scorer`, calling `progress(done, total)` after every item.
///
/// # Errors
/// [`Error::Config`] for an item without choices, a right answer outside them, an empty
/// context or continuation, or a continuation longer than the window; the scorer's and
/// tokenizer's errors.
pub fn evaluate_mc<T: Tokenizer + ?Sized>(
    task: &McTask,
    tokenizer: &T,
    scorer: &mut dyn Scorer,
    mut progress: impl FnMut(usize, usize),
) -> Result<McResult> {
    let window = scorer.window();
    let mut clean = Cleaner::new(tokenizer);
    let neutral = clean.encode(&task.neutral)?;
    let choices = task.items.iter().map(|i| i.choices.len()).max().unwrap_or(0);
    let mut rules = vec![RuleResult { correct: 0, predicted: vec![0; choices] }; RULES.len()];
    let mut answers = vec![0; choices];
    // neutral-prompt scores of continuations seen before (SIB-200 repeats its topics)
    let mut neutral_scores: HashMap<Vec<usize>, f64> = HashMap::new();
    for (n, item) in task.items.iter().enumerate() {
        if item.answer >= item.choices.len() {
            return Err(Error::Config(format!("{} item {n}: answer {} of {} choices", task.name, item.answer, item.choices.len())));
        }
        answers[item.answer] += 1;
        let context = clean.encode(&item.context)?;
        let conts = item.choices.iter().map(|c| clean.encode(c)).collect::<Result<Vec<_>>>()?;
        if conts.iter().any(Vec::is_empty) {
            return Err(Error::Config(format!("{} item {n}: an empty continuation", task.name)));
        }
        let mut requests = conts.iter().map(|x| Ok((fit(context.clone(), x, window)?, x.clone()))).collect::<Result<Vec<_>>>()?;
        let fresh: Vec<Vec<usize>> = conts.iter().filter(|x| !neutral_scores.contains_key(*x)).cloned().collect();
        for x in &fresh {
            requests.push((fit(neutral.clone(), x, window)?, x.clone()));
        }
        let lp = scorer.logprobs(&requests)?;
        for (x, l) in fresh.iter().zip(&lp[conts.len()..]) {
            neutral_scores.insert(x.clone(), l.iter().sum());
        }
        let sums: Vec<f64> = lp[..conts.len()].iter().map(|l| l.iter().sum()).collect();
        let scores: [Vec<f64>; 4] = [
            sums.clone(),
            sums.iter().zip(&conts).map(|(s, x)| s / x.len() as f64).collect(),
            sums.iter().zip(&item.choices).map(|(s, c)| s / c.chars().count() as f64).collect(),
            sums.iter().zip(&conts).map(|(s, x)| s - neutral_scores[x]).collect(),
        ];
        for (rule, s) in rules.iter_mut().zip(&scores) {
            // the first highest score wins ties
            let best = (0..s.len()).fold(0, |b, i| if s[i] > s[b] { i } else { b });
            rule.predicted[best] += 1;
            rule.correct += usize::from(best == item.answer);
        }
        progress(n + 1, task.items.len());
    }
    Ok(McResult { name: task.name.clone(), items: task.items.len(), choices, answers, rules, dropped_chars: clean.dropped })
}

/// Negative log-likelihood of texts, per character.
#[derive(Debug, Clone, PartialEq)]
pub struct TextResult {
    /// Number of texts.
    pub texts: usize,
    /// Characters scored.
    pub chars: usize,
    /// Tokens scored.
    pub tokens: usize,
    /// Total negative log-likelihood in nats.
    pub nats: f64,
    /// Characters removed because the tokenizer cannot encode them.
    pub dropped_chars: usize,
}

impl TextResult {
    /// Nats per character.
    pub fn nats_per_char(&self) -> f64 {
        self.nats / self.chars.max(1) as f64
    }

    /// Bits per character.
    pub fn bits_per_char(&self) -> f64 {
        self.nats_per_char() / std::f64::consts::LN_2
    }
}

/// Scores each text after the tokenizer's [`Tokenizer::document_start`], else `"\n"` (in pieces of at most `window` tokens, each after the
/// previous piece's last tokens) and sums the negative log-likelihood. Characters are those
/// of the encoded text (after removing unencodable ones).
///
/// # Errors
/// [`Error::Config`] if a text is empty; the scorer's and tokenizer's errors.
pub fn evaluate_text<T: Tokenizer + ?Sized>(texts: &[String], tokenizer: &T, scorer: &mut dyn Scorer, mut progress: impl FnMut(usize, usize)) -> Result<TextResult> {
    let window = scorer.window();
    let mut clean = Cleaner::new(tokenizer);
    let opening = match tokenizer.document_start() {
        Some(id) => vec![id],
        None => clean.encode("\n")?,
    };
    let mut result = TextResult { texts: texts.len(), chars: 0, tokens: 0, nats: 0.0, dropped_chars: 0 };
    for (n, text) in texts.iter().enumerate() {
        let before = clean.dropped;
        let ids = clean.encode(text)?;
        if ids.is_empty() {
            return Err(Error::Config(format!("text {n} is empty")));
        }
        result.chars += text.chars().count() - (clean.dropped - before);
        result.tokens += ids.len();
        // half a window of context for every further piece
        let step = (window / 2).max(1);
        let mut start = 0;
        while start < ids.len() {
            let end = (start + step).min(ids.len());
            let context = if start == 0 { opening.clone() } else { ids[start.saturating_sub(window - (end - start) + 1)..start].to_vec() };
            let lp = scorer.logprobs(&[(fit(context, &ids[start..end], window)?, ids[start..end].to_vec())])?;
            result.nats -= lp[0].iter().sum::<f64>();
            start = end;
        }
        progress(n + 1, texts.len());
    }
    result.dropped_chars = clean.dropped;
    Ok(result)
}

/// A report of a multiple-choice result: one line per rule with the accuracy, its 95%
/// interval and the predicted-choice counts, after the chance and majority levels.
pub fn report_mc(r: &McResult) -> String {
    let mut s = format!(
        "{}: {} items, chance {:.1}%, majority {:.1}%, answers {:?}{}\n",
        r.name,
        r.items,
        100.0 / r.choices.max(1) as f64,
        100.0 * r.majority(),
        r.answers,
        if r.dropped_chars > 0 { format!(", {} unencodable characters removed", r.dropped_chars) } else { String::new() }
    );
    for (i, rule) in RULES.iter().enumerate() {
        let (p, ci) = r.accuracy(i);
        s.push_str(&format!("  {rule:<9} {:5.1}% ± {:4.1}  predicted {:?}\n", 100.0 * p, 100.0 * ci, r.rules[i].predicted));
    }
    s
}

/// A report line of a text result.
pub fn report_text(name: &str, r: &TextResult) -> String {
    format!(
        "{name}: {} texts, {} chars, {} tokens: {:.4} nats/char ({:.4} bits/char){}",
        r.texts,
        r.chars,
        r.tokens,
        r.nats_per_char(),
        r.bits_per_char(),
        if r.dropped_chars > 0 { format!(", {} unencodable characters removed", r.dropped_chars) } else { String::new() }
    )
}
