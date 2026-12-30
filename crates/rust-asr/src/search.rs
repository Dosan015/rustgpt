//! Decoding of a TDT transducer: greedy and beam search. The rules are those of the numpy reference
//! (`research/gap.py`), so both give the same token ids.

use std::collections::HashMap;

use rust_math::parallel;
use rust_math::vmath::exp_slice;

use crate::decoder::{BLANK, Decoder};
use crate::joiner::{DURATIONS, Joiner};
use crate::{Error, Result};

/// The most tokens written on one frame.
pub const MAX_SYMBOLS: usize = 3;

/// How to search for the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Search {
    /// The best token and the best duration at every step.
    Greedy,
    /// Keeps this many hypotheses per frame; equal token sequences are merged.
    Beam(usize),
}

/// Projected decoder states by the tokens they depend on.
struct States<'a> {
    decoder: &'a Decoder,
    joiner: &'a Joiner,
    language: usize,
    seen: HashMap<Vec<u32>, Vec<f32>>,
}

impl States<'_> {
    fn get(&mut self, prefix: &[u32]) -> Result<&[f32]> {
        let key = &prefix[prefix.len().saturating_sub(self.decoder.context())..];
        if !self.seen.contains_key(key) {
            let state = self.joiner.project_state(&self.decoder.state(key, self.language)?)?;
            self.seen.insert(key.to_vec(), state);
        }
        Ok(&self.seen[key])
    }
}

/// The token ids of `encoded` (rows of the encoder's output).
///
/// # Errors
/// [`Error::Config`] for a beam of 0 or wider than the vocabulary, an unknown language, or incomplete rows.
pub fn search(decoder: &Decoder, joiner: &Joiner, encoded: &[f32], language: usize, how: Search) -> Result<Vec<u32>> {
    let frames = joiner.project_encoder(encoded)?;
    let frames: Vec<&[f32]> = frames.chunks_exact(joiner.hidden()).collect();
    let mut states = States { decoder, joiner, language, seen: HashMap::new() };
    match how {
        Search::Greedy => greedy(joiner, &frames, &mut states),
        Search::Beam(n) if n == 0 || n >= decoder.tokens() => Err(Error::Config(format!("a beam of {n} (1 to {} are possible)", decoder.tokens() - 1))),
        Search::Beam(n) => beam(joiner, &frames, &mut states, n),
    }
}

/// The first largest value's index.
fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().fold(0, |best, (i, v)| if *v > x[best] { i } else { best })
}

fn greedy(joiner: &Joiner, frames: &[&[f32]], states: &mut States) -> Result<Vec<u32>> {
    let (mut ids, mut t, mut on_frame) = (Vec::new(), 0, 0);
    while t < frames.len() {
        let (tokens, durations) = joiner.logits(frames[t], states.get(&ids)?)?;
        let token = argmax(&tokens) as u32;
        let mut step = DURATIONS[argmax(&durations)];
        if token != BLANK {
            ids.push(token);
            on_frame += 1;
        }
        // a blank never stays on its frame
        if step == 0 && (token == BLANK || on_frame >= MAX_SYMBOLS) {
            step = 1;
        }
        if step > 0 {
            on_frame = 0;
        }
        t += step;
    }
    Ok(ids)
}

fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// `ln Σ eˣ`: `x[i]` minus this is the log-probability of `i`. The exponentials are `f32`, their sum `f64`.
fn log_sum_exp(x: &[f32]) -> f64 {
    let max = x.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    let mut e: Vec<f32> = x.iter().map(|v| v - max).collect();
    exp_slice(&mut e);
    // four running sums, so that additions need not wait for each other
    let mut sums = [0.0f64; 4];
    e.chunks(4).for_each(|c| sums.iter_mut().zip(c).for_each(|(s, &v)| *s += f64::from(v)));
    f64::from(max) + ((sums[0] + sums[1]) + (sums[2] + sums[3])).ln()
}

/// What a hypothesis needs from its logits.
#[derive(Debug, Clone, Default)]
struct Scores {
    token_norm: f64,
    duration_norm: f64,
    /// The best tokens, then blank.
    best: Vec<usize>,
}

impl Scores {
    fn new(tokens: &[f32], durations: &[f32], width: usize) -> Self {
        let first = BLANK as usize + 1;
        let mut best: Vec<usize> = largest(&tokens[first..], width).into_iter().map(|i| i + first).collect();
        best.push(BLANK as usize);
        Self { token_norm: log_sum_exp(tokens), duration_norm: log_sum_exp(durations), best }
    }
}

/// The indices of the `n` largest values, largest first, equal ones in order.
fn largest(x: &[f32], n: usize) -> Vec<usize> {
    let mut best: Vec<usize> = Vec::with_capacity(n + 1);
    for (i, v) in x.iter().enumerate() {
        if best.len() == n && best.last().is_none_or(|&l| *v <= x[l]) {
            continue;
        }
        let at = best.partition_point(|&b| x[b] >= *v);
        best.insert(at, i);
        best.truncate(n);
    }
    best
}

/// Hypotheses of one frame: token ids and log-probability, in the order they came.
type Bucket = Vec<(Vec<u32>, f64)>;

/// Adds a hypothesis; the probabilities of equal token sequences are summed.
fn merge(bucket: &mut Bucket, ids: Vec<u32>, score: f64) {
    match bucket.iter_mut().find(|(other, _)| *other == ids) {
        Some((_, s)) => *s = log_add(*s, score),
        None => bucket.push((ids, score)),
    }
}

/// Every hypothesis waits in the bucket of the frame it has reached. On each frame the best `width` offer their best
/// `width` moves: a blank that advances, or a token with any duration; a move costs `log P(token) + log P(duration)`.
fn beam(joiner: &Joiner, frames: &[&[f32]], states: &mut States, width: usize) -> Result<Vec<u32>> {
    let furthest = DURATIONS[DURATIONS.len() - 1];
    let mut buckets: Vec<Bucket> = vec![Bucket::new(); frames.len() + furthest];
    buckets[0].push((Vec::new(), 0.0));
    for (t, frame) in frames.iter().enumerate() {
        let mut current = std::mem::take(&mut buckets[t]);
        for round in 0..=MAX_SYMBOLS {
            current.sort_by(|a, b| b.1.total_cmp(&a.1));
            current.truncate(width);
            if current.is_empty() {
                break;
            }
            // all hypotheses of a round go through the joiner together: its large matrix is read once
            let mut rows = Vec::with_capacity(current.len() * joiner.hidden());
            for (ids, _) in &current {
                rows.extend_from_slice(states.get(ids)?);
            }
            let (tokens, durations) = joiner.logits(frame, &rows)?;
            let logits: Vec<_> = tokens.chunks_exact(tokens.len() / current.len()).zip(durations.chunks_exact(DURATIONS.len())).collect();
            let mut scores = vec![Scores::default(); current.len()];
            parallel::for_each_chunk(&mut scores, 1, |i, s| s[0] = Scores::new(logits[i].0, logits[i].1, width));
            let mut same = Bucket::new();
            for (((ids, score), (tokens, durations)), Scores { token_norm, duration_norm, best }) in current.iter().zip(logits).zip(&scores) {
                let mut moves: Vec<(f64, u32, usize)> = Vec::new();
                for &token in best {
                    for (&step, &d) in DURATIONS.iter().zip(durations) {
                        if step > 0 || (token != BLANK as usize && round < MAX_SYMBOLS) {
                            moves.push((score + (f64::from(tokens[token]) - token_norm) + (f64::from(d) - duration_norm), token as u32, step));
                        }
                    }
                }
                moves.sort_by(|a, b| b.0.total_cmp(&a.0));
                for &(s, token, step) in moves.iter().take(width) {
                    let mut next = ids.clone();
                    if token != BLANK {
                        next.push(token);
                    }
                    merge(if step == 0 { &mut same } else { &mut buckets[t + step] }, next, s);
                }
            }
            current = same;
        }
    }
    let mut done = Bucket::new();
    for (ids, score) in buckets.into_iter().skip(frames.len()).flatten() {
        merge(&mut done, ids, score);
    }
    done.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(done.into_iter().next().map(|(ids, _)| ids).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_equals_a_stable_sort() {
        // many equal values, infinities, every n
        let x: Vec<f32> = (0..200).map(|i| ((i * 37) % 23) as f32).chain([f32::NEG_INFINITY, 22.0, f32::NEG_INFINITY]).collect();
        let mut sorted: Vec<usize> = (0..x.len()).collect();
        sorted.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        for n in 0..=x.len() + 1 {
            assert_eq!(largest(&x, n), sorted[..n.min(x.len())], "{n}");
        }
    }

    #[test]
    fn log_sum_exp_matches_f64() {
        let x: Vec<f32> = (0..3104).map(|i| ((i * 7919) % 1009) as f32 / 40.0 - 30.0).collect();
        let want = x.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln();
        assert!((log_sum_exp(&x) - want).abs() < 1e-7, "{} {want}", log_sum_exp(&x));
        assert!((log_sum_exp(&[500.0, 500.0]) - 500.0 - 2f64.ln()).abs() < 1e-12);
    }
}
