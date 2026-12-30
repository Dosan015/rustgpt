//! The prediction network: a stateless decoder that sees only the last [`Decoder::context`] tokens
//! (RESEARCH.md 3.13–3.15).
//!
//! With `e` the embeddings of blank (the start) and the tokens so far, zero vectors before the start, and
//! `r` = ReLU: `c = r(conv(e))` (grouped, causal), `(p, q) = conv2_dw(conv2_in(c))` (depthwise, causal, zeros
//! before the start), `h = r(c + g · conv2_out(tanh(p) · σ(q))) + lang_dec[language]`.

use crate::nn::{Linear, add, sigmoid};
use crate::weights::Weights;
use crate::{Error, Result};

/// The token that writes nothing; it is also the start of every sequence.
pub const BLANK: u32 = 0;

/// The prediction network.
#[derive(Debug, Clone)]
pub struct Decoder {
    /// `[tokens, width]`
    embedding: Vec<f32>,
    /// `[width, group, kernel]`: output `o` reads the inputs of its group `o / group`.
    conv: Vec<f32>,
    group: usize,
    kernel: usize,
    conv2_in: Linear,
    /// `[width, kernel2]`
    conv2_dw: (Vec<f32>, Vec<f32>),
    kernel2: usize,
    conv2_out: Linear,
    gate: f32,
    /// `[languages, width]`
    languages: Vec<f32>,
    width: usize,
}

impl Decoder {
    /// Reads the network; sizes come from the tensors' shapes.
    ///
    /// # Errors
    /// As [`Weights::tensor`]; [`Error::Config`] for shapes that do not fit together.
    pub fn load(w: &Weights) -> Result<Self> {
        let dims = |name: &str, n: usize| {
            let s = w.shape(name)?;
            if s.len() == n && !s.contains(&0) { Ok(s.to_vec()) } else { Err(Error::Config(format!("tensor {name:?} has shape {s:?}, expected {n} dimensions"))) }
        };
        let e = dims("decoder.embedding.weight", 2)?;
        let c = dims("decoder.conv.weight", 3)?;
        let d = dims("decoder.conv2_dw.weight", 3)?;
        let l = dims("lang_dec.weight", 2)?;
        let (width, group, kernel, kernel2) = (e[1], c[1], c[2], d[2]);
        if !width.is_multiple_of(group) || !width.is_multiple_of(2) {
            return Err(Error::Config(format!("a decoder of width {width} with convolution groups of {group}")));
        }
        Ok(Self {
            embedding: w.tensor("decoder.embedding.weight", &e)?,
            conv: w.tensor("decoder.conv.weight", &[width, group, kernel])?,
            conv2_in: w.linear("decoder.conv2_in", width, width)?,
            conv2_dw: (w.tensor("decoder.conv2_dw.weight", &[width, 1, kernel2])?, w.tensor("decoder.conv2_dw.bias", &[width])?),
            conv2_out: w.linear("decoder.conv2_out", width / 2, width)?,
            gate: w.scalar("decoder.conv2_gate.g")?,
            languages: w.tensor("lang_dec.weight", &[l[0], width])?,
            group,
            kernel,
            kernel2,
            width,
        })
    }

    /// Values per state.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Size of the vocabulary.
    pub fn tokens(&self) -> usize {
        self.embedding.len() / self.width
    }

    /// How many of the last tokens a state depends on.
    pub fn context(&self) -> usize {
        self.kernel + self.kernel2 - 1
    }

    /// The state after `prefix` (the tokens written so far, without the start).
    ///
    /// # Errors
    /// [`Error::Config`] for a token or language that is not in the model.
    pub fn state(&self, prefix: &[u32], language: usize) -> Result<Vec<f32>> {
        let d = self.width;
        let lang = self.languages.chunks_exact(d).nth(language).ok_or_else(|| Error::Config(format!("no language {language} in the decoder")))?;
        // the last `context` positions of [blank, prefix…]; None: before the start
        let n = self.context();
        let rows = (0..n)
            .map(|i| match (prefix.len() + 1 + i).checked_sub(n) {
                None => Ok(None),
                Some(at) => {
                    let id = if at == 0 { BLANK } else { prefix[at - 1] } as usize;
                    self.embedding.chunks_exact(d).nth(id).map(Some).ok_or_else(|| Error::Config(format!("token {id} is not in the vocabulary of {}", self.tokens())))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        // the convolved rows of the last `kernel2` positions; `the last one is the current one
        // zeros before the start, also in the second convolution
        let start = (0..self.kernel2).find(|k| rows[k + self.kernel - 1].is_some()).unwrap_or(self.kernel2 - 1);
        let mut convolved = vec![0.0f32; (self.kernel2 - start) * d];
        for (k, last) in (start..).zip(convolved.chunks_exact_mut(d)) {
            for (tap, row) in rows[k..k + self.kernel].iter().enumerate() {
                let Some(row) = row else { continue };
                for (o, out) in last.iter_mut().enumerate() {
                    let inputs = &row[o / self.group * self.group..][..self.group];
                    let w = &self.conv[o * self.group * self.kernel..][..self.group * self.kernel];
                    *out += inputs.iter().enumerate().map(|(c, v)| v * w[c * self.kernel + tap]).sum::<f32>();
                }
            }
            last.iter_mut().for_each(|v| *v = v.max(0.0));
        }
        // one product for all positions: the matrix is read once
        let inputs = self.conv2_in.apply(&convolved);
        let mut last = convolved.split_off(convolved.len() - d);
        let mut mixed = self.conv2_dw.1.clone();
        for (k, a) in (start..).zip(inputs.chunks_exact(d)) {
            for ((m, v), w) in mixed.iter_mut().zip(a).zip(self.conv2_dw.0.chunks_exact(self.kernel2)) {
                *m += v * w[k];
            }
        }
        let (p, q) = mixed.split_at(d / 2);
        let gated: Vec<f32> = p.iter().zip(q).map(|(p, q)| p.tanh() * sigmoid(*q)).collect();
        let branch = self.conv2_out.apply(&gated);
        last.iter_mut().zip(&branch).for_each(|(h, b)| *h = (*h + self.gate * b).max(0.0));
        add(&mut last, lang);
        Ok(last)
    }
}
