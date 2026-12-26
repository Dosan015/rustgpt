//! Generation settings: a model's `generation_config.json`, stop tokens, and the
//! repetition and presence penalties.

use rust_gpt::dataset::json::{self, Json};

use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// The settings of a Hugging Face `generation_config.json` that this crate uses. `None`
/// where the file does not say.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GenerationConfig {
    /// Sampling temperature; 0 if the file says `"do_sample": false`.
    pub temperature: Option<f64>,
    /// Keep the `k` most likely tokens.
    pub top_k: Option<usize>,
    /// Nucleus mass.
    pub top_p: Option<f64>,
    /// Repetition penalty (1 = none).
    pub repetition_penalty: Option<f64>,
    /// Tokens that end a reply.
    pub eos_token_ids: Vec<u32>,
}

impl GenerationConfig {
    /// Parses a `generation_config.json`. `top_k = 0` means "no limit", as in transformers.
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or a field of the wrong type or out of range.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |what: &str| Error::Format(format!("generation_config.json: {what}"));
        let root = json::parse(text).map_err(|e| bad(&format!("not valid JSON: {e}")))?;
        let field = |key: &str| root.get(key).filter(|v| **v != Json::Null);
        let number = |key: &str, ok: fn(f64) -> bool| match field(key) {
            None => Ok(None),
            Some(v) => match v.as_f64().filter(|&x| x.is_finite() && ok(x)) {
                Some(x) => Ok(Some(x)),
                None => Err(bad(&format!("invalid {key}: {v}"))),
            },
        };
        let mut temperature = number("temperature", |t| t >= 0.0)?;
        if field("do_sample") == Some(&Json::Bool(false)) {
            temperature = Some(0.0);
        }
        let top_k = match field("top_k") {
            None => None,
            Some(v) => Some(v.as_usize().ok_or_else(|| bad(&format!("invalid top_k: {v}")))?).filter(|&k| k > 0),
        };
        let ids: &[Json] = match field("eos_token_id") {
            None => &[],
            Some(Json::Array(list)) => list,
            Some(one) => std::slice::from_ref(one),
        };
        let eos_token_ids = ids
            .iter()
            .map(|v| v.as_usize().and_then(|i| u32::try_from(i).ok()).ok_or_else(|| bad(&format!("invalid eos_token_id: {v}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            temperature,
            top_k,
            top_p: number("top_p", |p| p > 0.0 && p <= 1.0)?,
            repetition_penalty: number("repetition_penalty", |p| p > 0.0)?,
            eos_token_ids,
        })
    }

    /// The tokens that end a reply: `eos_token_ids`, plus ChatML's `<|im_end|>` and
    /// `<|endoftext|>`, Llama 3's `<|eot_id|>`, `<|eom_id|>` and `<|end_of_text|>`, Llama 2/Mistral's `</s>`,
    /// Gemma's `<end_of_turn>` and `<eos>` and Phi-3's `<|end|>` where the tokenizer has them.
    pub fn stop_tokens(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut stops = self.eos_token_ids.clone();
        stops.extend(["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>", "<end_of_turn>", "<eos>", "<|end|>"].iter().filter_map(|t| tok.added_token_id(t)));
        stops.sort_unstable();
        stops.dedup();
        stops
    }
}

/// Makes the tokens of `seen` less likely: positive logits are divided by `penalty`, the
/// others multiplied (the rule of CTRL and transformers). A token is penalised once
/// however often it occurs; ids outside `logits` are ignored.
pub fn penalize_repetition(logits: &mut [f32], seen: &[u32], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut ids = seen.to_vec();
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        if let Some(l) = logits.get_mut(id as usize) {
            *l = if *l > 0.0 { *l / penalty } else { *l * penalty };
        }
    }
}

/// Subtracts `penalty` from the logit of every token in `seen`, once however often it occurs
/// (OpenAI's and vLLM's `presence_penalty`; 0 = none, negative values favour repeats). A
/// logit of −∞ (outside a limited output vocabulary) stays −∞; ids outside `logits` are
/// ignored.
pub fn penalize_presence(logits: &mut [f32], seen: &[u32], penalty: f32) {
    if penalty == 0.0 {
        return;
    }
    let mut ids = seen.to_vec();
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        if let Some(l) = logits.get_mut(id as usize) {
            *l -= penalty;
        }
    }
}
