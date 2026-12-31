//! How much do a chat model's replies repeat themselves, with and without penalties? Replies to
//! held-out questions (the first user message of conversations spread evenly over the file, at
//! most 150 characters, mostly Cyrillic) under several `--repeat-penalty` / `--presence-penalty`
//! settings, same seeds: the share of repeated word 3-grams within a reply (0 = none), the
//! share of replies that run to the token limit (loops seldom end), and the mean length.
//!
//! `cargo run -p rust-gpt --release --example reply_repetition -- MODEL data/kk/chat/chat-val.jsonl 50 [TOKENS]`

use rust_gpt::chat::{chat_ids, load_conversations, reply_penalized, reply_prompt, Message, Role};
use rust_gpt::checkpoint;
use rust_gpt::inference::Decoder;
use rust_gpt::sampling::{Penalties, Sampler};
use rust_gpt::tokenizer::Tokenizer;
use rust_gpt::{Error, Result};
use rust_math::Rng;

fn mostly_cyrillic(text: &str) -> bool {
    let cyrillic = text.chars().filter(|c| ('\u{400}'..='\u{4ff}').contains(c)).count();
    3 * cyrillic >= 2 * text.chars().count()
}

/// Share of word 3-grams that already occurred earlier in the same text.
fn repeated_trigrams(text: &str) -> Option<f64> {
    let words: Vec<String> = text.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).filter(|w| !w.is_empty()).collect();
    if words.len() < 3 {
        return None;
    }
    let mut seen = std::collections::HashSet::new();
    let grams: Vec<_> = words.windows(3).collect();
    let repeats = grams.iter().filter(|g| !seen.insert(**g)).count();
    Some(repeats as f64 / grams.len() as f64)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = || Error::Config("usage: reply_repetition MODEL FILE.jsonl N [TOKENS]".into());
    let [model, data, n, rest @ ..] = &args[..] else { return Err(usage()) };
    let n: usize = n.parse().map_err(|_| usage())?;
    let tokens: usize = rest.first().map(|t| t.parse()).transpose().map_err(|_| usage())?.unwrap_or(200);
    let questions: Vec<String> = load_conversations(data)?
        .into_iter()
        .filter_map(|c| c.into_iter().next())
        .filter(|m| m.role == Role::User && m.content.chars().count() <= 150 && mostly_cyrillic(&m.content))
        .map(|m| m.content)
        .collect();
    let n = n.min(questions.len());
    if n == 0 {
        return Err(usage());
    }
    let questions: Vec<&String> = (0..n).map(|i| &questions[i * questions.len() / n]).collect();
    let (gpt, tokenizer) = checkpoint::load::<f32>(model)?;
    let ids = chat_ids(&tokenizer)?;
    let mut decoder = Decoder::new(&gpt);
    let sampler = Sampler::top_p(0.9, 0.7);
    let n0 = Penalties::NONE;
    let settings = [
        ("none", n0),
        ("presence 0.5", Penalties { presence: 0.5, ..n0 }),
        ("presence 1.0", Penalties { presence: 1.0, ..n0 }),
        ("presence 1.5", Penalties { presence: 1.5, ..n0 }),
        ("repeat 1.1", Penalties { repetition: 1.1, ..n0 }),
        ("repeat 1.3", Penalties { repetition: 1.3, ..n0 }),
    ];
    println!("{n} questions, temperature 0.7, top-p 0.9, at most {tokens} tokens, seeds 0..{n}");
    println!("setting\trepeated 3-grams\tat the limit\tmean tokens\tseconds");
    let mut samples = Vec::new();
    for (name, penalties) in settings {
        let start = std::time::Instant::now();
        let (mut rep, mut limit, mut len) = (Vec::new(), 0, 0);
        for (i, q) in questions.iter().enumerate() {
            let prompt = reply_prompt(&tokenizer, &[Message::user(q.as_str())])?;
            let out = reply_penalized(&mut decoder, ids, &prompt, tokens, &sampler, &penalties, &mut Rng::new(i as u64), |_| {})?;
            let text = tokenizer.decode(&out)?;
            if let Some(r) = repeated_trigrams(&text) {
                rep.push(r);
            }
            limit += usize::from(out.len() == tokens);
            len += out.len();
            if i < 3 {
                samples.push(format!("[{name}] {q}\n  → {}", text.trim()));
            }
        }
        let mean = rep.iter().sum::<f64>() / rep.len().max(1) as f64;
        println!("{name}\t{mean:.3}\t{limit}/{n}\t{:.0}\t{:.1}", len as f64 / n as f64, start.elapsed().as_secs_f64());
    }
    println!();
    for s in samples {
        println!("{s}");
    }
    Ok(())
}
