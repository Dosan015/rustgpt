//! Does a chat model use the question? Scores the replies of held-out conversations after
//! their own question and after another conversation's question. A model that only imitates the
//! style of replies gives both the same loss; the gap (nats per token or per character) is what
//! it takes from the question. The logged `val` of `rustgpt sft` cannot show this.
//!
//! `cargo run -p rust-gpt --release --example chat_gain -- data/kk/chat/chat.jsonl 400 models/a models/b`
//!
//! The conversations are one question and one reply of limited length (in characters, so every
//! model gets the same ones), spread evenly over the last 9% of the file: `sft` keeps the last
//! 10% of the tokens for validation. `--all` as the first argument takes them from the whole file
//! (one that holds only held-out conversations, e.g. `data/kk/chat/chat-val.jsonl` of `rustgpt clean --val`,
//! for models fine-tuned on its `chat-train.jsonl`).

use rust_gpt::chat::{load_conversations, reply_prompt, Message, Role};
use rust_gpt::eval::{GptScorer, Scorer};
use rust_gpt::tokenizer::Tokenizer;
use rust_gpt::{checkpoint, Error, Result};

const QUESTION_CHARS: usize = 150;
const REPLY_CHARS: std::ops::RangeInclusive<usize> = 20..=450;
/// With `--all`: shorter, and mostly Cyrillic, so that they fit 256 tokens of any vocabulary.
const SHORT_REPLY_CHARS: std::ops::RangeInclusive<usize> = 20..=300;

fn mostly_cyrillic(text: &str) -> bool {
    let cyrillic = text.chars().filter(|c| ('\u{400}'..='\u{4ff}').contains(c)).count();
    3 * cyrillic >= 2 * text.chars().count()
}

/// Held-out question–reply pairs without repeated questions or replies.
fn held_out(conversations: &[Vec<Message>], all: bool, n: usize) -> Vec<(String, String)> {
    let chars = |c: &[Message]| c.iter().map(|m| m.content.chars().count()).sum::<usize>();
    let total: usize = conversations.iter().map(|c| chars(c)).sum();
    let (mut seen_chars, mut seen) = (0, std::collections::HashSet::new());
    let mut pairs = Vec::new();
    for c in conversations {
        let held = seen_chars as f64 >= if all { 0.0 } else { 0.91 * total as f64 };
        seen_chars += chars(c);
        let [q, a] = &c[..] else { continue };
        let fits = q.role == Role::User && a.role == Role::Assistant && q.content.chars().count() <= QUESTION_CHARS && if all { SHORT_REPLY_CHARS } else { REPLY_CHARS }.contains(&a.content.chars().count())
            && (!all || (mostly_cyrillic(&q.content) && mostly_cyrillic(&a.content)));
        if held && fits && !seen.contains(&q.content) && !seen.contains(&a.content) {
            seen.extend([q.content.clone(), a.content.clone()]);
            pairs.push((q.content.clone(), a.content.clone()));
        }
    }
    let n = n.min(pairs.len());
    (0..n).map(|i| pairs[i * pairs.len() / n].clone()).collect()
}

/// Mean and its standard error.
fn mean(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    (m, (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n).sqrt())
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let all = args.first().is_some_and(|a| a == "--all");
    if all {
        args.remove(0);
    }
    let usage = || Error::Config("usage: chat_gain [--all] FILE.jsonl N MODEL [MODEL ...]".into());
    let [data, n, models @ ..] = &args[..] else { return Err(usage()) };
    let n: usize = n.parse().map_err(|_| usage())?;
    let pairs = held_out(&load_conversations(data)?, all, n);
    if pairs.len() < 2 || models.is_empty() {
        return Err(usage());
    }
    println!("{} held-out conversations; reply loss after its own / another question", pairs.len());
    for dir in models {
        let (gpt, tokenizer) = checkpoint::load::<f32>(dir)?;
        let end = rust_gpt::chat::chat_ids(&tokenizer)?.end;
        let mut scorer = GptScorer::new(&gpt);
        // rows: own and other loss per token, then per character
        let mut rows: [Vec<f64>; 4] = Default::default();
        for (i, (question, answer)) in pairs.iter().enumerate() {
            let mut reply = tokenizer.encode(answer)?;
            reply.push(end);
            let other = &pairs[(i + 1) % pairs.len()].0;
            let requests = [question, other].map(|q| reply_prompt(&tokenizer, &[Message::user(q.as_str())]).map(|p| (p, reply.clone())));
            let [own, other] = requests;
            let requests = [own?, other?];
            if requests.iter().any(|(p, r)| p.len() + r.len() > scorer.window() + 1) {
                return Err(Error::Config(format!("{dir}: conversation {i} does not fit the context")));
            }
            for (k, lp) in scorer.logprobs(&requests)?.iter().enumerate() {
                let loss = -lp.iter().sum::<f64>();
                rows[k].push(loss / reply.len() as f64);
                rows[2 + k].push(loss / answer.chars().count() as f64);
            }
        }
        println!("{dir}");
        for (unit, r) in [("token", &rows[..2]), ("char", &rows[2..])] {
            let gain: Vec<f64> = r[0].iter().zip(&r[1]).map(|(a, b)| b - a).collect();
            let (g, se) = mean(&gain);
            let better = gain.iter().filter(|&&g| g > 0.0).count();
            println!("  nats/{unit:<5}  own {:.3}  other {:.3}  gain {g:.3} ± {se:.3}  own better {better}/{}", mean(&r[0]).0, mean(&r[1]).0, gain.len());
        }
    }
    Ok(())
}
