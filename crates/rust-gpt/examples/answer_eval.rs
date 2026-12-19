//! Exact-answer test of a chat model: every question is answered greedily in a fresh
//! conversation and must equal the expected answer. Prints the score per kind and the wrong answers.
//!
//! `cargo run -p rust-gpt --release --example answer_eval -- models/own data/kk/own/test.jsonl`
//!
//! The file holds {"kind": TEXT, "question": TEXT, "answer": TEXT} lines (`scripts/own_corpus.py`).

use rust_gpt::chat::{chat_ids, reply_prompt, reply_with, Message};
use rust_gpt::dataset::json;
use rust_gpt::inference::Decoder;
use rust_gpt::sampling::Sampler;
use rust_gpt::tokenizer::Tokenizer;
use rust_gpt::{checkpoint, Error, Result};
use rust_math::Rng;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, files @ ..] = &args[..] else { return Err(Error::Config("usage: answer_eval MODEL FILE.jsonl [FILE.jsonl ...]".into())) };
    let (gpt, tokenizer) = checkpoint::load::<f32>(dir)?;
    let ids = chat_ids(&tokenizer)?;
    let mut decoder = Decoder::new(&gpt);
    let mut rng = Rng::new(0);
    for file in files {
        let mut kinds: Vec<(String, usize, usize)> = Vec::new();
        let mut wrong = Vec::new();
        for (n, line) in std::fs::read_to_string(file)?.lines().enumerate() {
            let item = json::parse(line).map_err(|e| Error::Data(format!("{file}:{}: {e}", n + 1)))?;
            let field = |k: &str| item.get(k).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| Error::Data(format!("{file}:{}: no \"{k}\"", n + 1)));
            let (kind, question, answer) = (field("kind")?, field("question")?, field("answer")?);
            let prompt = reply_prompt(&tokenizer, &[Message::user(question.as_str())])?;
            let tokens = reply_with(&mut decoder, ids, &prompt, 100, &Sampler::greedy(), &mut rng, |_| {})?;
            let got = tokenizer.decode(&tokens)?.trim().to_string();
            let i = kinds.iter().position(|k| k.0 == kind).unwrap_or_else(|| {
                kinds.push((kind.clone(), 0, 0));
                kinds.len() - 1
            });
            kinds[i].2 += 1;
            if got == answer {
                kinds[i].1 += 1;
            } else {
                wrong.push(format!("[{kind}] {question}\n    expected: {answer}\n    got:      {got}"));
            }
        }
        let (right, all) = kinds.iter().fold((0, 0), |s, k| (s.0 + k.1, s.1 + k.2));
        println!("{dir}  {file}: {right}/{all} exact");
        for (kind, right, all) in &kinds {
            println!("  {kind}: {right}/{all}");
        }
        println!("{}\n", wrong.join("\n"));
    }
    Ok(())
}
