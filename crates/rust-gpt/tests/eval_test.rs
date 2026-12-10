//! Zero-shot benchmarks (`rust_gpt::eval`): file formats, the four scoring rules, the
//! neutral-prompt cache, windows, unencodable characters and the CPU scorer.

use std::path::PathBuf;

use rust_gpt::eval::{
    evaluate_mc, evaluate_text, load_belebele, load_sib200, report_mc, GptScorer, McItem, McTask, Scorer, RULES, SIB200_TOPICS,
};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{CharTokenizer, Tokenizer};
use rust_gpt::Error;

fn temp(name: &str, content: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("rustgpt-eval-{name}-{}", std::process::id()));
    std::fs::write(&p, content).unwrap();
    p
}

#[test]
fn belebele_and_sib200_files_are_read() {
    let line = |n: &str, p: &str| {
        format!(r#"{{"flores_passage":" {p} ","question":"Не?","mc_answer1":"а","mc_answer2":"б","mc_answer3":"в","mc_answer4":"г","correct_answer_num":{n}}}"#)
    };
    let p = temp("bb", &format!("{}\n\n{}\n{}\n", line("\"2\"", "Мәтін."), line("4", "Басқа."), line("1", "Мәтін.")));
    let (task, passages) = load_belebele(&p).unwrap();
    assert_eq!(passages, ["Мәтін.", "Басқа."]);
    assert_eq!(task.neutral, "Жауап:");
    assert_eq!(task.items[0], McItem { context: "Мәтін.\nСұрақ: Не?\nЖауап:".into(), choices: vec![" а".into(), " б".into(), " в".into(), " г".into()], answer: 1 });
    assert_eq!(task.items.iter().map(|i| i.answer).collect::<Vec<_>>(), [1, 3, 0]);
    for (bad, at) in [(line("5", "x"), 1), (line("\"x\"", "x"), 1), ("{".to_string(), 1), (r#"{"question":"q"}"#.to_string(), 1)] {
        let p = temp("bb-bad", &format!("{}\n{bad}\n", line("1", "x")));
        assert!(matches!(load_belebele(&p), Err(Error::Parse { line, .. }) if line == at + 1), "{bad}");
    }

    let p = temp("sib", "index_id\tcategory\ttext\n7\ttravel\t Сапар. \n8\tgeography\tТау\n");
    let task = load_sib200(&p).unwrap();
    assert_eq!(task.items.len(), 2);
    assert_eq!(task.items[0].context, "Сапар.\nТақырыбы:");
    assert_eq!(task.items[0].choices.len(), 7);
    assert_eq!(task.items[0].choices[1], format!(" {}", SIB200_TOPICS[1].1));
    assert_eq!((task.items[0].answer, task.items[1].answer), (1, 6));
    for bad in ["index_id\tcategory\ttext\n1\tcooking\tx\n", "index_id\tcategory\ttext\n1\ttravel\n"] {
        assert!(matches!(load_sib200(temp("sib-bad", bad)), Err(Error::Parse { line: 2, .. })), "{bad}");
    }
    assert!(matches!(load_belebele("/no/such/file"), Err(Error::Io(_))));
}

/// A scorer whose log-probability of token `x` is `-(x + 1)` (after a context ending with
/// the neutral marker `n`: `-1` for every token), recording the requests.
struct Fake {
    window: usize,
    neutral_last: usize,
    calls: Vec<(Vec<usize>, Vec<usize>)>,
}

impl Scorer for Fake {
    fn window(&self) -> usize {
        self.window
    }

    fn logprobs(&mut self, requests: &[(Vec<usize>, Vec<usize>)]) -> rust_gpt::Result<Vec<Vec<f64>>> {
        self.calls.extend(requests.iter().cloned());
        Ok(requests
            .iter()
            .map(|(c, x)| {
                assert!(!c.is_empty() && !x.is_empty() && c.len() + x.len() <= self.window + 1);
                let neutral = *c.last().unwrap() == self.neutral_last && c.len() == 1;
                x.iter().map(|&t| if neutral { -1.0 } else { -(t as f64 + 1.0) }).collect()
            })
            .collect())
    }
}

#[test]
fn the_four_rules_pick_as_defined() {
    // ids: chars sorted: ' ' 0, 'N' 1, 'a' 2, 'b' 3, 'c' 4, 'q' 5, 'z' 6
    let tok = CharTokenizer::from_text(" Nabcqz");
    let item = |choices: &[&str], answer| McItem { context: "q".into(), choices: choices.iter().map(|c| c.to_string()).collect(), answer };
    // " a" = [0, 2]: sum -4, per token -2, per char -2, pmi -4 + 2 = -2
    // " zz" = [0, 6, 6]: sum -15, per token -5, per char -5, pmi -12
    // " bbb" = [0, 3, 3, 3]: sum -13, per token -3.25, per char -3.25, pmi -9
    let task = McTask { name: "t".into(), items: vec![item(&[" zz", " bbb", " a"], 2), item(&[" bbb", " zz"], 0)], neutral: "N".into() };
    let mut fake = Fake { window: 8, neutral_last: 1, calls: Vec::new() };
    let mut seen = 0;
    let r = evaluate_mc(&task, &tok, &mut fake, |done, total| {
        seen = done;
        assert_eq!(total, 2);
    })
    .unwrap();
    assert_eq!(seen, 2);
    assert_eq!((r.items, r.choices, r.answers.clone()), (2, 3, vec![1, 0, 1]));
    for (i, rule) in RULES.iter().enumerate() {
        // " a" wins the first item under every rule; " bbb" beats " zz" in the second
        assert_eq!(r.rules[i].correct, 2, "{rule}");
        assert_eq!(r.rules[i].predicted, [1, 0, 1], "{rule}");
    }
    assert_eq!(r.accuracy(0), (1.0, 0.0));
    assert_eq!(r.majority(), 0.5);
    // each continuation is scored after the neutral prompt once
    let neutral_calls = fake.calls.iter().filter(|(c, _)| c == &vec![1]).count();
    assert_eq!(neutral_calls, 3);
    assert!(report_mc(&r).contains("pmi") && report_mc(&r).contains("majority 50.0%"));

    // a tie goes to the first choice; a wrong answer index is refused
    let tied = McTask { name: "t".into(), items: vec![item(&[" a", " a"], 1)], neutral: "N".into() };
    let r = evaluate_mc(&tied, &tok, &mut Fake { window: 8, neutral_last: 1, calls: Vec::new() }, |_, _| {}).unwrap();
    assert_eq!(r.rules[0].predicted, [1, 0]);
    assert_eq!(r.rules[0].correct, 0);
    let wrong = McTask { name: "t".into(), items: vec![item(&[" a"], 1)], neutral: "N".into() };
    assert!(matches!(evaluate_mc(&wrong, &tok, &mut Fake { window: 8, neutral_last: 1, calls: Vec::new() }, |_, _| {}), Err(Error::Config(_))));
}

#[test]
fn contexts_are_cut_to_the_window_and_unknown_characters_dropped() {
    let tok = CharTokenizer::from_text(" Nabcqz\n");
    // context of 10 tokens, window 4: the model reads at most 4 tokens before the last one
    let task = McTask { name: "t".into(), items: vec![McItem { context: "qaqaqaqaqa".into(), choices: vec![" ab".into()], answer: 0 }], neutral: "N".into() };
    let mut fake = Fake { window: 4, neutral_last: 1, calls: Vec::new() };
    evaluate_mc(&task, &tok, &mut fake, |_, _| {}).unwrap();
    assert_eq!(fake.calls[0].0, tok.encode("qa").unwrap(), "the last tokens of the context");
    // a continuation longer than the window is an error
    let long = McTask { name: "t".into(), items: vec![McItem { context: "q".into(), choices: vec![" abcab".into()], answer: 0 }], neutral: "N".into() };
    assert!(matches!(evaluate_mc(&long, &tok, &mut Fake { window: 4, neutral_last: 1, calls: Vec::new() }, |_, _| {}), Err(Error::Config(_))));
    // "ж" and "😀" are not in the vocabulary
    let odd = McTask { name: "t".into(), items: vec![McItem { context: "qж😀".into(), choices: vec![" aж".into()], answer: 0 }], neutral: "N".into() };
    let r = evaluate_mc(&odd, &tok, &mut Fake { window: 8, neutral_last: 1, calls: Vec::new() }, |_, _| {}).unwrap();
    assert_eq!(r.dropped_chars, 3);

    // texts: every token scored exactly once, after "\n" or the previous tokens
    let mut fake = Fake { window: 4, neutral_last: 99, calls: Vec::new() };
    let texts = vec!["abcabcab".to_string(), "zж".to_string()];
    let r = evaluate_text(&texts, &tok, &mut fake, |_, _| {}).unwrap();
    assert_eq!((r.texts, r.chars, r.tokens, r.dropped_chars), (2, 9, 9, 1));
    let scored: Vec<usize> = fake.calls.iter().flat_map(|(_, x)| x.clone()).collect();
    let all: Vec<usize> = texts.iter().flat_map(|t| tok.encode(&t.replace('ж', "")).unwrap()).collect();
    assert_eq!(scored, all);
    let nl = tok.encode("\n").unwrap();
    assert_eq!(fake.calls[0].0, nl);
    assert_eq!(fake.calls.iter().filter(|(c, _)| *c == nl).count(), 2, "each text starts after a newline");
    let expected: f64 = all.iter().map(|&t| t as f64 + 1.0).sum();
    assert!((r.nats - expected).abs() < 1e-9);
    assert!((r.nats_per_char() - expected / 9.0).abs() < 1e-12);
    assert!(matches!(evaluate_text(&[String::new()], &tok, &mut fake, |_, _| {}), Err(Error::Config(_))));
}

#[test]
fn the_cpu_scorer_gives_the_model_log_probabilities_for_any_batch() {
    let config = GptConfig { vocab_size: 11, block_size: 12, n_layer: 2, n_head: 2, n_embd: 16, dropout: 0.3, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 5, moe: None };
    let gpt = Gpt::<f32>::new(config).unwrap();
    let mut scorer = GptScorer::new(&gpt); // also turns dropout off
    assert_eq!(scorer.window(), 12);
    let requests: Vec<(Vec<usize>, Vec<usize>)> = vec![
        (vec![1, 2, 3, 4, 5, 6, 7], vec![8, 9, 10]),
        (vec![3], vec![2]),
        (vec![4, 4], vec![1, 0, 9, 9]),
        (vec![10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0], vec![5, 6]),
    ];
    let batched = scorer.logprobs(&requests).unwrap();
    for (r, got) in requests.iter().zip(&batched) {
        let alone = scorer.logprobs(std::slice::from_ref(r)).unwrap();
        // the reference: one unpadded forward pass and a log-softmax in f64
        let input: Vec<usize> = r.0.iter().chain(&r.1[..r.1.len() - 1]).copied().collect();
        let logits = gpt.forward(&input, 1).unwrap();
        let logits = logits.value();
        let rows = logits.as_slice();
        let want: Vec<f64> = (0..r.1.len())
            .map(|j| {
                let row = &rows[(r.0.len() - 1 + j) * 11..][..11];
                let max = row.iter().copied().fold(f32::MIN, f32::max) as f64;
                let z: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
                row[r.1[j]] as f64 - max - z.ln()
            })
            .collect();
        for ((a, b), c) in got.iter().zip(&alone[0]).zip(&want) {
            assert!((a - c).abs() < 1e-5 && (b - c).abs() < 1e-5, "{a} {b} {c}");
        }
    }
}
