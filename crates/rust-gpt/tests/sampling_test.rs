use rust_gpt::inference::{generate, generate_with};
use rust_gpt::model::{Gpt, GptConfig};
use rust_gpt::sampling::{Penalties, Sampler};
use rust_gpt::Error;
use rust_math::Rng;

const LOGITS: [f64; 5] = [1.0, 3.0, 2.0, 3.0, -1.0];

fn frequencies(s: &Sampler, n: usize) -> Vec<f64> {
    let mut rng = Rng::new(7);
    let mut counts = vec![0usize; LOGITS.len()];
    for _ in 0..n {
        counts[s.sample(&LOGITS, &mut rng).unwrap()] += 1;
    }
    counts.into_iter().map(|c| c as f64 / n as f64).collect()
}

fn softmax(x: &[f64], t: f64) -> Vec<f64> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| ((v - m) / t).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|v| v / z).collect()
}

#[test]
fn greedy_picks_first_maximum() {
    let s = Sampler::greedy();
    assert_eq!(s.probabilities(&LOGITS).unwrap(), [0.0, 1.0, 0.0, 0.0, 0.0]);
    assert_eq!(s.sample(&LOGITS, &mut Rng::new(0)).unwrap(), 1);
    assert_eq!(Sampler::top_k(1, 1.0).sample(&LOGITS, &mut Rng::new(0)).unwrap(), 1);
}

#[test]
fn temperature_matches_softmax() {
    for t in [0.5, 1.0, 2.0] {
        let p = Sampler::temperature(t).probabilities(&LOGITS).unwrap();
        for (a, b) in p.iter().zip(softmax(&LOGITS, t)) {
            assert!((a - b).abs() < 1e-12);
        }
        let freq = frequencies(&Sampler::temperature(t), 50_000);
        for (f, q) in freq.iter().zip(&p) {
            assert!((f - q).abs() < 0.01, "t={t}: {freq:?} vs {p:?}");
        }
    }
    assert_eq!(Sampler::default(), Sampler::temperature(1.0));
}

#[test]
fn top_k_and_top_p_filter() {
    // top-2 keeps ids 1 and 3 (both logit 3), renormalised to ½ each
    let p = Sampler::top_k(2, 1.0).probabilities(&LOGITS).unwrap();
    assert_eq!(p, [0.0, 0.5, 0.0, 0.5, 0.0]);
    let freq = frequencies(&Sampler::top_k(2, 1.0), 10_000);
    assert_eq!(freq[0] + freq[2] + freq[4], 0.0);

    // top-p: one 3 holds ~0.40 of the mass, both 3s ~0.79; p = 0.6 needs exactly two
    let full = softmax(&LOGITS, 1.0);
    assert!(full[1] < 0.6 && full[1] + full[3] >= 0.6, "{full:?}");
    let p = Sampler::top_p(0.6, 1.0).probabilities(&LOGITS).unwrap();
    assert_eq!(p.iter().filter(|&&x| x > 0.0).count(), 2);
    // p = 1 keeps everything, a tiny p keeps only the best
    assert!(Sampler::top_p(1.0, 1.0).probabilities(&LOGITS).unwrap().iter().all(|&x| x > 0.0));
    assert_eq!(Sampler::top_p(1e-9, 1.0).sample(&LOGITS, &mut Rng::new(1)).unwrap(), 1);
    // combined: top-k 3 then top-p
    let both = Sampler { temperature: 1.0, top_k: Some(3), top_p: Some(0.99) };
    let p = both.probabilities(&LOGITS).unwrap();
    assert_eq!((p[0], p[4]), (0.0, 0.0));
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(Sampler::top_k(10, 1.0).probabilities(&LOGITS).is_ok(), "k larger than vocab");
}

#[test]
fn top_k_equals_a_full_sort() {
    // many ties: equal logits keep the lower id
    let mut rng = Rng::new(7);
    let logits: Vec<f32> = (0..500).map(|_| (rng.next_f64() * 20.0).floor() as f32).collect();
    let mut order: Vec<usize> = (0..500).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a])); // stable
    for k in [1, 2, 37, 250, 499, 500, 501] {
        let p = Sampler::top_k(k, 1.0).probabilities(&logits).unwrap();
        let mut kept: Vec<usize> = (0..500).filter(|&i| p[i] > 0.0).collect();
        let mut expected = order[..k.min(500)].to_vec();
        kept.sort_unstable();
        expected.sort_unstable();
        assert_eq!(kept, expected, "k = {k}");
    }
}

#[test]
fn sampler_validation() {
    for s in [
        Sampler::temperature(-1.0),
        Sampler::temperature(f64::NAN),
        Sampler::top_k(0, 1.0),
        Sampler::top_p(0.0, 1.0),
        Sampler::top_p(1.5, 1.0),
    ] {
        assert!(matches!(s.validate(), Err(Error::Config(_))), "{s:?}");
        assert!(s.sample(&LOGITS, &mut Rng::new(0)).is_err());
    }
    let ok = Sampler::default();
    assert!(matches!(ok.sample::<f64>(&[], &mut Rng::new(0)), Err(Error::Config(_))));
    assert!(matches!(ok.sample(&[1.0, f64::NAN], &mut Rng::new(0)), Err(Error::Config(_))));
}

#[test]
fn generation() {
    let gpt = Gpt::<f32>::new(GptConfig { dropout: 0.2, ..GptConfig::tiny(11, 4) }).unwrap();
    let mut rng = Rng::new(3);
    let out = generate(&gpt, &[1, 2], 10, &Sampler::greedy(), &mut rng).unwrap();
    assert_eq!(out.len(), 12, "prompt + new tokens, past the 4-token context");
    assert_eq!(&out[..2], &[1, 2]);
    assert!(out.iter().all(|&id| id < 11));
    assert!(gpt.is_training(), "previous mode restored");
    // greedy decoding ignores dropout and randomness: deterministic
    let again = generate(&gpt, &[1, 2], 10, &Sampler::greedy(), &mut Rng::new(99)).unwrap();
    assert_eq!(out, again);

    let mut streamed = Vec::new();
    let full = generate_with(&gpt, &[5], 3, &Sampler::temperature(1.0), &mut rng, |id| streamed.push(id)).unwrap();
    assert_eq!(streamed, full[1..]);
    assert_eq!(generate(&gpt, &[5], 0, &Sampler::greedy(), &mut rng).unwrap(), [5]);

    assert!(matches!(generate(&gpt, &[], 3, &Sampler::greedy(), &mut rng), Err(Error::Config(_))));
    assert!(matches!(generate(&gpt, &[1], 3, &Sampler::top_k(0, 1.0), &mut rng), Err(Error::Config(_))));
    assert!(matches!(generate(&gpt, &[11], 3, &Sampler::greedy(), &mut rng), Err(Error::Math(_))));
    gpt.set_training(false);
    let _ = generate(&gpt, &[11], 1, &Sampler::greedy(), &mut rng);
    assert!(!gpt.is_training(), "mode restored even after an error");
}

/// The reference draw: [`Sampler::probabilities_reference`], walked over all ids.
fn sample_reference(s: &Sampler, logits: &[f32], rng: &mut Rng) -> usize {
    let probs = s.probabilities_reference(logits).unwrap();
    let mut r = rng.next_f64();
    let mut last = 0;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last = i;
            if r < p {
                return i;
            }
            r -= p;
        }
    }
    last
}

/// Logits shaped like a language model's: a few high ones, a long low tail, plus the
/// awkward cases (−∞ from a limited vocabulary, ties, ±0, a wide spread).
fn lm_logits(rng: &mut Rng, n: usize, case: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n).map(|_| (rng.next_f64() * 8.0 - 4.0) as f32).collect();
    for x in v.iter_mut().take(n / 50) {
        *x += 12.0 * rng.next_f64() as f32;
    }
    match case {
        1 => v.iter_mut().enumerate().filter(|(i, _)| i % 3 != 0).for_each(|(_, x)| *x = f32::NEG_INFINITY),
        2 => v.iter_mut().for_each(|x| *x = (*x * 2.0).round() / 2.0), // many ties
        3 if n >= 2 => {
            v[0] = 0.0;
            v[1] = -0.0;
            v.iter_mut().skip(2).for_each(|x| *x = -x.abs());
        }
        4 => v.iter_mut().enumerate().for_each(|(i, x)| *x *= if i % 2 == 0 { 30.0 } else { 0.01 }),
        5 => v.iter_mut().for_each(|x| *x = f32::NEG_INFINITY),
        6 => v[n / 2] = f32::INFINITY,
        _ => {}
    }
    v
}

/// `f64` logits that are not `f32` values (and repeats among them) take the fast path's
/// general sort, not the packed one: still the reference's bits.
#[test]
fn full_precision_logits_equal_the_reference() {
    let mut rng = Rng::new(5);
    let samplers = [Sampler::top_p(0.8, 0.7), Sampler::top_p(1.0, 1.0), Sampler::temperature(0.3), Sampler::top_k(20, 0.7)];
    for case in 0..7 {
        let logits: Vec<f64> = lm_logits(&mut rng, 4096, case).iter().enumerate().map(|(i, &x)| f64::from(x) + (i % 7) as f64 * 1e-9).collect();
        for s in &samplers {
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&s.probabilities(&logits).unwrap()), bits(&s.probabilities_reference(&logits).unwrap()), "case {case}, {s:?}");
        }
    }
}

/// The fast path gives the reference's bits: probabilities and draws, for every filter.
#[test]
fn probabilities_and_draws_equal_the_reference() {
    let mut rng = Rng::new(11);
    let samplers = [
        Sampler::top_p(0.8, 0.7),
        Sampler::top_p(0.95, 1.0),
        Sampler::top_p(1.0, 1.0),
        Sampler::top_p(0.999_999_999, 0.3),
        Sampler::top_p(0.5, 0.01),
        Sampler::temperature(1.0),
        Sampler::temperature(0.05),
        Sampler::temperature(20.0),
        Sampler::top_k(1, 1.0),
        Sampler::top_k(20, 0.7),
        Sampler::top_k(5000, 0.7),
        Sampler { temperature: 0.7, top_k: Some(20), top_p: Some(0.8) },
        Sampler { temperature: 2.0, top_k: Some(3000), top_p: Some(0.99) },
        Sampler::greedy(),
    ];
    for case in 0..7 {
        for n in [1usize, 2, 37, 4096] {
            let logits = lm_logits(&mut rng, n, case);
            for s in &samplers {
                let (fast, slow) = (s.probabilities(&logits).unwrap(), s.probabilities_reference(&logits).unwrap());
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&fast), bits(&slow), "case {case}, n {n}, {s:?}");
                let (mut a, mut b) = (Rng::new(case as u64), Rng::new(case as u64));
                for _ in 0..20 {
                    assert_eq!(s.sample(&logits, &mut a).unwrap(), sample_reference(s, &logits, &mut b), "case {case}, n {n}, {s:?}");
                }
            }
        }
    }
}

/// Values worked out by hand: repetition divides positive and multiplies other logits of the
/// distinct tokens in its window, presence subtracts once per distinct token, −∞ stays −∞,
/// ids outside the logits are ignored; repetition comes first.
#[test]
fn penalties_follow_the_rules() {
    let inf = f64::NEG_INFINITY;
    let logits = [2.0, -1.0, 0.5, inf, 3.0];
    let generated = [0, 1, 1, 3, 9];
    let run = |p: Penalties| {
        let mut l = logits;
        p.apply(&mut l, &generated);
        l
    };
    assert_eq!(run(Penalties::NONE), logits);
    assert!(Penalties::NONE.is_none() && Penalties::default() == Penalties::NONE);
    assert_eq!(run(Penalties { repetition: 2.0, ..Penalties::NONE }), [1.0, -2.0, 0.5, inf, 3.0]);
    // a window of 2 holds only ids 3 and 9
    assert_eq!(run(Penalties { repetition: 2.0, window: 2, ..Penalties::NONE }), logits);
    assert_eq!(run(Penalties { presence: 0.5, ..Penalties::NONE }), [1.5, -1.5, 0.5, inf, 3.0]);
    assert_eq!(run(Penalties { repetition: 2.0, window: 256, presence: 0.5 }), [0.5, -2.5, 0.5, inf, 3.0]);
    // f32 follows the same rule in f32
    let mut l32 = [2.0f32, -1.0, 0.5];
    Penalties { repetition: 1.5, window: 8, presence: 0.25 }.apply(&mut l32, &[0, 1]);
    assert_eq!(l32, [2.0f32 / 1.5 - 0.25, -1.5f32 - 0.25, 0.5]);
    for bad in [
        Penalties { repetition: 0.0, ..Penalties::NONE },
        Penalties { repetition: -1.0, ..Penalties::NONE },
        Penalties { repetition: f64::NAN, ..Penalties::NONE },
        Penalties { repetition: f64::INFINITY, ..Penalties::NONE },
        Penalties { window: 0, ..Penalties::NONE },
        Penalties { presence: f64::NAN, ..Penalties::NONE },
        Penalties { presence: f64::NEG_INFINITY, ..Penalties::NONE },
    ] {
        assert!(matches!(bad.validate(), Err(Error::Config(_))), "{bad:?}");
    }
    assert!(Penalties { repetition: 1.3, window: 1, presence: -0.5 }.validate().is_ok());
}
