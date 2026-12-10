use rust_grad::optim::{AdamW, Optimizer, Sgd};
use rust_grad::Var;
use rust_math::{MathError, Tensor};

fn param(data: &[f64]) -> Var<f64> {
    Var::param(Tensor::new([data.len()], data.to_vec()).unwrap())
}

/// loss = Σ p² / 2 → grad = p
fn grad_is_value(p: &Var<f64>) {
    p.mul(p).unwrap().sum().unwrap().scale(0.5).backward().unwrap();
}

#[test]
fn sgd_plain_step() -> Result<(), MathError> {
    let p = param(&[1.0, -2.0]);
    let mut opt = Sgd::new(vec![p.clone()], 0.1)?;
    grad_is_value(&p);
    opt.step()?;
    assert_eq!(p.value().as_slice(), &[0.9, -1.8]);
    opt.zero_grad();
    assert!(p.grad().is_none());
    opt.step()?; // no gradient → untouched
    assert_eq!(p.value().as_slice(), &[0.9, -1.8]);
    assert_eq!(opt.learning_rate(), 0.1);
    Ok(())
}

#[test]
fn sgd_momentum_and_weight_decay() -> Result<(), MathError> {
    // constant gradient 1: v₁ = 1, v₂ = 0.9 + 1 = 1.9
    let p = param(&[0.0]);
    let mut opt = Sgd::new(vec![p.clone()], 1.0)?.with_momentum(0.9)?;
    for expected in [-1.0, -2.9] {
        p.sum()?.backward()?;
        opt.step()?;
        opt.zero_grad();
        assert!((p.item()? - expected).abs() < 1e-12, "{}", p.item()?);
    }
    // weight decay adds wd·p to the gradient: g = 0 + 0.5·2 = 1 → p = 2 − 0.1
    let q = param(&[2.0]);
    let mut opt = Sgd::new(vec![q.clone()], 0.1)?.with_weight_decay(0.5)?;
    q.scale(0.0).sum()?.backward()?;
    opt.step()?;
    assert!((q.item()? - 1.9).abs() < 1e-12);
    Ok(())
}

#[test]
fn adamw_first_step_has_size_lr() -> Result<(), MathError> {
    // With bias correction the first Adam step is lr·g/|g| (up to ε), whatever |g| is.
    let p = param(&[3.0, -0.001, 50.0]);
    let mut opt = AdamW::new(vec![p.clone()], 0.01)?.with_weight_decay(0.0)?;
    grad_is_value(&p);
    opt.step()?;
    assert_eq!(opt.steps(), 1);
    let v = p.value();
    for (after, before) in v.iter().zip([3.0, -0.001, 50.0]) {
        let moved = before - after;
        assert!((moved - 0.01 * f64::signum(before)).abs() < 1e-6, "moved {moved}");
    }
    Ok(())
}

#[test]
fn adamw_decoupled_weight_decay() -> Result<(), MathError> {
    // Zero gradient: Adam part is 0, only decay acts: p ← p·(1 − lr·wd)
    let p = param(&[10.0]);
    let mut opt = AdamW::new(vec![p.clone()], 0.1)?.with_weight_decay(0.5)?;
    p.scale(0.0).sum()?.backward()?;
    opt.step()?;
    assert!((p.item()? - 10.0 * (1.0 - 0.05)).abs() < 1e-9);
    Ok(())
}

#[test]
fn adamw_minimises_a_quadratic() -> Result<(), MathError> {
    let p = param(&[5.0, -3.0]);
    let mut opt = AdamW::new(vec![p.clone()], 0.1)?.with_betas(0.9, 0.99)?.with_eps(1e-8)?;
    for _ in 0..500 {
        grad_is_value(&p);
        opt.step()?;
        opt.zero_grad();
    }
    assert!(p.value().iter().all(|v| v.abs() < 1e-2), "{}", p.value());
    opt.set_learning_rate(0.0)?;
    assert_eq!(opt.learning_rate(), 0.0);
    Ok(())
}

#[test]
fn hyperparameter_validation() {
    let p = || vec![param(&[1.0])];
    let bad = |r: Result<(), MathError>| assert!(matches!(r, Err(MathError::InvalidArgument { .. })));
    bad(Sgd::new(p(), -1.0).map(|_| ()));
    bad(Sgd::new(p(), f64::NAN).map(|_| ()));
    bad(Sgd::new(p(), 0.1).unwrap().with_momentum(1.0).map(|_| ()));
    bad(Sgd::new(p(), 0.1).unwrap().with_weight_decay(-0.1).map(|_| ()));
    bad(Sgd::new(p(), 0.1).unwrap().set_learning_rate(f64::INFINITY));
    bad(AdamW::new(p(), -1.0).map(|_| ()));
    bad(AdamW::new(p(), 0.1).unwrap().with_betas(0.9, 1.0).map(|_| ()));
    bad(AdamW::new(p(), 0.1).unwrap().with_betas(-0.1, 0.9).map(|_| ()));
    bad(AdamW::new(p(), 0.1).unwrap().with_eps(-1.0).map(|_| ()));
    bad(AdamW::new(p(), 0.1).unwrap().with_weight_decay(f64::NAN).map(|_| ()));
    bad(AdamW::new(p(), 0.1).unwrap().set_learning_rate(-0.5));
    let mut s = Sgd::new(p(), 0.1).unwrap();
    s.set_learning_rate(0.2).unwrap();
    assert_eq!(s.learning_rate(), 0.2);
}

#[test]
fn clip_grad_norm_scales_globally() -> Result<(), MathError> {
    use rust_grad::optim::clip_grad_norm;
    // grads [3, 4] and [12] → global norm 13
    let a = param(&[3.0, 4.0]);
    let b = param(&[12.0]);
    grad_is_value(&a);
    grad_is_value(&b);
    let untouched = param(&[1.0]); // no gradient
    let norm = clip_grad_norm(&[a.clone(), b.clone(), untouched.clone()], 6.5)?;
    assert!((norm - 13.0).abs() < 1e-12);
    let ga = a.grad().unwrap();
    assert!((ga.as_slice()[0] - 1.5).abs() < 1e-9 && (ga.as_slice()[1] - 2.0).abs() < 1e-9);
    assert!((b.grad().unwrap().as_slice()[0] - 6.0).abs() < 1e-9);
    assert!(untouched.grad().is_none());
    // below the threshold: unchanged
    let n2 = clip_grad_norm(std::slice::from_ref(&a), 100.0)?;
    assert!((n2 - 2.5).abs() < 1e-9);
    assert!((a.grad().unwrap().as_slice()[1] - 2.0).abs() < 1e-9);
    assert!(matches!(clip_grad_norm(&[a], -1.0), Err(MathError::InvalidArgument { .. })));
    Ok(())
}

#[test]
fn adamw_state_roundtrip_continues_exactly() -> Result<(), MathError> {
    use rust_grad::optim::AdamWState;
    let (a, unused) = (param(&[3.0, -4.0]), param(&[1.0]));
    let mut opt = AdamW::new(vec![a.clone(), unused.clone()], 0.1)?;
    for _ in 0..3 {
        grad_is_value(&a);
        opt.step()?;
        opt.zero_grad();
    }
    let state = opt.state();
    assert_eq!(state.steps, 3);
    assert!(state.moments[0].is_some() && state.moments[1].is_none());

    let b = param(a.value().as_slice());
    let mut resumed = AdamW::new(vec![b.clone(), param(&[1.0])], 0.1)?;
    resumed.load_state(state.clone())?;
    for _ in 0..3 {
        for (p, o) in [(&a, &mut opt), (&b, &mut resumed)] {
            grad_is_value(p);
            o.step()?;
            o.zero_grad();
        }
        assert_eq!(a.value().as_slice(), b.value().as_slice());
    }

    let before = resumed.state();
    assert!(matches!(
        resumed.load_state(AdamWState { steps: -1, ..state.clone() }),
        Err(MathError::InvalidArgument { .. })
    ));
    assert_eq!(
        resumed.load_state(AdamWState { moments: vec![None], ..state.clone() }),
        Err(MathError::DimensionMismatch { expected: 2, found: 1 })
    );
    let mut wrong = state;
    wrong.moments.swap(0, 1);
    assert!(matches!(resumed.load_state(wrong), Err(MathError::ShapeMismatch { .. })));
    assert_eq!(resumed.state(), before, "errors change nothing");
    Ok(())
}

// ---------------------------------------------------------------- Muon
// Expected values: numpy f64, an independent implementation that transposes tall matrices
// (scratchpad muon/ref.py).

const WIDE: [f64; 15] = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, 0.3, -0.2, 1.0, 0.6, -0.4, 0.9, 0.1, -1.2, 0.8];
const WIDE_NS: [f64; 15] = [
    0.3112600453366603, -0.32666774383538855, 0.9038110145944378, 0.0635015598211422, -0.19846300653199828,
    0.6213296159613595, 0.19779244353850545, 0.10333483322834158, 0.24669805774204057, 0.3315536633292513,
    0.04670371759659797, 0.5404565202534448, 0.2599580447475567, -0.6032557491399397, 0.5534582051906966,
];
const TALL_NS: [f64; 15] = [
    0.31126005024016334, 0.6213296154232011, 0.04670371818407715, -0.3266677485281434, 0.1977924433052632,
    0.5404565248533907, 0.9038110226352083, 0.103334836644982, 0.2599580426774588, 0.06350156370888524,
    0.24669805571451264, -0.6032557518403445, -0.1984630095886571, 0.3315536631926381, 0.5534582096839213,
];

fn assert_close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "element {i}: {g} vs {w}");
    }
}

#[test]
fn newton_schulz_matches_numpy() -> Result<(), MathError> {
    use rust_grad::optim::{newton_schulz, NS_STEPS};
    let wide = Tensor::new([3, 5], WIDE.to_vec())?;
    assert_close(newton_schulz(&wide, NS_STEPS)?.as_slice(), &WIDE_NS, 1e-12);
    // the transposed matrix, scaled by 0.7, in the tall branch
    let tall = wide.transpose(0, 1)?.scale(0.7);
    let tall = Tensor::new([5, 3], tall.iter().copied().collect())?;
    assert_close(newton_schulz(&tall, NS_STEPS)?.as_slice(), &TALL_NS, 1e-12);
    // f32 follows f64 to rounding
    let wide32 = Tensor::new([3, 5], WIDE.iter().map(|&x| x as f32).collect())?;
    let got: Vec<f64> = newton_schulz(&wide32, NS_STEPS)?.iter().map(|&x| f64::from(x)).collect();
    assert_close(&got, &WIDE_NS, 1e-5);
    assert_eq!(
        newton_schulz(&Tensor::new([3], vec![1.0, 2.0, 3.0])?, 5),
        Err(MathError::DimensionMismatch { expected: 2, found: 1 })
    );
    Ok(())
}

#[test]
fn muon_scale_matches_adamw_rms() {
    use rust_grad::optim::muon_scale;
    assert!((muon_scale(2, 3) - 0.2 * 3f64.sqrt()).abs() < 1e-15);
    assert_eq!(muon_scale(400, 100), 4.0);
}

fn muon_problem() -> (Var<f64>, Var<f64>) {
    let w = Var::param(Tensor::new([2, 3], vec![1.0, -2.0, 0.5, 0.3, 0.8, -1.1]).unwrap());
    let b = param(&[0.4, -0.2, 3.0]);
    (w, b)
}

fn muon_loss(w: &Var<f64>, b: &Var<f64>) {
    w.mul(w).unwrap().sum().unwrap().add(&b.mul(b).unwrap().sum().unwrap()).unwrap().scale(0.5).backward().unwrap();
}

#[test]
fn muon_two_steps_match_numpy() -> Result<(), MathError> {
    use rust_grad::optim::Muon;
    let (w, b) = muon_problem();
    let mut opt = Muon::new(vec![w.clone(), b.clone()], vec![true, false], 0.1)?;
    for _ in 0..2 {
        muon_loss(&w, &b);
        opt.step()?;
        opt.zero_grad();
    }
    assert_eq!(opt.steps(), 2);
    assert_close(
        w.value().as_slice(),
        &[0.9640466583660692, -1.9541339651638372, 0.5052739081399087, 0.2623036517463295, 0.7862785660958753, -1.0392819862594553],
        1e-12,
    );
    assert_close(b.value().as_slice(), &[0.20105527933461975, -0.006511555080965861, 2.7942092935285587], 1e-12);
    let state = opt.state();
    let momentum = state.momentum[0].as_ref().expect("Muon buffer");
    assert_close(
        momentum.as_slice(),
        &[1.9319937040883395, -3.8771287425577454, 0.9777301863129791, 0.5660178867203534, 1.5531854791911641, -2.114510032203994],
        1e-12,
    );
    assert!(state.momentum[1].is_none() && state.moments[0].is_none() && state.moments[1].is_some());
    Ok(())
}

#[test]
fn muon_without_orthogonal_parameters_is_adamw() -> Result<(), MathError> {
    use rust_grad::optim::Muon;
    let (w1, b1) = muon_problem();
    let (w2, b2) = muon_problem();
    let mut muon = Muon::new(vec![w1.clone(), b1.clone()], vec![false, false], 0.05)?.with_weight_decay(0.1)?;
    let mut adam = AdamW::new(vec![w2.clone(), b2.clone()], 0.05)?.with_weight_decay(0.1)?;
    for _ in 0..3 {
        muon_loss(&w1, &b1);
        muon_loss(&w2, &b2);
        muon.step()?;
        adam.step()?;
        muon.zero_grad();
        adam.zero_grad();
    }
    assert_eq!(*w1.value(), *w2.value());
    assert_eq!(*b1.value(), *b2.value());
    Ok(())
}

#[test]
fn muon_resumes_exactly() -> Result<(), MathError> {
    use rust_grad::optim::{Muon, MuonState};
    let (w, b) = muon_problem();
    let mut opt = Muon::new(vec![w.clone(), b.clone()], vec![true, false], 0.1)?.with_momentum(0.9)?;
    let run = |opt: &mut Muon<f64>, w: &Var<f64>, b: &Var<f64>, n: usize| {
        for _ in 0..n {
            muon_loss(w, b);
            opt.step().unwrap();
            opt.zero_grad();
        }
    };
    run(&mut opt, &w, &b, 2);
    let state = opt.state();
    let (w2, b2) = (Var::param(w.value().clone()), Var::param(b.value().clone()));
    let mut resumed = Muon::new(vec![w2.clone(), b2.clone()], vec![true, false], 0.1)?.with_momentum(0.9)?;
    resumed.load_state(state.clone())?;
    run(&mut opt, &w, &b, 3);
    run(&mut resumed, &w2, &b2, 3);
    assert_eq!(*w.value(), *w2.value());
    assert_eq!(*b.value(), *b2.value());
    assert_eq!(opt.state(), resumed.state());

    // invalid states change nothing
    assert!(matches!(resumed.load_state(MuonState { steps: -1, ..state.clone() }), Err(MathError::InvalidArgument { .. })));
    assert_eq!(
        resumed.load_state(MuonState { momentum: vec![None], ..state.clone() }),
        Err(MathError::DimensionMismatch { expected: 2, found: 1 })
    );
    let swapped = MuonState { momentum: vec![None, state.momentum[0].clone()], ..state.clone() };
    assert!(matches!(resumed.load_state(swapped), Err(MathError::InvalidArgument { .. })));
    let wrong = MuonState { momentum: vec![Some(Tensor::zeros([3, 2])?), None], ..state.clone() };
    assert!(matches!(resumed.load_state(wrong), Err(MathError::ShapeMismatch { .. })));
    assert_eq!(resumed.steps(), 5);
    Ok(())
}

#[test]
fn muon_validates_its_arguments() {
    use rust_grad::optim::Muon;
    let (w, b) = muon_problem();
    let params = vec![w.clone(), b.clone()];
    assert!(matches!(Muon::new(params.clone(), vec![true, true], 0.1), Err(MathError::InvalidArgument { .. })));
    assert_eq!(Muon::new(params.clone(), vec![true], 0.1).err(), Some(MathError::DimensionMismatch { expected: 2, found: 1 }));
    assert!(matches!(Muon::new(params.clone(), vec![true, false], -0.1), Err(MathError::InvalidArgument { .. })));
    let ok = || Muon::new(params.clone(), vec![true, false], 0.1).unwrap();
    assert!(matches!(ok().with_momentum(1.0), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(ok().with_ns_steps(0), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(ok().with_betas(0.9, 1.5), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(ok().with_eps(f64::NAN), Err(MathError::InvalidArgument { .. })));
    assert!(matches!(ok().with_weight_decay(-1.0), Err(MathError::InvalidArgument { .. })));
    let mut opt = ok();
    assert!(matches!(opt.set_learning_rate(f64::INFINITY), Err(MathError::InvalidArgument { .. })));
    assert_eq!(opt.learning_rate(), 0.1);
    assert_eq!(opt.orthogonal(), &[true, false]);
}

#[test]
fn muon_minimises_a_matrix_quadratic() -> Result<(), MathError> {
    use rust_grad::optim::Muon;
    // loss = ‖W − T‖² / 2 for a 4 × 6 target; plain momentum, no decay
    let target = Tensor::new([4, 6], (0..24).map(|i| ((i * 7 % 11) as f64 - 5.0) / 5.0).collect())?;
    let w = Var::param(Tensor::zeros([4, 6])?);
    let t = Var::constant(target.clone());
    let mut opt = Muon::new(vec![w.clone()], vec![true], 0.1)?.with_weight_decay(0.0)?.with_nesterov(false);
    let loss = |w: &Var<f64>| w.sub(&t).unwrap().mul(&w.sub(&t).unwrap()).unwrap().sum().unwrap().scale(0.5);
    let start = loss(&w).item()?;
    for step in 0..300 {
        opt.set_learning_rate(0.1 * (1.0 - step as f64 / 300.0))?;
        loss(&w).backward()?;
        opt.step()?;
        opt.zero_grad();
    }
    let end = loss(&w).item()?;
    assert!(end < 1e-2 * start, "loss {start} -> {end}");
    Ok(())
}
