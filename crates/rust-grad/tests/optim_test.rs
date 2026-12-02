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
