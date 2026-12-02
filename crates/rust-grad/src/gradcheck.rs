//! Numerical gradient checking.

use rust_math::{Result, Tensor};

use crate::var::Var;

/// Compares the gradients computed by `backward` with central finite differences
/// `(f(x + ε) − f(x − ε)) / 2ε` and returns the worst error over all input
/// elements, measured as `|analytic − numeric| / max(1, |analytic|, |numeric|)`.
///
/// `f` maps the inputs (as trainable `Var`s) to any result; the result is summed
/// to a scalar before differentiating. Use `f64` inputs: `f32` differences are too noisy.
///
/// ```
/// use rust_grad::{gradcheck, Var};
/// use rust_math::Tensor;
///
/// let x = Tensor::new([3], vec![0.5f64, -1.0, 2.0])?;
/// let err = gradcheck(|v: &[Var<f64>]| Ok(v[0].tanh().mul(&v[0])?), &[x], 1e-6)?;
/// assert!(err < 1e-6);
/// # Ok::<(), rust_math::MathError>(())
/// ```
///
/// # Errors
/// Any error returned by `f` or by the backward pass.
pub fn gradcheck(
    f: impl Fn(&[Var<f64>]) -> Result<Var<f64>>,
    inputs: &[Tensor<f64>],
    eps: f64,
) -> Result<f64> {
    let vars: Vec<Var<f64>> = inputs.iter().cloned().map(Var::param).collect();
    let out = f(&vars)?.sum()?;
    // A result that does not depend on any input has all-zero gradients.
    if out.requires_grad() {
        out.backward()?;
    }

    let eval = |i: usize, j: usize, delta: f64| -> Result<f64> {
        let consts: Vec<Var<f64>> = inputs
            .iter()
            .enumerate()
            .map(|(k, t)| {
                if k != i {
                    return Ok(Var::constant(t.clone()));
                }
                let mut data = t.as_slice().to_vec();
                data[j] += delta;
                Ok(Var::constant(Tensor::new(t.shape().clone(), data)?))
            })
            .collect::<Result<_>>()?;
        f(&consts)?.sum()?.item()
    };

    let mut worst = 0.0f64;
    for (i, input) in inputs.iter().enumerate() {
        let analytic = match vars[i].grad() {
            Some(g) => g,
            None => Tensor::zeros(input.shape().clone())?,
        };
        for (j, &a) in analytic.as_slice().iter().enumerate() {
            let numeric = (eval(i, j, eps)? - eval(i, j, -eps)?) / (2.0 * eps);
            let err = (a - numeric).abs() / 1f64.max(a.abs()).max(numeric.abs());
            worst = worst.max(err);
        }
    }
    Ok(worst)
}
