use rust_math::{Float, MathError, Matrix, Shape, Tensor, Vector};

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * 1f32.max(a.abs()).max(b.abs())
}

fn all_approx(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| approx(x, y))
}

fn m(rows: &[&[f32]]) -> Matrix<f32> {
    Matrix::from_rows(&rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap()
}

fn arange(shape: &[usize]) -> Tensor<f32> {
    let n = shape.iter().product::<usize>();
    Tensor::new(shape, (0..n).map(|x| x as f32).collect()).unwrap()
}

// ---------- whole-container reductions ----------

#[test]
fn vector_totals() {
    let v = Vector::new(vec![2.0f32, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();
    assert_eq!(v.sum(), 40.0);
    assert_eq!(v.mean(), 5.0);
    assert_eq!(v.variance(), 4.0);
    assert_eq!(v.max(), 9.0);
    assert_eq!(v.min(), 2.0);
    assert_eq!(v.argmax(), 7);
    assert_eq!(v.argmin(), 0);
}

#[test]
fn single_element() {
    let v = Vector::new(vec![3.0f64]).unwrap();
    assert_eq!((v.sum(), v.mean(), v.variance(), v.max(), v.min()), (3.0, 3.0, 0.0, 3.0, 3.0));
    assert_eq!((v.argmax(), v.argmin()), (0, 0));
}

#[test]
fn matrix_and_tensor_totals_are_flat() {
    let a = m(&[&[1.0, 9.0, 3.0], &[4.0, 5.0, -6.0]]);
    assert_eq!(a.sum(), 16.0);
    assert!(approx(a.mean(), 16.0 / 6.0));
    assert_eq!((a.max(), a.min()), (9.0, -6.0));
    assert_eq!((a.argmax(), a.argmin()), (1, 5));
    let t = arange(&[2, 3, 4]);
    assert_eq!(t.sum(), 276.0);
    assert_eq!(t.mean(), 11.5);
    assert!(approx(t.variance(), (24.0 * 24.0 - 1.0) / 12.0));
    assert_eq!((t.max(), t.min(), t.argmax(), t.argmin()), (23.0, 0.0, 23, 0));
}

#[test]
fn ties_pick_first_occurrence() {
    let v = Vector::new(vec![1.0f32, 3.0, 3.0, 0.0, 0.0]).unwrap();
    assert_eq!(v.argmax(), 1);
    assert_eq!(v.argmin(), 3);
}

#[test]
fn nan_propagates() {
    let v = Vector::new(vec![1.0f32, f32::NAN, 5.0, f32::NAN]).unwrap();
    assert!(v.max().is_nan());
    assert!(v.min().is_nan());
    assert!(v.sum().is_nan());
    assert_eq!(v.argmax(), 1, "first NaN wins");
    assert_eq!(v.argmin(), 1);
    let first = Vector::new(vec![f32::NAN, 9.0]).unwrap();
    assert!(first.max().is_nan());
    assert_eq!(first.argmax(), 0);
}

#[test]
fn infinities_are_ordinary_values() {
    let v = Vector::new(vec![f32::NEG_INFINITY, 0.0, f32::INFINITY]).unwrap();
    assert_eq!(v.max(), f32::INFINITY);
    assert_eq!(v.min(), f32::NEG_INFINITY);
    assert_eq!(v.argmax(), 2);
}

#[test]
fn f32_sum_accumulates_in_f64() {
    // Naive f32 accumulation of 1e6 × 0.1 drifts by ~1000; f64 accumulation does not.
    let v = Vector::<f32>::filled(1_000_000, 0.1).unwrap();
    assert!((v.sum() - 100_000.0).abs() < 0.01, "sum = {}", v.sum());
    assert!((v.mean() - 0.1).abs() < 1e-7);
}

#[test]
fn variance_is_stable_with_large_offset() {
    // Values 1e8 + {0, 1, 2, 3}: E[x²] − E[x]² would lose everything in f32/f64; the two-pass algorithm does not.
    let v = Vector::new(vec![1e8f64, 1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0]).unwrap();
    assert_eq!(v.variance(), 1.25);
}

// ---------- matrix axis reductions ----------

#[test]
fn matrix_axis_reductions() -> Result<(), MathError> {
    let a = m(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);
    assert_eq!(a.sum_axis(0)?, m(&[&[5.0, 7.0, 9.0]]));
    assert_eq!(a.sum_axis(1)?, m(&[&[6.0], &[15.0]]));
    assert_eq!(a.mean_axis(0)?, m(&[&[2.5, 3.5, 4.5]]));
    assert_eq!(a.mean_axis(1)?, m(&[&[2.0], &[5.0]]));
    assert_eq!(a.variance_axis(0)?, m(&[&[2.25, 2.25, 2.25]]));
    assert!(all_approx(a.variance_axis(1)?.as_slice(), &[2.0 / 3.0, 2.0 / 3.0]));
    assert_eq!(a.max_axis(0)?, m(&[&[4.0, 5.0, 6.0]]));
    assert_eq!(a.max_axis(1)?, m(&[&[3.0], &[6.0]]));
    assert_eq!(a.min_axis(0)?, m(&[&[1.0, 2.0, 3.0]]));
    assert_eq!(a.min_axis(1)?, m(&[&[1.0], &[4.0]]));
    let b = m(&[&[1.0, 9.0, 3.0], &[7.0, 5.0, 6.0]]);
    assert_eq!(b.argmax_axis(1)?, vec![1, 0]);
    assert_eq!(b.argmax_axis(0)?, vec![1, 0, 1]);
    assert_eq!(b.argmin_axis(1)?, vec![0, 1]);
    assert_eq!(b.argmin_axis(0)?, vec![0, 1, 0]);
    Ok(())
}

#[test]
fn matrix_bad_axis() {
    let a = m(&[&[1.0]]);
    let err = Err(MathError::OutOfBounds { index: vec![2], shape: Shape::Matrix(1, 1) });
    assert_eq!(a.sum_axis(2), err.clone());
    assert_eq!(a.mean_axis(2), err.clone());
    assert_eq!(a.variance_axis(2), err.clone());
    assert_eq!(a.max_axis(2), err.clone());
    assert_eq!(a.min_axis(2), err);
    assert!(a.argmax_axis(2).is_err());
    assert!(a.argmin_axis(2).is_err());
}

// ---------- tensor axis reductions ----------

#[test]
fn tensor_axis_shapes() -> Result<(), MathError> {
    let t = arange(&[2, 3, 4]);
    assert_eq!(t.sum_axis(0, false)?.shape(), &Shape::Matrix(3, 4));
    assert_eq!(t.sum_axis(1, false)?.shape(), &Shape::Matrix(2, 4));
    assert_eq!(t.sum_axis(2, true)?.shape(), &Shape::Tensor(vec![2, 3, 1]));
    let v = arange(&[5]);
    let s = v.sum_axis(0, false)?;
    assert_eq!(s.shape(), &Shape::Scalar);
    assert_eq!(s.get(&[])?, 10.0);
    assert_eq!(v.sum_axis(0, true)?.shape(), &Shape::Vector(1));
    Ok(())
}

#[test]
fn tensor_axis_values() -> Result<(), MathError> {
    let t = arange(&[2, 3, 4]);
    // middle axis: t[i, :, k] = 12i + k + {0, 4, 8}
    let s = t.sum_axis(1, false)?;
    assert_eq!(s.get(&[1, 2])?, 14.0 + 18.0 + 22.0);
    assert_eq!(t.mean_axis(1, false)?.get(&[0, 0])?, 4.0);
    assert!(approx(t.variance_axis(1, false)?.get(&[1, 3])?, 32.0 / 3.0));
    assert_eq!(t.max_axis(1, false)?.get(&[0, 1])?, 9.0);
    assert_eq!(t.min_axis(1, false)?.get(&[1, 1])?, 13.0);
    assert_eq!(t.max_axis(0, false)?, arange(&[3, 4]).add(&Tensor::new([1], vec![12.0])?)?);
    assert_eq!(t.argmax_axis(2)?, vec![3; 6]);
    assert_eq!(t.argmin_axis(0)?, vec![0; 12]);
    Ok(())
}

#[test]
fn tensor_bad_axis() {
    let t = arange(&[2, 3]);
    let err = Err(MathError::OutOfBounds { index: vec![2], shape: Shape::Matrix(2, 3) });
    assert_eq!(t.sum_axis(2, false), err.clone());
    assert_eq!(t.mean_axis(2, true), err.clone());
    assert_eq!(t.variance_axis(2, false), err.clone());
    assert_eq!(t.max_axis(2, false), err.clone());
    assert_eq!(t.min_axis(2, false), err);
    assert!(t.argmax_axis(2).is_err());
    assert!(t.argmin_axis(2).is_err());
    let s = Tensor::new(Shape::Scalar, vec![1.0f32]).unwrap();
    assert!(s.sum_axis(0, false).is_err());
}

// ---------- element-wise float functions ----------

#[test]
fn elementwise_float_functions() {
    let v = Vector::new(vec![0.0f64, 1.0, 4.0]).unwrap();
    assert_eq!(v.exp().as_slice(), &[1.0, 1f64.exp(), 4f64.exp()]);
    assert_eq!(v.exp().ln(), v);
    assert_eq!(v.sqrt().as_slice(), &[0.0, 1.0, 2.0]);
    assert_eq!(v.powf(2.0).as_slice(), &[0.0, 1.0, 16.0]);
    assert_eq!(v.tanh().as_slice(), &[0.0, 1f64.tanh(), 4f64.tanh()]);
    let n = Vector::new(vec![-2.0f32, 3.0]).unwrap();
    assert_eq!(n.abs().as_slice(), &[2.0, 3.0]);
    assert!(n.sqrt().get(0).unwrap().is_nan());
    assert_eq!(Vector::new(vec![0.0f32]).unwrap().ln().get(0), Ok(f32::NEG_INFINITY));
    // also on Matrix and Tensor
    assert_eq!(m(&[&[4.0]]).sqrt(), m(&[&[2.0]]));
    let chain = m(&[&[-1.0]]).abs().exp().ln().powf(3.0).tanh();
    assert!(approx(chain.get(0, 0).unwrap(), 1f32.tanh()));
    let t = arange(&[2, 2]);
    assert_eq!(t.powf(0.5), t.sqrt());
    assert_eq!(t.abs(), t);
    assert!(all_approx(t.exp().ln().as_slice(), t.as_slice()));
    assert_eq!(t.tanh().get(&[0, 0]), Ok(0.0));
}

#[test]
fn float_trait_constants_and_conversions() {
    assert!(<f32 as Float>::NAN.is_nan());
    assert!(<f64 as Float>::NAN.is_nan());
    assert_eq!(<f32 as Float>::INFINITY, f32::INFINITY);
    assert_eq!(<f64 as Float>::NEG_INFINITY, f64::NEG_INFINITY);
    assert_eq!(<f32 as Float>::from_f64(0.5), 0.5f32);
    assert_eq!(Float::to_f64(0.25f32), 0.25f64);
    assert_eq!(<f64 as Float>::from_f64(2.0).to_f64(), 2.0);
    assert!(!Float::is_nan(1.0f64));
}

// ---------- the building blocks this release exists for ----------

/// softmax(x) along the last axis, numerically stable: exp(x − max) / Σ exp(x − max).
fn softmax(x: &Tensor<f32>) -> Result<Tensor<f32>, MathError> {
    let last = x.rank() - 1;
    let shifted = x.sub(&x.max_axis(last, true)?)?;
    let e = shifted.exp();
    e.div(&e.sum_axis(last, true)?)
}

#[test]
fn stable_softmax() -> Result<(), MathError> {
    let x = Tensor::new([2, 3], vec![1.0f32, 2.0, 3.0, 1000.0, 1000.0, 1000.0])?;
    let p = softmax(&x)?;
    assert!(p.iter().all(|v| v.is_finite()), "no overflow for large logits");
    assert!(all_approx(p.sum_axis(1, false)?.as_slice(), &[1.0, 1.0]));
    let e = [1f32.exp(), 2f32.exp(), 3f32.exp()];
    let z: f32 = e.iter().sum();
    assert!(all_approx(&p.as_slice()[..3], &[e[0] / z, e[1] / z, e[2] / z]));
    assert!(all_approx(&p.as_slice()[3..], &[1.0 / 3.0; 3]));
    assert_eq!(p.argmax_axis(1)?, vec![2, 0]);
    Ok(())
}

#[test]
fn layernorm_without_affine() -> Result<(), MathError> {
    // y = (x − mean) / sqrt(var + eps), per row
    let x = m(&[&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]]);
    let mean = x.mean_axis(1)?;
    let var = x.variance_axis(1)?;
    let eps = m(&[&[1e-5]]);
    let y = x.sub(&mean)?.div(&var.add(&eps)?.sqrt())?;
    let row_means = y.mean_axis(1)?;
    let row_vars = y.variance_axis(1)?;
    assert!(row_means.iter().all(|v| v.abs() < 1e-6));
    assert!(row_vars.iter().all(|v| (v - 1.0).abs() < 1e-3));
    Ok(())
}
