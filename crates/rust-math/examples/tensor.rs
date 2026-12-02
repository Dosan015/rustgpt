//! `cargo run -p rust-math --example tensor`

use rust_math::{MathError, Matrix, Shape, Tensor};

fn main() -> Result<(), MathError> {
    // (batch, heads, seq, head_dim) — the shape attention will use.
    let mut t = Tensor::<f32>::zeros([2, 8, 16, 64])?;
    t.set(&[1, 7, 15, 63], 1.0)?;
    println!("{t}");
    println!("rank = {}, len = {}, strides = {:?}", t.rank(), t.len(), t.layout().strides());
    println!("flatten -> {}", t.flatten().shape());
    println!("reshape -> {}", t.reshape([16, 16, 64])?.shape());
    println!("bad reshape -> {}", t.reshape([3, 3]).unwrap_err());

    // Attention scores: Q·Kᵀ / √d  with Q, K: (B=1, H=2, T=3, D=4)
    let n = 24;
    let q = Tensor::new([1, 2, 3, 4], (0..n).map(|i| i as f32 * 0.1).collect())?;
    let k = Tensor::new([1, 2, 3, 4], (0..n).map(|i| (n - i) as f32 * 0.1).collect())?;
    let scores = q.matmul(&k.transpose(2, 3)?)?.scale(1.0 / 4f32.sqrt());
    println!("scores {} -> {scores}", scores.shape());

    // Softmax over the last axis (numerically stable): exp(x - max) / sum(exp(x - max))
    let shifted = scores.sub(&scores.max_axis(3, true)?)?;
    let e = shifted.exp();
    let probs = e.div(&e.sum_axis(3, true)?)?;
    println!("softmax rows sum to {}", probs.sum_axis(3, false)?);
    println!("most attended key per query: {:?}", probs.argmax_axis(3)?);

    // Linear layer with broadcasting bias: (T=3, D=4)·(D=4, E=2) + (E=2)
    let x = Tensor::<f32>::ones([3, 4])?;
    let w = Tensor::<f32>::ones([4, 2])?;
    let b = Tensor::new([2], vec![0.5f32, -0.5])?;
    let y = (&x.matmul(&w)? + &b)?;
    let y: Matrix<f32> = y.try_into()?;
    println!("linear -> {y}");

    println!("bias as [3,2] -> {}", b.broadcast_to(Shape::Matrix(3, 2))?);
    Ok(())
}
