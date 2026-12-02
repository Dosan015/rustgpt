//! `cargo run -p rust-math --example tensor`

use rust_math::{MathError, Matrix, Shape, Tensor};

fn main() -> Result<(), MathError> {
    // (batch, heads, seq, head_dim) — the shape attention will use.
    let mut t = Tensor::<f32>::zeros([2, 8, 16, 64])?;
    t.set(&[1, 7, 15, 63], 1.0)?;
    println!("{t}");
    println!("rank = {}, len = {}, strides = {:?}", t.rank(), t.len(), t.layout().strides());

    let flat = t.flatten();
    println!("flatten -> {}", flat.shape());

    let r = t.reshape([16, 16, 64])?;
    println!("reshape -> {}", r.shape());
    println!("bad reshape -> {:?}", t.reshape([3, 3]).unwrap_err().to_string());

    // Tensor <-> Matrix
    let m: Matrix<f32> = Tensor::ones(Shape::Matrix(2, 3))?.try_into()?;
    println!("as matrix = {m}");
    Ok(())
}
