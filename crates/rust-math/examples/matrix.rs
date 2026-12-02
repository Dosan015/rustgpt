//! `cargo run -p rust-math --example matrix`

use rust_math::{MathError, Matrix};

fn main() -> Result<(), MathError> {
    let m = Matrix::from_rows(&[vec![1.0f32, 2.0], vec![3.0, 4.0]])?;
    println!("m = {m}");
    println!("row-major storage: {:?}", m.as_slice());
    println!("shape = {}, row(1) = {:?}, column(0) = {}", m.shape(), m.row(1)?, m.column(0)?);

    let mut z = Matrix::<f32>::zeros(2, 3)?;
    z.set(1, 2, 7.0)?;
    println!("z = {z}");
    println!("z.get(2, 0) -> {:?}", z.get(2, 0));
    Ok(())
}
