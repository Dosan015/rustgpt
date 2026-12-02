//! `cargo run -p rust-math --example vector`

use rust_math::{MathError, Vector};

fn main() -> Result<(), MathError> {
    let v = Vector::<f32>::zeros(10)?;
    println!("{v:?}");

    let mut w = Vector::new(vec![1.0f64, 2.0, 3.0])?;
    w.set(0, 10.0)?;
    println!("w = {w}, len = {}, shape = {}, dtype = {}", w.len(), w.shape(), w.dtype());

    // Errors are values, not panics:
    match w.get(5) {
        Err(e) => println!("w.get(5) -> error: {e}"),
        Ok(x) => println!("w.get(5) -> {x}"),
    }
    println!("Vector::new(vec![]) -> {:?}", Vector::<f32>::new(vec![]));
    Ok(())
}
