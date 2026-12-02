//! A 2-8-1 tanh MLP learns XOR with plain gradient descent.
//!
//! `cargo run -p rust-grad --example xor`

use rust_grad::Var;
use rust_math::{MathError, Rng, Tensor};

fn main() -> Result<(), MathError> {
    let x = Var::constant(Tensor::new([4, 2], vec![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])?);
    let y = Var::constant(Tensor::new([4, 1], vec![0.0f32, 1.0, 1.0, 0.0])?);

    let mut rng = Rng::new(7);
    let params = [
        Var::param(Tensor::xavier_uniform([2, 8], 2, 8, &mut rng)?), // W1
        Var::param(Tensor::zeros([8])?),                              // b1
        Var::param(Tensor::xavier_uniform([8, 1], 8, 1, &mut rng)?), // W2
        Var::param(Tensor::zeros([1])?),                              // b2
    ];
    let [w1, b1, w2, b2] = &params;
    let forward = || -> Result<Var<f32>, MathError> {
        x.matmul(w1)?.add(b1)?.tanh().matmul(w2)?.add(b2)
    };

    for step in 0..=2000 {
        let loss = forward()?.sub(&y)?.powf(2.0).mean()?;
        loss.backward()?;
        for p in &params {
            let g = p.grad().expect("gradient");
            let next = p.value().sub(&g.scale(0.1))?;
            p.set_value(next)?;
            p.zero_grad();
        }
        if step % 250 == 0 {
            println!("step {step:>4}  loss {:.6}", loss.item()?);
        }
    }
    println!("predictions: {}", forward()?.value());
    Ok(())
}
