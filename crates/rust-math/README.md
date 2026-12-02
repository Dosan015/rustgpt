# rust-math

RustGPT-тың математикалық негізі. **Тек Rust Standard Library** — `ndarray`, `nalgebra`,
`tch`, `burn`, `candle` қолданылмайды.

## v0.1.0 — Foundation

Бұл нұсқада тек деректер моделі бар, математикалық операциялар әлі жоқ.

| Модуль | Мазмұны |
|---|---|
| `numeric.rs` | `Numeric` trait (`+ - * / Neg Copy Default PartialEq`), `f32` және `f64` үшін іске асырылған |
| `dtype.rs` | `DType`: `F32 F64 I32 I64 U8 Bool` |
| `shape.rs` | `Shape::{Scalar, Vector(n), Matrix(r, c), Tensor(dims)}`: `rank`, `num_elements`, `is_*` |
| `memory.rs` | `Buffer<T>` (үздіксіз жад), `Layout` (row-major strides, индекс → offset) |
| `scalar.rs`, `vector.rs`, `matrix.rs`, `tensor.rs` | Контейнерлер |
| `error.rs` | `MathError` және `Result<T>` |

### Қағидалар

- Қате шығуы мүмкін әр функция `Result<T, MathError>` қайтарады. Функция `panic` жасамайды.
- Деректер әрқашан row-major тәртібімен, үздіксіз сақталады: `[[1,2,3],[4,5,6]]` → `[1,2,3,4,5,6]`.
- Контейнер бос бола алмайды: өлшемі 0 болса, `MathError::EmptyTensor` қайтарылады.
- `Shape` айнымалылары өлшемдері бойынша салыстырылады: `Shape::Tensor(vec![2,3]) == Shape::Matrix(2,3)`.

## Мысал

```rust
use rust_math::{MathError, Tensor, Vector};

fn main() -> Result<(), MathError> {
    let v = Vector::<f32>::zeros(10)?;
    println!("{:?}", v);

    let mut t = Tensor::<f32>::zeros([2, 8, 512, 768])?;
    t.set(&[1, 7, 511, 767], 1.0)?;
    println!("{} elements, strides {:?}", t.len(), t.layout().strides());
    Ok(())
}
```

```sh
cargo test -p rust-math
cargo run -p rust-math --example vector    # matrix, tensor
cargo bench -p rust-math
```

## Келесі: v0.2.0

`add`, `sub`, `mul`, `div`, `dot`, `matmul`, `transpose`, `reshape`, `broadcast`.
