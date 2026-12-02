# rust-math

RustGPT-тың математикалық негізі. **Тек Rust Standard Library** — `ndarray`, `nalgebra`,
`tch`, `burn`, `candle` қолданылмайды.

## v0.2.0 — Operations

| Операция | Vector | Matrix | Tensor |
|---|---|---|---|
| `add` `sub` `mul` `div` (broadcasting) | ✅ | ✅ | ✅ |
| `&a + &b` операторлары (`Result` қайтарады) | ✅ | ✅ | ✅ |
| `map`, `scale`, `-&a` | ✅ | ✅ | ✅ |
| `dot` | ✅ | | |
| `matmul` | | ✅ (+ `matvec`) | ✅ batched, batch өлшемдері broadcast |
| `transpose` | | ✅ | ✅ `transpose(a, b)`, `permute` |
| `reshape` | | ✅ | ✅ |
| `broadcast_to` | | | ✅ |

`Scalar` үшін `+ - * / Neg` қарапайым операторлар іске асырылған.

**Broadcasting (NumPy ережелері):** өлшемдер оң жақтан салыстырылады. Олар тең болуы
немесе біреуі 1 болуы керек. Мысалы, `[512, 768] + [768]` → `[512, 768]` (bias қосу),
`[n, d] - [n, 1]` → `[n, d]` (LayerNorm-дағы әр жолдан орташа мәнді азайту).

## v0.1.0 — Foundation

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

    // Attention scores: (B, H, T, D) · (B, H, D, T) → (B, H, T, T)
    let q = Tensor::<f32>::ones([2, 8, 64, 32])?;
    let k = Tensor::<f32>::ones([2, 8, 64, 32])?;
    let scores = q.matmul(&k.transpose(2, 3)?)?.scale(1.0 / 32f32.sqrt());
    println!("{}", scores.shape()); // [2, 8, 64, 64]
    Ok(())
}
```

```sh
cargo test -p rust-math
cargo run -p rust-math --example vector    # matrix, tensor
cargo bench -p rust-math
```

