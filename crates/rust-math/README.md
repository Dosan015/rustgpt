# rust-math

RustGPT-тың математикалық негізі. **Тек Rust Standard Library** — `ndarray`, `nalgebra`,
`tch`, `burn`, `candle` қолданылмайды.

## v0.5.0 — Multi-threaded matmul

`matmul` (Matrix және batched Tensor) жұмысты `std::thread::scope` арқылы бірнеше ағынға бөле алады.
Жұмыс динамикалық кезекпен бөлінеді: ағындар жол топтарын кезектен алып отырады, сондықтан big.LITTLE
процессорларында жылдам ядролар баяу ядроларды күтіп тұрмайды. Әр элементті бір ағын, әрдайым бір тәртіппен есептейді,
сондықтан нәтиже ағындар санына қарамастан **бит-бітімен бірдей** болады.

| `parallel::set_num_threads(n)` | Мағынасы |
|---|---|
| `1` (**әдепкі**) | бір ағын |
| `0` | авто: бірінші үлкен matmul кезінде шынайы жұмыс жүктемесі бір рет өлшенеді. Көп ағын кемінде 2 есе жылдамдатса ғана, барлық ядро қолданылады |
| `n > 1` | калибровкасыз, дәл `n` ағын |

**Неге әдепкі бойынша бір ағын?** Android/proot ортасында өлшегенде (6 ядро):
- ағын құрудың құны шамамен 0.5 мс, ал қалыпты Linux-та бұл шамамен 20 мкс деп күтемін;
- бөлек алынған 256³ matmul 1.6 есе жылдамдады;
- ал толық GPT модельдің forward-ы 1.5 есе **баяулады**.

Себебін нақты тексерген жоқпын. Ықтимал түсіндірме — big.LITTLE процессорында ядро топтарының кэштері бөлек, сондықтан деректерді бір топтан екіншісіне тасымалдауға уақыт кетеді. Синтетикалық калибровка мұны сенімді түрде болжай алмады. Desktop Linux-та `--threads 0` немесе `--threads N` параметрін өлшеп көріңіз.

## v0.4.0 — Random & Layout ops

**`Rng`** — детерминирленген генератор (xoshiro256**, seed SplitMix64 арқылы жайылады):

| Әдіс | Сипаттамасы |
|---|---|
| `Rng::new(seed)`, `next_u64`, `next_f64` | Негізгі тізбек. Ол тестте бекітілген және Python эталонымен тексерілген. |
| `uniform(low, high)`, `normal(mean, std)` | Кез келген `T: Float` үшін. Параметрлер дұрыс болмаса, `InvalidArgument` қайтарады. |
| `gen_range(n)`, `shuffle(&mut [E])` | Индекс таңдау және Fisher–Yates араластыру (dataset үшін). |

**Инициализация** (Vector, Matrix, Tensor): `rand_uniform`, `randn`, `xavier_uniform`, `kaiming_normal`.
`Matrix` үшін `Y = X·W` формуласы қабылданады, яғни `fan_in = rows`, `fan_out = cols`.

**Tensor-дің layout операциялары:**

| Әдіс | Мысал |
|---|---|
| `Tensor::concat(&[&a, &b], axis)` | бастардың нәтижелерін біріктіру: `[T, d] × H → [T, H·d]` |
| `Tensor::stack(&[&a, &b], axis)` | батч құрастыру: `[T] × B → [B, T]` |
| `narrow(axis, start, len)` | ось бойынша кесінді алу |
| `split(axis, &sizes)` | ось бойынша бөліктерге бөлу (`concat`-қа кері амал) |
| `chunk(axis, n)` | ось бойынша тең бөліктерге бөлу: QKV `[T, 3d]` → Q, K, V |

```rust
let mut rng = Rng::new(42);
let w_qkv = Matrix::<f32>::xavier_uniform(768, 3 * 768, &mut rng)?;
let qkv: Tensor<f32> = x.matmul(&w_qkv)?.into();
let [q, k, v]: [Tensor<f32>; 3] = qkv.chunk(1, 3)?.try_into().unwrap();
```

## v0.3.0 — Reductions

`T: Float` (`f32`, `f64`) үшін:

| | Vector | Matrix | Tensor |
|---|---|---|---|
| `sum` `mean` `variance` `max` `min` `argmax` `argmin` (бүкіл контейнер бойынша) | ✅ | ✅ | ✅ |
| `*_axis` (ось бойынша) | | ✅ (ось сақталады: `1×c` / `r×1`) | ✅ `keepdim` параметрімен |
| `argmax_axis` `argmin_axis` | | ✅ | ✅ |
| `exp` `ln` `sqrt` `powf` `tanh` `abs` | ✅ | ✅ | ✅ |

- Қосындылар `f64`-те жиналады. Дисперсия популяциялық (`n`-ге бөлінеді) және екі өтумен (алдымен орта мән, сосын ауытқулар квадраты) есептеледі.
- `max`/`min` NaN-ды тасымалдайды: элементтердің ішінде NaN болса, нәтиже де NaN болады. `argmax`/`argmin` бірінші кездескен NaN-ның
  индексін береді. NaN жоқ болса, ең үлкен (немесе ең кіші) мәннің бірінші индексін береді.

Softmax (сандық тұрақты нұсқасы):

```rust
let shifted = x.sub(&x.max_axis(last, true)?)?;
let e = shifted.exp();
let probs = e.div(&e.sum_axis(last, true)?)?;
```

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

