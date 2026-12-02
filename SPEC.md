# RustGPT — Спецификация

## 1. Мақсат

GPT архитектурасын Rust тілінде **нөлден** жазу. Жоба аяқталғанда мыналардың бәрі өзіміз жазған код болуы керек:
математика кітапханасы, autograd, tokenizer, attention, transformer және мәтінмен
оқытып, мәтін генерациялайтын толық LLM.

### Рұқсат етіледі
- Rust Standard Library
- файл оқу/жазу
- көпағындылық (`std::thread`)

### Рұқсат етілмейді
- ML фреймворктары: PyTorch/`tch`, TensorFlow, `burn`, `candle`
- математика кітапханалары: `ndarray`, `nalgebra`
- дайын Transformer, Attention, Autograd, Optimizer
- `[dependencies]` ішіндегі кез келген сыртқы crate. Бұл `[dev-dependencies]` бөліміне де қатысты.
  Бенчмарктар `criterion`-сыз, `std::time::Instant` арқылы жазылады.

---

## 2. Құрылым (Cargo workspace)

```text
rustgpt/
├── Cargo.toml            workspace
├── SPEC.md               осы құжат
├── CLAUDE.md             Claude Code-қа арналған нұсқаулық
├── .cargo/config.toml    Termux линкері (тек aarch64-linux-android үшін)
└── crates/
    ├── rust-math/        математика: деректер моделі және операциялар
    ├── rust-grad/        autograd, nn, loss, optimizer ✅
    └── rust-gpt/         tokenizer, dataset, transformer, train, CLI    (әлі жоқ)
```

Тәуелділік бағыты: `rust-gpt` → `rust-grad` → `rust-math`.

---

## 3. Архитектура

```text
Corpus → Tokenizer → Vocabulary → Token Embedding + Position Embedding
       → Transformer Block × N (LayerNorm, Multi-Head Attention, Feed Forward, Residual)
       → Linear → Softmax → Next Token Prediction
```

---

## 4. Жол картасы

| # | Этап | Crate | Күйі |
|---|---|---|---|
| 1 | Математикалық негіз | rust-math | ✅ v0.1.0, ✅ v0.2.0, ✅ v0.3.0, ✅ v0.4.0 |
| 2 | Autograd: `+ - * / pow exp log tanh relu gelu`, `loss.backward()` | rust-grad | ✅ v0.1.0 |
| 3 | NN ядросы: Linear, Activation, Dropout, Embedding, LayerNorm | rust-grad | ✅ v0.2.0 |
| 4 | Loss: CrossEntropy, MSE | rust-grad | ✅ v0.2.0 |
| 5 | Optimizer: SGD, сосын AdamW | rust-grad | ✅ v0.2.0 |
| 6 | Tokenizer: алдымен Character, сосын BPE | rust-gpt | ⏳ |
| 7 | Dataset: txt / jsonl / csv, batch, shuffle | rust-gpt | ⏳ |
| 8 | Token Embedding: `vocab × hidden` (мысалы, 5000 × 128) | rust-gpt | ⏳ |
| 9 | Positional Encoding/Embedding | rust-gpt | ⏳ |
| 10 | Attention: Q, K, V → `Q·Kᵀ` → scale → mask → softmax → `·V` | rust-gpt | ⏳ |
| 11 | Multi-Head Attention: heads → concat → linear | rust-gpt | ⏳ |
| 12 | Feed Forward: Linear → GELU → Linear | rust-gpt | ⏳ |
| 13 | Residual | rust-gpt | ⏳ |
| 14 | Transformer Block | rust-gpt | ⏳ |
| 15 | GPT моделі | rust-gpt | ⏳ |
| 16 | Training loop | rust-gpt | ⏳ |
| 17 | Inference | rust-gpt | ⏳ |
| 18 | Sampling: Greedy, Temperature, Top-K, Top-P | rust-gpt | ⏳ |
| 19 | Save/Load: `weights.bin`, `config.json`, `vocab.json` | rust-gpt | ⏳ |
| 20 | CLI: `rustgpt train / generate / tokenize / benchmark` | rust-gpt | ⏳ |

---

## 5. rust-math

### v0.1.0 — Foundation ✅

Тек деректер моделі, математикалық операциялар жоқ.

| Модуль | Мазмұны |
|---|---|
| `numeric.rs` | `trait Numeric`: `Copy + Default + PartialEq + Debug + Display + Add/Sub/Mul/Div/Neg + Send + Sync`; тұрақтылар `DTYPE`, `ZERO`, `ONE`. Қазір `f32` және `f64` үшін іске асырылған. |
| `dtype.rs` | `enum DType { F32, F64, I32, I64, U8, Bool }`. BF16 мен FP16 кейін қосылады. |
| `shape.rs` | `enum Shape { Scalar, Vector(n), Matrix(r, c), Tensor(Vec) }`: `rank`, `num_elements`, `is_*`, `dims`, `validate`, `canonical` |
| `memory.rs` | `Buffer<T>` (үздіксіз жад), `Layout` (row-major strides, индекс → offset) |
| `scalar.rs` `vector.rs` `matrix.rs` `tensor.rs` | Контейнерлер, generic `T: Numeric` |
| `error.rs` | `enum MathError`, `type Result<T>` |

### v0.2.0 — Operations ✅

- `add`, `sub`, `mul`, `div`: элементтер бойынша, NumPy broadcasting ережелерімен. Олармен қатар
  `(&a + &b)?` операторлары, `map`, `scale` және `-&a`.
- `Vector::dot`, `Matrix::matmul`, `Matrix::matvec`, `Tensor::matmul` (batched, batch өлшемдері broadcast жасалады).
- `Matrix::transpose`, `Tensor::transpose(a, b)`, `Tensor::permute`.
- `Matrix::reshape`, `Tensor::reshape`, `Tensor::flatten`, `Tensor::broadcast_to`.
- `broadcast_shapes(&Shape, &Shape)`.

### v0.3.0 — Reductions ✅

- `trait Float: Numeric + PartialOrd`: `exp`, `ln`, `sqrt`, `powf`, `tanh`, `abs`, `is_nan`,
  `INFINITY`/`NEG_INFINITY`/`NAN`, `from_f64`/`to_f64`.
- Бүкіл контейнер бойынша: `sum`, `mean`, `variance`, `max`, `min`, `argmax`, `argmin`. Контейнер бос
  болмайтындықтан, бұлар `Result` қайтармайды.
- Ось бойынша: `Matrix::*_axis(axis)` (ось 1 өлшеммен сақталады), `Tensor::*_axis(axis, keepdim)`,
  `argmax_axis`/`argmin_axis` (`Vec<usize>` қайтарады).
- Элементтер бойынша: `exp`, `ln`, `sqrt`, `powf`, `tanh`, `abs`.
- Сандық тұрақтылық: жинау `f64`-те жүреді, дисперсия екі өтумен (алдымен орта мән, сосын ауытқулар квадраты) есептеледі (популяциялық, `/n`), `max`/`min`
  NaN-ды тасымалдайды.

### v0.4.0 — Random & Layout ops ✅

- `Rng`: xoshiro256** (seed SplitMix64 арқылы жайылады). Тізбек тестте бекітілген: оны өзгерту — үйлесімділікті бұзатын өзгеріс.
  Әдістері: `next_u64`, `next_f64`, `gen_range`, `shuffle`, `uniform<T>`, `normal<T>` (Box–Muller).
- `random::xavier_bound`, `random::kaiming_std`. Vector/Matrix/Tensor үшін: `rand_uniform`, `randn`,
  `xavier_uniform`, `kaiming_normal`. `Matrix` үшін `fan_in = rows`, `fan_out = cols` деп қабылданады (`Y = X·W`).
- `Tensor::concat`, `Tensor::stack`, `narrow`, `split`, `chunk`.
- `MathError::InvalidArgument { reason }` — дұрыс емес параметрлер үшін (shape-ке қатысы жоқ).
- `rust-version = "1.87"`.


### Кейінгі нұсқалар (жоспар)
- Өнімділік: көпағынды matmul (`std::thread::scope`), блоктық gemm.
- Integer типтері. Олар үшін `Neg` талабын бөлек `Signed` trait-іне шығару керек.

---

## 5a. rust-grad

### v0.1.0 — Autograd ✅ (2-этап)

- **Тензор деңгейі.** Әр түйін бүтін бір `Tensor` сақтайды. Бұл скаляр деңгейіндегі Micrograd емес.
- `Var<T: Float>`: ішінде `Rc<Node>` бар. Түйін мыналарды сақтайды: мән (`RefCell<Tensor>`), жапырақтың градиенті, ата-ана түйіндер, backward
  функциясы `Fn(grad_out, input_values, output_value) -> Vec<grad_in>`.
- Жапырақтар: `Var::param` (градиент талап етеді), `Var::constant` (талап етпейді). Optimizer үшін `set_value` бар.
- `backward()` (скаляр нәтиже үшін) және `backward_with(seed)`. Тәртіп итеративті DFS арқылы анықталады, аралық
  градиенттер `HashMap`-та уақытша сақталады, ал жапырақтарда жинақталады.
- `Drop` итеративті. Backward функциялары `Var`-ды ұстамайды, тек тұрақтыларды ұстайды. Сондықтан графта цикл болмайды.
- Операциялар: `add sub mul div neg scale powf exp ln tanh relu gelu matmul sum mean sum_axis
  mean_axis reshape transpose`, сондай-ақ `&a op &b` операторлары.
- Broadcast жасалған кірістің градиенті `sum_to` арқылы бастапқы shape-іне қайтарылады.
- `gradcheck` (public): орталық айырымдармен тексереді. Әр жаңа операцияға gradcheck тесті міндетті.

### v0.2.0 — Layers, Losses, Optimizers ✅ (3–5-этаптар)

- **Операциялар:**
  - `log_softmax`/`softmax` кез келген ось бойынша. Олар `x − max` тәсілімен есептеледі, backward-ы жабық түрдегі формуламен.
  - `index_select` — 0-ось бойынша таңдау, Embedding үшін. Бір индекс бірнеше рет кездессе, оның градиенттері қосылады.
  - `pick` — `[n, C]` матрицасының әр жолынан бір элемент алады, cross-entropy үшін.
  - `masked_fill(mask, value)` — маска broadcast жасалады. Маскаланған позициялар градиент алмайды.
- **nn:**
  - `Module<T>` trait-і: `parameters`, `num_parameters`, `zero_grad`.
  - `Linear(in, out, bias)`: `W` Xavier-uniform, `b = 0`.
  - `Embedding(vocab, dim)`: `N(0, 0.02²)`.
  - `LayerNorm(dim)`: `γ = 1`, `β = 0`, `eps = 1e-5`.
  - `Dropout(p, seed)`: inverted dropout, train/eval режимдерімен.
  - `Activation`, `causal_mask(t)`.
  - Функционалдық нұсқалар `nn::functional` ішінде: `linear`, `layer_norm`, `dropout`.
- **loss:**
  - `cross_entropy(logits [n, C], targets)` = `−mean(log_softmax · onehot)`. Мұнда logits-тің `[B, T, V]` түрін алдымен `[B·T, V]` түріне келтіру керек.
  - `mse` — broadcasting-сіз, shape-тер тең болуы керек.
- **optim:**
  - `Optimizer<T>` trait-і: `step`, `zero_grad`, `learning_rate`, `set_learning_rate`.
  - `Sgd`: momentum және L2 weight decay параметрлерімен.
  - `AdamW`: weight decay бөлек қолданылады (decoupled), bias түзетуі бар. Әдепкі мәндер: `lr = 1e-3`, `β = (0.9, 0.999)`, `ε = 1e-8`, `wd = 0.01`.
    `wd = 0` болса, бұл қарапайым Adam болады, сондықтан бөлек `adam.rs` жоқ.
- Барлық гиперпараметр тексеріледі, дұрыс болмаса `InvalidArgument` қайтарылады.

### Келесі: 6-этап — `rust-gpt`
Жаңа `crates/rust-gpt` crate-і:
- tokenizer (алдымен Character, сосын BPE);
- dataset;
- token және position embedding;
- causal self-attention, multi-head attention, Transformer block, GPT моделі.

## 6. Дизайн қағидалары (міндетті)

1. **Қателер — мән, panic емес.** Қате шығуы мүмкін әр public функция `Result<T, MathError>` қайтарады.
   Қате бере алмайтын функциялар (`len`, `shape`, `rows`, `transpose`, `map`) мәнді тікелей қайтарады.
2. **Контейнерлер бос болмайды.** Әр өлшем ≥ 1. Бос дерек немесе 0 өлшем берілсе, `MathError::EmptyTensor` қайтарылады.
3. **Row-major, үздіксіз жад.** `[[1,2,3],[4,5,6]]` → `[1,2,3,4,5,6]`.
4. **Shape-тер өлшемдері бойынша салыстырылады:** `Shape::Tensor(vec![2,3]) == Shape::Matrix(2,3)`.
   Контейнерлер shape-ті канондық түрде сақтайды.
5. **Қателердің мағынасы:**
   - `DimensionMismatch { expected, found }` — сандар сәйкес келмейді: дерек ұзындығы, индекс rank-ы, matmul-дың ішкі өлшемі.
   - `ShapeMismatch { expected, found }` — shape-тер сыйыспайды: broadcast, reshape.
   - `OutOfBounds { index, shape }` — индекс шекарадан тыс.
   - `InvalidShape { reason }` — shape дұрыс емес: жолдар ұзындығы әртүрлі, permutation қате, `usize` толып кетеді.
   - `EmptyTensor` — элементтер жоқ.
   - `InvalidArgument { reason }` — shape-ке қатысы жоқ дұрыс емес параметр (`low > high`, `std < 0`, `n == 0`).
6. **IEEE-754:** нөлге бөлу немесе overflow кезінде қате қайтарылмайды, `inf`/`NaN` шығады.
7. **Ыстық циклдер** `get()` арқылы емес, тікелей `as_slice()` және `kernels` арқылы жұмыс істейді.

---

## 7. Сапа талаптары

- Әр public элементте RustDoc болуы керек (`#![warn(missing_docs)]`).
- `cargo clippy --all-targets -- -D warnings` ешқандай ескертусіз өтуі керек.
- `cargo doc --no-deps` ешқандай ескертусіз өтуі керек.
- Тесттер `tests/<module>_test.rs` файлдарында жазылады. Әр функция және әр қате тармағы тестпен қамтылады. Мақсат — 100% coverage.
  Termux-та coverage-ті өлшеу мүмкін емес, себебі `llvm-profdata` нұсқасы сәйкес келмейді. Fedora-да
  `cargo llvm-cov` арқылы өлшеуге болады.
- Әр crate-те `examples/` және `benches/` (`harness = false`) болады.
