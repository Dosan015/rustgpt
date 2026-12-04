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
- `[dependencies]` ішіндегі кез келген сыртқы crate.
- `unsafe` код тек `rust-math/src/simd.rs` файлында болуы керек (пайдаланушы 2026-12-02 күні рұқсат берді). Оның әр блогында `SAFETY` түсіндірмесі болуы шарт,
  ал шекаралар қауіпсіз кодта алдын ала тексерілуі керек. Бұл `[dev-dependencies]` бөліміне де қатысты.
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
    └── rust-gpt/         tokenizer, dataset, model, trainer, inference, CLI ✅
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
| 1 | Математикалық негіз | rust-math | ✅ v0.1.0 – v0.5.0 |
| 2 | Autograd: `+ - * / pow exp log tanh relu gelu`, `loss.backward()` | rust-grad | ✅ v0.1.0 |
| 3 | NN ядросы: Linear, Activation, Dropout, Embedding, LayerNorm | rust-grad | ✅ v0.2.0 |
| 4 | Loss: CrossEntropy, MSE | rust-grad | ✅ v0.2.0 |
| 5 | Optimizer: SGD, сосын AdamW | rust-grad | ✅ v0.2.0 |
| 6 | Tokenizer: алдымен Character, сосын BPE | rust-gpt | ✅ v0.1.0 |
| 7 | Dataset: txt / jsonl / csv, batch, shuffle | rust-gpt | ✅ v0.1.0 |
| 8 | Token Embedding: `vocab × hidden` (мысалы, 5000 × 128) | rust-gpt | ✅ v0.1.0 |
| 9 | Positional Encoding/Embedding | rust-gpt | ✅ v0.1.0 |
| 10 | Attention: Q, K, V → `Q·Kᵀ` → scale → mask → softmax → `·V` | rust-gpt | ✅ v0.1.0 |
| 11 | Multi-Head Attention: heads → concat → linear | rust-gpt | ✅ v0.1.0 |
| 12 | Feed Forward: Linear → GELU → Linear | rust-gpt | ✅ v0.1.0 |
| 13 | Residual | rust-gpt | ✅ v0.1.0 |
| 14 | Transformer Block | rust-gpt | ✅ v0.1.0 |
| 15 | GPT моделі | rust-gpt | ✅ v0.1.0 |
| 16 | Training loop | rust-gpt | ✅ v0.2.0 |
| 17 | Inference | rust-gpt | ✅ v0.2.0 |
| 18 | Sampling: Greedy, Temperature, Top-K, Top-P | rust-gpt | ✅ v0.2.0 |
| 19 | Save/Load: `weights.bin`, `config.json`, `vocab.json` | rust-gpt | ✅ v0.2.0 |
| 20 | CLI: `rustgpt train / generate / tokenize / benchmark` | rust-gpt | ✅ v0.2.0 |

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

## 5b. rust-gpt

### v0.1.0 — Tokenizer, Dataset, Model ✅ (6–15-этаптар)

- **Қателер:** `Error { Math, UnknownToken, UnknownId, Io, Parse { line }, Data, Config }`. `MathError` пен `io::Error` типтерінен `From` арқылы түрленеді.
- **tokenizer:**
  - `Tokenizer` trait-і, `Vocab`, `CharTokenizer` (сұрыпталған бірегей таңбалар).
  - `BpeTokenizer::train(text, vocab_size)`: таңбалар деңгейінде, мәтін бос орын бойынша бөліктерге бөлінеді (`" word"`). Тең жиіліктерде ең кіші жұпқа басымдық беріледі. Ешбір жұп кемінде 2 рет кездеспесе, оқыту тоқтайды. Encode біріктірулерді үйренілген ретімен қайталайды.
- **dataset:**
  - std негізіндегі JSON (RFC 8259) және CSV (RFC 4180) парсерлері.
  - `load_txt`, `load_jsonl`, `load_csv`, `load_corpus` (кеңейтуі бойынша таңдайды).
  - `TokenDataset`: `split`, `random_batch`, `epoch` (араластыру мүмкіндігімен).
- **attention:** `CausalSelfAttention`: бөлек Q/K/V Linear қабаттары, `[B,T,D] → [B,H,T,d]`, масштабтау `1/√d`, `masked_fill(-inf)`, softmax, екі dropout, шығыс проекциясы.
- **transformer:** `FeedForward` (`D → 4D → GELU → D`), `Block`.
- **model:**
  - `GptConfig` (`validate`, `tiny`), `NormPosition::{Pre (әдепкі), Post}`.
  - `Gpt`: token embedding + position embedding, блоктар, соңғы LayerNorm (тек Pre-де), bias-сыз `lm_head`.
  - `forward(ids, batch) → [B,T,V]`, `loss`, `set_training`, `Module`.
- **Ауытқу:** SPEC-те post-norm сипатталған. GPT-2 сияқты Pre-norm әдепкі етіп таңдалды, ал Post-norm конфигурация арқылы қолжетімді.
- `[profile.test] opt-level = 2`: оқыту тесттері шамамен 20 есе жылдамырақ жүреді.

### v0.2.0 — Training, Inference, Sampling, Save/Load, CLI ✅ (16–20-этаптар)

- **trainer:**
  - `TrainConfig`, оның әдепкі мәндері: 1000 қадам, batch 16, lr 3e-3 → 3e-4, warmup 100, wd 0.01, clip 1.0.
  - `learning_rate_at`: сызықтық warmup, сосын cosine кестесі.
  - `train`: AdamW + `clip_grad_norm`, validation, әр қадамнан кейін callback, нәтиже `StepLog` түрінде. Сонымен қатар `evaluate` бар.
- **sampling:** `Sampler { temperature, top_k, top_p }`.
  - Сүзгілер мына ретпен қолданылады: temperature → top-k → top-p → таңдау.
  - Тең logit-тер болса, кіші id-ге басымдық беріледі.
  - `probabilities()` арқылы таңдау жасалатын үлестірімді көруге болады.
- **inference:** `generate` және `generate_with(on_token)`.
  - Контекст терезесі `block_size`. Генерация eval режимінде жүреді, кейін модельдің алдыңғы режимі қайта қалпына келтіріледі.
  - KV cache жоқ.
- **checkpoint:**
  - `config.json`, `vocab.json` (`AnyTokenizer::to_json`), `weights.bin`.
  - `weights.bin` форматы: `RGPT` | v1 | dtype | count | әр тензор үшін: rank, dims, LE деректер.
  - Жүктегенде бәрі толық тексеріледі. Файл бүлінген болса, модель өзгермейді.
- **cli:** `rustgpt train | generate | tokenize | benchmark | help`. Аргументтер мен орындау `cli` модулінде, ал `src/bin/rustgpt.rs` тек оларды шақырады.
- **rust-grad v0.3.0:** `Var::set_grad`, `optim::clip_grad_norm`.
- **JSON writer:** `Json` үшін `Display` іске асырылған, ол ықшам форматта жазады.

### Өнімділік және сапа ✅

| Қадам | Нұсқа | Нәтиже |
|---|---|---|
| Көп ағынды matmul | rust-math v0.5.0 | `parallel`: жұмыс динамикалық кезекпен бөлінеді, нәтиже бит-бітімен бірдей. Әдепкі — 1 ағын, ал `0` калибровкамен авто режимді қосады. Android/proot ортасында жылдамдық бермейді (`rust-math/README`). |
| KV cache | rust-grad v0.4.0, rust-gpt v0.3.0 | `no_grad`, `KvCache`, `forward_cached`. Генерация 11–16 есе жылдамдады, нәтижесі толық forward-пен бірдей. |
| Byte-level BPE | rust-gpt v0.3.0 | `ByteBpeTokenizer`, `Utf8Stream`, `decode_bytes`. Кез келген мәтін кодталады. |

### Fused операциялар және gemm ✅

| Қадам | Нұсқа | Нәтиже |
|---|---|---|
| Профиль | `examples/profile_ops` | GELU matmul-мен бірдей уақыт алатыны анықталды (`f64::tanh`). softmax/layer_norm-ның аралық тензорлары да көп уақыт алды. |
| Fused операциялар | rust-grad v0.5.0 | GELU 4.8×, softmax 2×, layer_norm fwd 2.7×, bwd 3.5× жылдамдады |
| Gemm micro-kernel | rust-math v0.6.0 | 4×16 регистрлік блок, нәтиже бит-бітімен бірдей, 1.65× жылдамдады |
| Нәтиже | | оқыту 1.53×, KV cache генерациясы 1.95× жылдамдады |

### Transpose-сыз matmul ✅ (rust-math v0.7.0, rust-grad v0.6.0)
- `matmul_nt`/`matmul_tn`: нәтижесі бит-бітімен бірдей. Matmul-дың backward-ы мен attention осыларды қолданады.
- Нақты нәтиже аз болды: оқыту ≈1.5%, генерация ≈3% жылдамдады. Себебі көшіруге уақыттың аз бөлігі кететін болып шықты. Backward пен forward уақытының қатынасы шамамен 1.8, бұл қалыпты.

### NEON FMA ядросы ✅ (rust-math v0.8.0)
- `simd` модулі — жобадағы жалғыз `unsafe` код. Ол `f32` үшін 4×16 тайл, aarch64-та жұмыс істейді. Шекаралар `unsafe` блогына дейін тексеріледі.
- Ядро 4.07 GMAC/s береді (қауіпсіз ядро 2.48). Модельдің forward-ы 1.33×, оқыту 1.36× жылдамдады.
- `f32` нәтижесі енді қарапайым циклмен бит-бітімен бірдей емес (FMA). Дегенмен бір машинада ағындар санына тәуелсіз детерминизм сақталады.

### Генерацияны оңтайландыру ✅ (rust-math v0.9.0, rust-gpt v0.3.3)
- **Профиль** (`profile_generation`) көрсеткендей, бір токенге кететін уақыттың тек 37%-ы ғана matmul-ға кетеді. Қалғаны кішкентай операциялар мен жад бөлу.
- **Өзгерістер:**
  - NEON 1×16 GEMV тайлы;
  - транспонирленген `B`-ның шеткі бөлігі үздіксіз оқылады;
  - KV cache-ке жаңа токен қосқанда бір рет қана көшіріледі;
  - бір токен үшін маска құрылмайды;
  - тензор құрғанда жад бөлу саны азайды.
- **Нәтиже:** генерация 831-ден 902 токен/с-қа дейін жылдамдады (+8.5%).

### `Decoder` ✅ (rust-gpt v0.4.0)
- Генерация енді slice-тар арқылы, `Var`-сыз жүреді. Барлық буфер алдын ала бөлінеді. Logits `forward`-пен f64-те 1e-12 дәлдікпен сәйкес келеді.
- Генерация жылдамдады: 4 қабат, D=128 модельде 902-ден 1410 токен/с-қа дейін (1.56×), ал 2 қабат, D=64 модельде шамамен 8.6 есе. Енді жылдамдықты GEMV, яғни жадтың өткізу қабілеті шектейді.

### AVX2+FMA ядросы ✅ (rust-math v0.11.0)
- x86_64 үшін 4×16 және 1×16 тайлдар және бір жолдық ядро. CPU мүмкіндіктері орындау кезінде анықталады.
- i3-1115G4, 2 қабат, D=64, B=4, T=64: forward 15.0-ден 5.5 мс-қа дейін (2.7×), оқыту 37.5-тен 9 мс-қа дейін (4.1×), генерация 50-ден 76 мың токен/с-қа дейін (1.5×) жылдамдады.
- **Ағындар** (2 физикалық ядро). Кіші модельде ағындар баяулатады (оқыту 9 → 12 мс). 4 қабат, D=256, T=128, B=8 модельде `--threads 2` оқытуды 1.35× жылдамдатады (465 → 347 мс), 4 ағын одан артық бермейді. `--threads 0` бұл машинада 1 ағынды таңдайды (калибровка 2× талап етеді). Әдепкі мән — 1 ағын.

### Шеткі бағандар SIMD-пен ✅ (rust-math v0.12.0)
- `n = 65` болғанда matmul шамамен 2×, `n = 15` болғанда 10× жылдамдады. Толық char-оқыту тек ≈0.5–1% жылдамдады.
- `gpt_overfits_a_small_text` 150 қадамда SIMD-сіз де 40 seed-тің 1-інде құлайтын, сондықтан 300 қадамға ұзартылды.

### Векторлық exp ✅ (rust-math v0.13.0, rust-grad v0.8.0, rust-gpt v0.4.1)
- `vmath::exp_slice`: FMA-сыз полином, биттері барлық платформада бірдей, қатесі 1 ulp-тен аз. GELU 2.8×, softmax 1.6× жылдамдады.
- Толық модель (2 қабат, D=128): оқыту 1.10×, forward 1.09×, генерация 1.07× жылдамдады.

### Оқытуды профильдеу ✅ (rust-math v0.14.0, rust-grad v0.9.0)
- gdb сэмплингі (D=128): уақыттың ≈58%-ы gemm-де еді, салмақ градиенті әр batch үшін бөлек есептелетін.
- Бір көбейтіндіге жинау, транспонирленген `A`-ны орау және ұсақ операциялар: оқыту 1.2× жылдамдады (D=64, 128, 256).

### Қазақша корпуспен оқыту ✅ (код өзгерген жоқ)
- **Корпус:** қазақша Уикипедия (`kkwiki-20261201`, CC BY-SA), 9067 мақала, 16.0 млн таңба (29.3 МБ), 6.65 млн токен. `data/` мен `models/` git-ке кірмейді.
- **Модель:** 4 қабат, D=192, 6 head, T=128, byte-BPE 1024, 2.2 млн параметр, dropout 0.
- **Оқыту:** 8000 қадам, B=16, lr 3e-3 → 1e-4, warmup 200, `--threads 2`. i3-1115G4-те 59 минут (оған BPE-ге ≈3 минут қосылады). lr 300 қадамдық сынақпен таңдалды (3e-3: 4.79, 1.5e-3: 4.86, 7e-4: 5.15; ұзақ оқытуда басқаша болуы мүмкін).
- **Нәтиже:** val loss 4.52 (500-қадам) → 2.98 (соңғы), perplexity ≈ 20, ≈ 1.8 бит/таңба. Validation небәрі 8 кездейсоқ batch, сондықтан шулы (соңғы бағалаулар 2.92–2.98). BPE бүкіл корпуста (val бөлігін қоса) үйретілді. Train/val айырмасы кішкентай: артық үйрену байқалмайды, шектеу — модель өлшемі мен оқыту ұзақтығы.
- **Мәтін сапасы:** сөздері мен қосымшалары негізінен дұрыс, мақала стилін үйренген. Мағынасы байланыспайды, деректері ойдан шығарылған, t=0.5-те «министрлік, Президент» сөздері қайталанады.

### Checkpoint және resume ✅ (rust-math v0.15.0, rust-grad v0.10.0, rust-gpt v0.5.0)
- `--save-interval N` (әдепкі 500, 0 = тек соңында), `train --resume DIR --data FILE`.
- `train_state.bin` (`RGTS`, v1) өзі жеткілікті: салмақтар, AdamW, RNG-лар, конфигурация, токенизатор, корпус fingerprint-і, checksum. Атомды жазылады.
- Талап: жалғастырылған оқыту үзілмегенімен бит-ке дейін бірдей (`resume_test.rs`: f32/f64, dropout қосулы; қолмен: `kill -9`, D=192).

### Жылдам BPE ✅ (rust-gpt v0.5.1)
- Инкременталды жұп санақтары: 29 МБ корпуста vocab 1024 үйрету 190 с-тан 3.7 с-қа түсті, 8192 — 5.1 с. Encode бөліктерді кэштейді (үйрету + encode бірге 5 с).
- Біріктірулер толық қайта санайтын эталонмен (`learn_merges_reference`, 300 кездейсоқ мәтін) және бұрынғы `models/kazakh/vocab.json`-мен бірдей.

### Ағындар пулы ✅ (rust-math v0.16.0)
- **Профиль (телефон):** оқыту қадамының 94%-ы forward/backward есептеуі, gemm ≈65%. Аллокатор ≈7%-дан аз. Процесс үлкен ядроларда жүреді (кіші ядроларда 2× баяу).
- **Себеп:** `--threads 4` 4× баяулататын, себебі әр көбейтінді сайын `thread::scope` ≈5 мс тұрады (proot ptrace). Тұрақты spin пулы: 1–40 мкс.
- **Нәтиже:** 4 ағын, 4 қабат, D=128, B=16: forward+backward 1.65–1.85×, нақты `train` 55.3 → 28.7 с (1.93×), салмақтар бит-бітімен бірдей. Генерацияға әсері жоқ. Әдепкі мән 1 болып қалды (Fedora-да әлі өлшенбеген).

### Салыстыру: Tiny Shakespeare ✅ (код өзгерген жоқ)
- **Эталон:** nanoGPT README, CPU-дағы «baby GPT»: 4 қабат, 4 head, D=128, T=64, B=12, 2000 итерация, lr 1e-3 → 1e-4, warmup 100, wd 0.1, dropout 0 → val **1.88** (MacBook CPU, ≈3 мин). GPU нұсқасы (6×384, T=256, 10.7M): 1.4697.
- **Біз (телефон, `--threads 4`):** дәл сол гиперпараметрлер, char токенизатор (65 таңба), 818 176 параметр. 19 мин. Логтағы val 1.776. Толық val (барлық 1742 терезе) **1.790**, толық train 1.620.
- **Айырмашылықтар:** бізде β2 = 0.999 (nanoGPT 0.99), weight decay барлық параметрге (nanoGPT тек 2D-ге), lm_head бөлек (nanoGPT-та embedding-пен ортақ), Linear-да bias бар. nanoGPT-тың 1.88-і 20 кездейсоқ batch бойынша.
- **Инициализация тәжірибесі** (бірдей seed, толық val):

| Инициализация | Бастапқы loss | Толық val |
|---|---|---|
| Xavier-uniform (қазіргі) | 5.22 | **1.790** |
| Тек `lm_head` N(0, 0.02) | 4.19 | 1.802 |
| GPT-2: барлығы N(0, 0.02), residual proj N(0, 0.02/√(2L)) | 4.20 | 1.878 |

  GPT-2 инициализациясы nanoGPT-тың нәтижесін (1.88) дәл қайталады, яғни айырма соның салдары. Бастапқы loss-тың ln V-дан жоғары болуы соңғы нәтижеге зиян келтірмейді. Код өзгермеді (Xavier қалды). Бір seed қана өлшенді: 0.01 айырма шу деңгейінде, ал 0.09 айырма шудан әлдеқайда үлкен.

### Келесі (ұсыныс)
- **Аллокациялар**: forward/backward буферлерін қайта қолдану. `benchmark`-та page fault уақыттың 25–45%-ын алады (glibc жадты ОЖ-ға қайтарады), ұзақ оқытуда әсері аз.
- **Сапа:** үлкенірек модель, көбірек қадам, толық корпус (96 млн таңба), validation batch-тарын көбейту.
- **Оқыту жағы:** аллокацияларды азайту, мысалы backward кезінде буферлерді қайта қолдану.

## 5c. rust-llm — ашық модельдерді таза Rust-та іске қосу (жоспар, 2026-12-03)

**Мақсат:** ақылды, қазақша білетін модельмен сөйлесу. Салмақтар ашық модельден алынады, ал оны іске қосатын қозғалтқыш (оқу, токенизатор, forward, квантизация, генерация) және кейінгі fine-tuning **таза Rust-та, тек std-мен, PyTorch-сыз** жазылады. Бұл ресурсты үнемдейді: модель телефон мен ноутбуктің CPU-ында жұмыс істейді.

Жаңа crate: `crates/rust-llm` (`rust-math`-қа тәуелді, өз нұсқасымен). `rust-gpt` өзгермейді.

### Модельдерді таңдау (2026-12-03 тексерілді)

| Модель | Лицензия | Түрі | Архитектура | Өлшемі | Қазақша | Рөлі |
|---|---|---|---|---|---|---|
| `Qwen/Qwen3-0.6B` | Apache-2.0 | instruct | Qwen3, тығыз (GQA, QK-norm, SwiGLU, RoPE) | 0.6B, vocab 151 936 | әлсіз | Қозғалтқышты тексеру: жеңіл, тіркеусіз |
| `nur-dev/farabi-1.7b` | Apache-2.0 (жүктеу үшін HF тіркелу керек) | instruct, kk/ru/en | Qwen3-1.7B негізінде | ≈ 1.7B, bf16 4.06 ГБ | KazMMLU ≈ 45.6 (commit жазбасынан, расталмаған) | Алғашқы қазақша чат-модель (телефон + Fedora) |
| `issai/Qwen3.5-4B-Kazakh` | Apache-2.0 | instruct (chat-vector), thinking | Qwen3.5 гибрид: 24 Gated DeltaNet + 8 gated attention қабаты, partial RoPE 0.25 | ≈ 4B (+ vision, оны тастаймыз), vocab 264 192 | KazMMLU 78.5, KazCulture 55.4, Belebele 85.6 (авторлардікі) | Негізгі мақсат: ең ақылды модель |
| `issai/Qwen3.5-9B-Kazakh` | Apache-2.0 | instruct | сол гибрид | ≈ 9B | KazMMLU 83.1 | Fedora-ға (int4 ≈ 5 ГБ) |
| SozKZ (50M–600M, arXiv 2603.20854) | расталмаған | тек base | Llama, тығыз | 50M–600M | Belebele кездейсоқ деңгейде | Нөлден оқытудың эталоны |

**Шешім (2026-12-03):** қозғалтқыш **Qwen3 архитектурасына** жазылады (Apache-2.0, тығыз, 0.6B–8B бір архитектурада). Салмақтарды ауыстыруға болады: ресми Qwen3 немесе оның негізінде жасалған farabi-1.7b. Қазақшаны біз өзіміз Rust-та үйретеміз (L7). Ресми Qwen3-1.7B-ні LoRA арқылы бейімдеп, нәтижені farabi-1.7b-мен (сол негіз, бірақ GPU-да бейімделген) салыстырамыз. Есептеу бағасы (шамамен, Fedora i3, 2 ядро): 1.7B-нің бір токеніне forward пен backward бірге ≈ 7 GFLOP, яғни ≈ 10 токен/с. Сондықтан LoRA (1–5 млн токен, 0.6B-де бірнеше күн) орындалады, ал толық continued pretraining (ондаған-жүздеген млн токен) бір CPU-да тым ұзақ. Сол себепті қазақшаны біршама білетін негізден бастаймыз. Qwen3.5 гибриді — L6.

Ескерілмеді: ISSAI KazLLM-1.0-8B (CC BY-NC 4.0 + Llama 3.1 шарттары) және Sherkala-8B-Chat (CC BY-NC-SA 4.0): коммерциялық емес, ал 8B телефонға үлкен.

### Кезеңдер

| Кезең | Мазмұны | Тексеру |
|---|---|---|
| L1. Салмақ файлдары ✅ v0.1.0 | safetensors парсері (8 байт ұзындық + JSON header, бұрынғы JSON парсері), `model.safetensors.index.json` бөліктері, bf16 → f32. Файлды тұтас жадқа оқымай, тензорды бір-бірлеп оқып, өз форматымызға (`RGLM`) **ағынмен** түрлендіру: 4–10 ГБ файл телефонның жадына сыймайды. | Header-дегі shape/offset-тің бәрі тексеріледі, бүлінген файл модельге тимейді |
| L2. Токенизатор ✅ v0.2.0 | HF `tokenizer.json`: byte-level BPE (`merges`, `added_tokens`), Qwen pre-tokenizer-ін (regex-ті) қолдан жазу, ChatML (`<\|im_start\|>` …) шаблоны. | `encode`/`decode` айналымы, карточкадағы мысалдармен салыстыру |
| L3. Qwen3 forward (f32) ✅ v0.3.0 | RMSNorm, RoPE (θ config-тен), GQA, Q/K RMSNorm, SwiGLU, tied embedding, KV cache, `Decoder` сияқты slice-тарда. Алдымен Qwen3-0.6B. | (1) Pytorch-сыз, **таза Python-да жазылған тәуелсіз эталон** бірнеше токеннің logits-ін береді (бір реттік, баяу, бірақ тәуелсіз); (2) қазақ/ағылшын мәтіндегі perplexity; (3) greedy чаттың мағыналы болуы |
| L4. Квантизация ✅ v0.4.0 | int8 (жол бойынша масштаб), сосын 4-бит (32 салмақтық блоктар). NEON және AVX2 int8 dot ядролары `simd.rs`-те (рұқсат етілген жалғыз `unsafe` орны). | f32 нұсқасымен logits айырмасы және perplexity-дің өсуі шектеулі (мысалы < 2%) |
| L5. Қазақша чат 🚧 v0.5.0, бағалау v0.7.0 (farabi салмағы күтілуде) | `farabi-1.7b`: `rustllm chat` CLI (ағынды шығару, temperature/top-p, repetition penalty, карточка ұсынған параметрлер). Телефонда int8/q4. | Нақты сұрақтар жиынтығы, жылдамдық (токен/с) екі машинада |
| L6. Qwen3.5 гибрид | Gated DeltaNet (causal conv1d, delta-rule рекуррентті күйі) және шығыс gate-і бар attention, partial RoPE. `issai/Qwen3.5-4B-Kazakh`, vision бөлігі оқылмайды. Сызықтық attention CPU-ға тиімді: күйі тұрақты өлшемде. | L3 сияқты тәуелсіз эталон, KazMMLU-дың шағын бөлігі |
| L7. Rust-та fine-tuning ✅ v0.6.0 | `rust-grad` арқылы LoRA: базалық салмақтар қатып тұрады (int8), тек шағын адаптерлер оқытылады. Қазақша сұрақ-жауап деректерімен, CPU-да. | LoRA-сыз/LoRA-мен val loss, gradcheck |
| L8. Нөлден оқыту (ұзақ мерзім) | SozKZ деңгейіндегі шағын Llama (50–150M) өз деректерімізбен, тиімді CPU оқытуымен. | SozKZ-дің жарияланған нәтижелерімен салыстыру |

### L1 нәтижесі ✅ (rust-llm v0.1.0)
- `safetensors`, `checkpoint` (shard-тар), `dtype`, `rglm` (v1), `convert` (ағынмен, 1M элементтік бөліктер, атомды жазу), `rustllm convert | inspect | help`. 27 тест.
- Нақты Qwen3-0.6B header-і тексерілді: 311 BF16 тензор, 1.5 ГБ. Header HTTP Range арқылы sparse файлға жазылды, себебі телефонда бос орын 816 МБ еді. Нақты деректермен толық түрлендіру әлі жасалған жоқ, ол үшін ≈ 3 ГБ бос орын керек.
- L3 үшін ескерту: `tie_word_embeddings: true` болғанымен, файлда `lm_head.weight` бөлек тұр (155.6M). Оның embedding-пен бірдей екенін тексеріп, түрлендіргенде тастап кетуге болады (311 МБ үнемделеді). HF `Linear` салмағы `[out, in]` түрінде сақталады.

### L2 нәтижесі ✅ (rust-llm v0.2.0)
- `unicode` (UCD 16.0.0 кестелері, Rust генераторы), `tokenizer` (HF byte-level BPE, Qwen pre-tokenizer-і, қосымша токендер, NFC), `tokenizer::chat` (Qwen3 ChatML), `rustllm tokenize`.
- Тәуелсіз эталондар (`tests/fixtures/gen_*.py`):
  - Python `unicodedata`: әр code point;
  - Python `re`: 3058 pre-token үлгісі;
  - jinja2: нақты чат шаблоны, 30 жағдай;
  - GPT-2 BPE циклі: нақты tokenizer.
  Сөздікті тексеру: 148 286 токеннің бәрі өзіне айналады.
- L1 нақты деректермен расталды: Qwen3-0.6B-ны түрлендіру 33 с алды, 311 тензор байтқа дейін бірдей. `lm_head.weight == embed_tokens`, сондықтан L3-те оны тастап кетуге болады (311 МБ).
- **Қазақша токендеу әлсіз:** бір токенге 1.76 таңба келеді, ал ағылшынша 3.70. Генерация мен контекст үшін бұл 2 есе шығын. Мүмкін шешім: қазақ токендерін қосу (L7 кезінде) немесе Qwen3.5-Kazakh tokenizer-і (264K vocab, оған 16K қазақ токені қосылған).

### L3 нәтижесі ✅ (rust-llm v0.3.0)
- `qwen3` (config, `Matrix` bf16/f32, forward + KV cache), `rustllm generate`. Тәуелсіз эталон: numpy f64 (`tests/fixtures/qwen3_reference.py`). Нақты 0.6B-да logits айырмасы ≤ 1.3·10⁻⁵, greedy дәл сәйкес. Кішкентай синтетикалық модель әрдайым жүретін тесттерде қолданылады.
- Телефон (1 ағын, скаляр, bf16): Qwen3-0.6B генерациясы 1.5–1.6 токен/с, жүктеу ≈ 10 с. Ағылшынша дұрыс, ал қазақшада сөзді қайталап, тұйыққа тіреледі (модельдің өлшемі шектейді).
- L4-ке келесі қадамдар: көп ағынды matmul (`rust-math` пулын ашу), int8/q4, NEON ядролары.

### L4 нәтижесі ✅ (rust-llm v0.4.0, rust-math v0.17.0)
- `rust_math::parallel::for_each_chunk` (пулдың қауіпсіз API-і), `rust_math::quant` (Q8_0, Q4_0, NEON ядросы бит-бітімен бірдей), `rust-llm`: `--threads`, prefill үшін GEMM, `.rglm` Q8/Q4, `convert --dtype q8|q4`, `rustllm perplexity`.
- Qwen3-0.6B, телефон, 4 ағын: bf16 5.2 токен/с → **Q8 ≈ 10** → Q4 ≈ 11.5 (бастапқы L3: 1.6). Q8 сапаны сақтайды (PPL ±0.7%). Q4 қазақшаны +25% бүлдіреді, ал ағылшыншаны +5.6%.
- Шектеу — жад: 4 ағынмен ≈ 5.5 ГБ/с, ал таза оқу тестінің өзі 5.7 ГБ/с береді. Келесі пайда тек байтты азайтудан шығады: мысалы, `lm_head`-ті (бір токенге оқылатын байттың 26%-ы) басқаша есептеу немесе кішірек формат (сапасын тексеру керек).

### L5 нәтижесі 🚧 (rust-llm v0.5.0, rust-math v0.18.0, rust-gpt v0.5.2)
- `session::ChatSession` (KV cache-ті қайта пайдалану, контексті қысқарту), `generation` (`generation_config.json`, repetition penalty), `ChatTemplate` (Qwen3, farabi), `rustllm chat`, `examples/kk_questions.txt`. `rust-math`: AVX2 Q8/Q4 ядросы (портативтімен бит-бітімен бірдей; кэште 2×, үлкен матрицада Q8 1.25×, Q4 1.6×). `rust-gpt`: top-k толық сұрыптаусыз.
- Fedora, 4 ағын: 0.6B Q8 27–29, 1.7B Q8 12.0, 1.7B Q4 13.9 токен/с. Қазақша PPL (1020 токен): 0.6B Q8 11.64, 1.7B Q8 7.50, 1.7B Q4 8.38 (+12%).
- Ресми Qwen3-1.7B қазақша сұрақтарға нашар жауап береді (астананы қате айтады, қайталайды), сондықтан farabi керек.
- **Қалғаны:** (1) `nur-dev/farabi-1.7b` `gated: manual`: пайдаланушы HF-те рұқсат сұрап, өзі жүктеуі тиіс, сосын config/токенизатор үйлесімін, сапасын тексеру; (2) ~~телефондағы жылдамдық~~ — өлшенді (L7 нәтижесін қараңыз).

### L7 нәтижесі ✅ (rust-llm v0.6.0, rust-grad v0.11.0)
- `finetune` модулі: Q8 база қатып тұрады, LoRA `rust-grad` арқылы оқытылады; `rustllm finetune`, `--resume` (бит-бітімен), `--adapter`. Градиенттер f64-те тексерілді, loss inference-пен сәйкес.
- 0.6B Q8, 100 қадам (800 мысал, ≈ 45 мин): val loss 2.356 → 1.976, қазақша wiki PPL 11.64 → 10.23. Жауаптар тұрақтырақ, бірақ білімі артпайды.
- 1.7B Q8, 300 қадам (2400 мысал, 5.1 сағат): val loss 2.511 → 1.549, қазақша wiki PPL 7.50 → 6.32, ағылшынша PPL 29.7 → 24.7 (нашарлаған жоқ). Негізгі пайда алғашқы 50 қадамда. Қысқа жауаптар жақсарды, бірақ фактілер мен аударма әлі сенімсіз, сұрыптап алғанда (T=0.7) қайталау бар.
- Жылдамдық: 0.6B 40–47, 1.7B ≈ 16 токен/с (2 ағын). Бұрынғы бағалау (1.7B ≈ 10 токен/с) расталды.
- Телефон (2026-12-04, v0.6.0, 4 ағын): барлық тест өтті. 1.7B Q8 ≈ 4 токен/с (жүктеу 15–17 с), Q4 ≈ 5.5 токен/с (жүктеу ≈ 10 с). Адаптер телефонда да пайда береді, қазақша PPL (343 токен): Q8 5.14 → 4.57, Q4 6.30 → 5.37. Бір сөзді сұрақта (мысалы, «city») greedy режимде жауап басқа тілге (парсыша) кетуі мүмкін, ал чат тарихы келесі жауаптарды да соған тартады. Бұл қате емес, модельдің әлсіздігі: толық сұрақ қойып, `--system` беріп, `/clear` пайдалану керек. Фактілер әлі қате («Францияның астанасы — Берлин»).
- Әрі қарай: сапалы (аударма емес) қазақша деректер (дәл осы деректермен ұзағырақ оқытудың пайдасы аз); қайталауға айып (repetition penalty); `text` жазбалары арқылы Wikipedia-ны араластыру; farabi-1.7b-мен салыстыру.

### Сұрақ-жауап бағалауы ✅ (rust-llm v0.7.0)
- `rustllm eval` пен `examples/kk_eval.jsonl` (41 сұрақ): жауап автоматты түрде тексеріледі (`answers`/`reject` сөздері, сөз басынан), қазақша жауаптар да саналады. Модельдер мен адаптерлерді енді бір санмен салыстыруға болады.
- Телефон, 1.7B Q8 (2026-12-04): LoRA-сыз **19/41**, `kk-1.7b` LoRA-мен **14/41**. Есепте екеуі де 7/7, ал география мен тарихта екеуі де нашар (3/10, 1/9 және 1/10, 1/9). Қазақша жауап: 33/33 және 32/33.
- **Қорытынды:** аударма деректермен жасалған LoRA тілді жақсартады (PPL 5.14 → 4.57), бірақ фактілерді бұзады (Париж → Берлин). Қазақстан туралы білімді base модельдің өзі де білмейді. Сапаны деректер мен жақсырақ база (farabi, Qwen3.5-Kazakh) ғана көтереді, және бұл өлшеуде көрінуі керек.

### Аралас дәлдік 🚧 (rust-llm v0.8.0)
- `convert --dtype mixed --q4 SELECTION` және `rustllm mix` (бір модельдің Q8 пен Q4 файлдарынан байтпен көшіреді, нәтижесі `--dtype mixed`-пен бірдей).
- Телефон, 1.7B, қазақша мәтін (1196 токен): Q8 PPL 5.805 (1.95 ГБ), Q4 7.011 (+20.8%, 1.24 ГБ). Ең сезімтал — `down` (+0.090 NLL; шеткі қабаттары 4 есе сезімтал), сосын gate, up; q, k, o іс жүзінде зиянсыз. **`all:4-23`** (шеткі 4+4 қабат Q8): 1.44 ГБ, PPL 6.188 (+6.6%), телефон жадына сыяды.
- `eval` (41 сұрақ) Q8 19, mix 15, Q4 18: айырма шудың шегінде. Генерация жылдамдығы телефонда өлшенбеді (шу көп).
- **Қалғаны:** таңдауды тәуелсіз мәтінде (қазақ Wikipedia, Fedora) тексеру; калибрленген Q4 (imatrix түрі); сөздікті қысқарту.

### Ресурстар (бағалау, өлшеу керек)
- Жад: 0.6B int8 ≈ 0.7 ГБ; 1.7B int8 ≈ 2 ГБ, q4 ≈ 1.1 ГБ; 4B q4 ≈ 2.5–3 ГБ (embedding кестесі 264K × 2560 = 676M параметр). Телефонда бос жад ≈ 2 ГБ. 1.7B Q8 swap-пен болса да жүреді (≈ 4 токен/с), Q4 жылдамырақ, бірақ қазақшаға зияны көбірек. 4B тек Fedora-да.
- Жылдамдық: генерацияны жадтың өткізу қабілеті шектейді (әр токенде барлық салмақ бір рет оқылады). Квантизация жылдамдықты да арттырады.
- Thinking режимі (`<think>`) ұзақ шығарады, ал CPU-да баяу. Әдепкі бойынша оны өшіру керек.

### Ашық сұрақтар
- `farabi-1.7b`-нің чат шаблоны Qwen3-тікінен өзгеше: ойлауды (`<think>`) тарихтың бәрінде сақтайды (HF API-дегі ашық метадеректерден). config.json-ы тіркелусіз оқылмады (401), сондықтан оның Qwen3-1.7B-мен дәл бірдей екенін жүктегенде тексеру керек.
- Qwen3.5-Kazakh нұсқаларының бағалауын авторлардың өздері жариялаған (thinking режимінде), тәуелсіз тексеру керек.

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
