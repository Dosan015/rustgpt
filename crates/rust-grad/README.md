# rust-grad

RustGPT-тың тензор деңгейіндегі autograd жүйесі (reverse-mode). Ол `rust-math` үстіне құрылған.
**Тек Rust Standard Library** қолданылады.

## v0.16.0 — `loss::cross_entropy_ignoring`

`cross_entropy_ignoring(logits, targets, ignore)`: мақсаты `ignore`-ге тең жолдарды өткізіп жібереді (PyTorch-тың `ignore_index`), орташа қалған жолдар бойынша, өткізілген жолдардың градиенті нөл. Мәні мен қалған жолдардың градиенттері сол жолдардағы `cross_entropy`-мен **бит-бірдей**, ештеңе өткізілмесе — `cross_entropy`-дің өзі (`fused_test`, ағын саны 1–7). Чат моделін тек жауаптарға оқыту үшін (rust-gpt v0.16.0).

## v0.15.0 — біріккен `causal_softmax`, `swiglu`, `cross_entropy`, `split_heads`/`merge_heads`

- `Var::causal_softmax(scale)`: `[…, t, t]` attention ұпайларының causal softmax-ы бір оп-та. `i`-жол — `softmax(x[i, ..=i] · scale)`, одан кейін нөлдер. Бұрынғы `scale → masked_fill(−∞) → softmax` тізбегімен forward-та да, backward-та да **бит-бірдей**: маскаланған жартысы exp-ке түспейді, ал үлкен тензорлар `parallel::for_each_chunk` арқылы бүтін жолдармен ағындарға бөлінеді.
- `Var::swiglu(up)`: `silu(gate) · up`, `silu().mul(up)`-пен бит-бірдей; σ әр бағытта бір рет есептеледі, ағындарға бөлінеді.
- `loss::cross_entropy` енді бір оп: `log_softmax(1) → pick → mean → neg`-пен бит-бірдей (forward, backward, қате тармақтары). `[n, V]` log-ықтималдықтарының орнына әр жолдың `ln Σ eˣ`-ін ғана сақтайды, жолдармен ағындарға бөлінеді. Телефон, 4 ағын, `[2048, 4096]`: 299 → 96 ms (forward 141 → 31), Nano қадамы +3…8% (431–443 → 458–468 токен/с).
- `Var::split_heads(h)` (`[b, t, h·hd] → [b, h, t, hd]`) пен `Var::merge_heads()` (кері): `reshape` + `transpose(1, 2)`-нің бір өтімдік көшірмесі (`Tensor::reshape` деректі көшіреді, сондықтан бұрын 2 көшірме еді), ағындарға бөлінеді, биттері бірдей. Телефон, 4 ағын, Nano: қадамға ≈ 275 → ≈ 100 ms, қадам +3.5–4% (459–465 → 476–481 токен/с).
- `Var::rms_norm` пен `Var::rope` ағындарға бөлінеді (rms_norm: жолдармен, `∂weight` бағандармен, әр баған жолдар ретімен жиналады; rope: бүтін `t × hd` блоктармен), биттері бұрынғы бір ағынды кодпен бірдей. Телефон, 4 ағын, Nano (бір шақыру, forward + backward): rms_norm 8.7 → 5.9, rope 5.1 → 2.7 ms; бүкіл қадам 0–2% (шу деңгейінде). `add`-ты ағындарға бөлу 0.6 ms қана берді (backward-тың екі көшірмесін бет қателері шектейді), сондықтан қалдырылмады.
- `nn::functional::{causal_softmax, swiglu}`. Тесттер: gradcheck, Python мәндері, қате тармақтары; `tests/fused_test.rs` бөлек оп-тармен 1/2/4/7 ағында бит-бітімен салыстырады (cross_entropy-ді seed 1, 0.25 және 0-мен).

## v0.14.0 — `Var::scatter_rows`

- `scatter_rows(indices, rows)`: `index_select`-тің транспонирленгені. `[n, …]` → `[rows, …]`, `k`-жол `indices[k]`-жолға қосылады (k ретімен, нөлден бастап). Градиенті — `index_select`. Mixture-of-experts қабаты эксперттердің шығысын токендердің жолдарына осымен қайтарады. gradcheck пен `<scatter(x), y> = <x, select(y)>` тексерілді.



```rust
let orthogonal = vec![true, false]; // W — матрица, b — bias
let mut opt = Muon::new(vec![w, b], orthogonal, 6e-4)?.with_weight_decay(0.1)?;
```

- `optim::Muon`: матрицалық параметрлерге Muon, қалғандарына AdamW. Muon жаңартуы: `M ← μ·M + G`, `U = G + μ·M` (Nesterov), `W ← W·(1 − lr·wd) − lr·0.2·√max(r, c)·NS₅(U)`. `0.2·√max(r, c)` (Moonshot AI) жаңартудың RMS-ін AdamW-дікіне теңестіреді, сондықтан lr мен wd ортақ. Әдепкі мәндер: μ 0.95, Nesterov, 5 итерация; AdamW бөлігі `AdamW` әдепкілерімен.
- `optim::newton_schulz(g, steps)`: квинтикалық Newton–Schulz (3.4445, −4.7750, 2.0315). Норма `f64`-те есептеледі. Тік матрицада `XᵀX` арқылы итерацияланады, яғни транспонирлеу керек емес.
- `Muon::state`/`load_state` (`MuonState`), `OptimizerState` (`AdamW | Muon`; оқыту күйі үшін). AdamW жаңартуы `adam_update` функциясына бөлінді, биттері өзгерген жоқ.
- Тексеру: NS және екі қадам тәуелсіз numpy f64 эталонымен 1e-12 дәлдікпен сәйкес; orthogonal параметр болмаса, Muon AdamW-мен бит-бітімен бірдей; resume бит-бітімен.

## v0.12.0 — Llama қабаттары

- `Var::rms_norm` (`nn::RmsNorm`, `functional::rms_norm`): `x / √(mean(x²) + eps) · weight`, бір fused оп, статистика `f64`-те.
- `Var::silu` (`Activation::Silu`): `x · σ(x)`, GELU сияқты `exp_slice` арқылы; элементтің мәні оның орнына тәуелсіз.
- `Var::rope` (`nn::Rope`): Llama-ның жартылай бөлінген RoPE-ы, `[…, t, head_dim]`, бұрыштар `f64`-те бір рет есептеледі. Backward — кері айналдыру.
- `Linear::normal(in, out, bias, std, rng)`: салмақ N(0, std²) (GPT-2/Llama инициализациясы; `new` — Xavier).
- Слайс формалары `functional::{rms_norm_slice, silu_slice, rope_slice}` автоградпен бит-бітімен бірдей (`rust-gpt`-тың `Decoder`-і үшін).
- Тексеру: f64 gradcheck; мәндер Python-нан (`math`) алынған эталонмен 1e-14 дәлдікпен сәйкес.

## v0.11.0 — `Var::custom`

- Басқа crate-тің өз операциясын (мысалы, қатып тұрған Q8 матрицаға көбейту) графқа қосу. Backward қайтарған градиенттердің саны мен shape-і тексеріледі.

## v0.10.0 — оқыту күйін сақтау

- `AdamW::state`/`load_state` (`AdamWState`), `Dropout::rng_state`/`set_rng_state`.

## v0.9.0 — оқытуды жылдамдату

- `matmul` backward-ы: ортақ салмақтың градиенті бір көбейтіндімен (`matmul_tn_sum`) есептеледі, batch сайынғы аралық матрицалар жоқ.
- `sum_to` алдыңғы осьтерді бірден қосады; `masked_fill` масканы көшірмей broadcast жасайды; dropout тармақсыз (RNG тізбегі өзгерген жоқ).
- Char-модельді оқыту (i3-1115G4): D=64, 128, 256 үшін 1.2×.

## v0.8.0 — векторлық GELU және softmax

- `gelu` мен соңғы ось бойынша `softmax`/`log_softmax` `rust_math::vmath::exp_slice` қолданады. `f32` нәтижесінің соңғы биттері өзгерді, `f64` өзгерген жоқ.
- `nn::functional::gelu_slice` — slice нұсқасы. `gelu_scalar` онымен бит-бітімен бірдей.

| f32, i3-1115G4 | Бұрын | Қазір |
|---|---|---|
| `gelu` `[4,128,512]` | 1.28 мс | 0.45 мс |
| `softmax` `[4,4,128,128]` | 1.40 мс | 0.89 мс |

## v0.7.0

- `nn::functional::gelu_scalar(x)` — `Var::gelu`-мен дәл бірдей формула, бірақ бір мән үшін.
- `LayerNorm::eps()` — slice-тармен жұмыс істейтін inference кодына керек.

## v0.6.0

- `Var::matmul_nt(b)` = `A·Bᵀ`, мысалы attention-дағы `Q·Kᵀ`. Gradcheck тесттері бар.
- `matmul` backward-ы: `∂A = ∂C·Bᵀ` (`matmul_nt`), `∂B = Aᵀ·∂C` (`matmul_tn`). Транспонирленген көшірмелер жасалмайды.

## v0.5.0 — fused операциялар

| Операция (f32, телефонда) | Бұрын | Қазір |
|---|---|---|
| `gelu` `[4,128,512]` | 21.2 мс | 4.4 мс (`f64::tanh` орнына `T` типінде `1 − 2/(1+e^{2u})` формуласы) |
| `softmax` соңғы ось бойынша fwd / bwd | 10.4 / 17.3 мс | 4.8 / 10.3 мс |
| `layer_norm` fwd / bwd | 1.45 / 8.6 мс | 0.53 / 2.4 мс |

- `Var::layer_norm(gamma, beta, eps)` — бір fused операция. Backward жабық түрдегі формуламен есептеледі, ал статистикалар `f64`-те жиналады.
  `nn::functional::layer_norm` осы операцияны шақырады. Бұрынғы composite нұсқасы `layer_norm_reference` деген атпен эталон ретінде қалды.
- `softmax`/`log_softmax`: соңғы ось бойынша fused ядро. Басқа осьтер үшін бұрынғы жол қолданылады.
- Тесттер fused нұсқаларды эталонмен салыстырады (1e-12), gradcheck-тен де өтеді.

## v0.4.0

- `no_grad(|| …)` — оның ішінде граф құрылмайды, барлық операция нәтижесі тұрақты (constant) болады. Бұл inference кезінде жад пен уақытты үнемдейді.
  Режимдер бірінің ішінде бірі қолданыла алады. Closure panic болса да, алдыңғы режим қалпына келтіріледі. `is_grad_enabled()` ағымдағы режимді көрсетеді.

## v0.3.0

- `Var::set_grad(Option<Tensor>)` — жинақталған градиентті ауыстырады (shape тексеріледі).
- `optim::clip_grad_norm(params, max_norm)` — барлық параметрлердің жалпы L2 нормасын шектейді. Шектеуге дейінгі норманы қайтарады.

## v0.2.0 — Layers, Losses, Optimizers (3–5-этаптар)

| Модуль | Мазмұны |
|---|---|
| `nn` | `Module` trait-і (`parameters`, `num_parameters`, `zero_grad`), `Linear` (Xavier), `Embedding` (`N(0, 0.02²)`), `LayerNorm` (`eps = 1e-5`), `Dropout` (inverted, seed-пен), `Activation`, `causal_mask(t)` |
| `nn::functional` | `linear`, `layer_norm`, `dropout`. Бұлар қабаттардың функция түріндегі нұсқасы, gradcheck осылар арқылы жасалады |
| `loss` | `cross_entropy(logits [n, C], targets)`, `mse` |
| `optim` | `Optimizer` trait-і; `Sgd` (`with_momentum`, `with_weight_decay`); `AdamW` (`with_betas`, `with_eps`, `with_weight_decay`) |
| Жаңа операциялар | `log_softmax(axis)`, `softmax(axis)`, `index_select(ids)`, `pick(targets)`, `masked_fill(mask, value)` |

```rust
let emb = Embedding::<f32>::new(vocab, 16, &mut rng)?;
let head = Linear::<f32>::new(16, vocab, true, &mut rng)?;
let params = emb.parameters().into_iter().chain(head.parameters()).collect();
let mut opt = AdamW::new(params, 0.05)?;

let loss = cross_entropy(&head.forward(&emb.forward(&inputs)?)?, &targets)?;
loss.backward()?;
opt.step()?;
opt.zero_grad();
```

`cargo run -p rust-grad --release --example bigram` мысалы таңбалар деңгейіндегі bigram тіл моделін оқытады да, мәтін генерациялайды.

## v0.1.0 — Autograd

`Var<T>` — есептеу графының түйіні. Ол `Tensor` мәнін сақтайды және сол мәннің қалай есептелгенін есте ұстайды.
`loss.backward()` графты кері бағытта аралап шығады да, `∂loss/∂param` мәнін әр параметрге жинайды.

```rust
use rust_grad::Var;
use rust_math::{Rng, Tensor};

let mut rng = Rng::new(0);
let x = Var::constant(Tensor::randn([32, 4], 0.0f32, 1.0, &mut rng)?);
let w = Var::param(Tensor::xavier_uniform([4, 1], 4, 1, &mut rng)?);
let b = Var::param(Tensor::zeros([1])?);

let loss = x.matmul(&w)?.add(&b)?.powf(2.0).mean()?;
loss.backward()?;
let dw = w.grad().unwrap();   // ∂loss/∂W, shape [4, 1]
```

| Топ | Операциялар |
|---|---|
| Екі кірісті (broadcasting бар) | `add` `sub` `mul` `div`, `&a + &b` |
| Бір кірісті | `neg` `scale` `powf` `exp` `ln` `tanh` `relu` `gelu` (GPT-2 tanh жуықтауы) |
| Сызықтық алгебра | `matmul` (batched, batch өлшемдері broadcast жасалады) |
| Редукциялар | `sum` `mean` (нәтижесі скаляр), `sum_axis` `mean_axis` (`keepdim` параметрімен) |
| Пішін | `reshape` `transpose` |

### Семантика

- Операция нәтижесі градиент талап етеді, егер кірістердің кем дегенде біреуі градиент талап етсе. Кірістердің ешқайсысы градиент талап етпесе, граф жазылмайды.
- Градиенттер жапырақтарда (параметрлерде) жинақталады. Әр оқыту қадамының алдында `zero_grad()` шақыру керек.
  Аралық градиенттер сақталмайды, сондықтан `backward()`-ты қайта шақырғанда градиент екі рет саналмайды.
- Кіріс broadcast жасалған болса, оның градиенті кірістің бастапқы shape-іне дейін қосындыланады.
- Backward пен графты жою (`Drop`) итеративті орындалады. 200 000 түйіннен тұратын тізбекте де стек толмайды.
- `Var` құрылымы `Rc`/`RefCell` қолданады, сондықтан ол `Send` емес.

### `gradcheck`

`gradcheck(f, inputs, eps)` аналитикалық градиентті сандық айырымдармен (`f(x+ε) − f(x−ε)) / 2ε`) салыстырады.
Әр операция осылай тексерілген, оның ішінде broadcasting, batched matmul, softmax + cross-entropy және MLP.

```sh
cargo test -p rust-grad
cargo run -p rust-grad --example xor     # 2-8-1 MLP XOR-ды үйренеді
cargo run -p rust-grad --release --example bigram
cargo bench -p rust-grad
```
