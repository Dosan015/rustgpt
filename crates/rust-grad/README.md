# rust-grad

RustGPT-тың тензор деңгейіндегі autograd жүйесі (reverse-mode). Ол `rust-math` үстіне құрылған.
**Тек Rust Standard Library** қолданылады.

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
