# rust-vulkan

RustGPT ядроларын Vulkan драйвері бар кез келген GPU-да іске қосу, **тек std-мен** (SPEC §5g). Ол кіріктірілген GPU-ларда (Intel UHD/Iris Xe, AMD APU), дискретті карталарда, телефон GPU-ларында және Mesa-ның CPU-дағы іске асыруында (lavapipe) жұмыс істейді.

Crate-тер де, `build.rs` да жоқ. Vulkan жүктегіші (`libvulkan.so.1`) мен shaderc (`libshaderc_shared.so.1`, GLSL → SPIR-V компиляторы) іске қосу кезінде `dlopen` арқылы жүктеледі. Сондықтан crate кез келген жерде жиналады, ал олар жоқ болса `Error::Unavailable` қайтарады.

## Не керек

| Не | Қайдан | Тексеру |
|---|---|---|
| Vulkan жүктегіші мен драйвер (Intel үшін Mesa ANV) | Fedora-да әдепкі бойынша бар; Ubuntu: `mesa-vulkan-drivers` | `cargo run -p rust-vulkan --release --example vk_info` |
| shaderc, `libshaderc_shared.so.1` | Fedora: `libshaderc`; Ubuntu: `libshaderc1` | сол `vk_info` (кішкентай ядро компиляцияланады) |
| Vulkan 1.1 (v0.5.0-ден; шейдерлер SPIR-V 1.3), `VK_KHR_push_descriptor`, `robustBufferAccess` | қазіргі Mesa, NVIDIA, AMD драйверлері; Android-тағы Adreno 512 (Qualcomm 1.1.87) | `vk_info`-дағы `unsupported` жолы |

- Кітапханаларды іздеу реті: `RUST_VULKAN_LIBRARY` пен `RUST_VULKAN_SHADERC` (толық жол), содан кейін жүйедегі атаулар.
- Құрылғыны жүктегіштің айнымалысымен таңдауға болады, мысалы тек lavapipe: `VK_LOADER_DRIVERS_SELECT='*lvp*'`.
- Жаңа машинада тексеру: `RUST_VULKAN_REQUIRED=1 cargo test -p rust-vulkan`.

## v0.1.0 (V1) — негіз

- `Device::list/new/best`, `DeviceInfo`. `best()` дискретті картаны, одан кейін кіріктірілгенін таңдайды, CPU-дағы іске асыруды ең соңында.
- `Buffer<T>` (`f32`, `u32`, `i32`): GPU мен CPU екеуі де жете алатын жадыдағы буфер. Кіріктірілген GPU-да бұл CPU-дың өз RAM-ы, сондықтан `upload`/`download` жай көшіру.
- `Device::compile(source, name, defines)` → `Kernel`: GLSL compute шейдерін shaderc компиляциялайды. Буферлер, push-константалар, жұмыс тобының өлшемі және shared жады SPIR-V-ден оқылады, әр `dispatch` соларға қарсы тексеріледі.
- `Commands`: бір batch-тағы dispatch-тар (араларында барьер бар), `submit()` GPU уақытын қайтарады.
- `Ops::gemm`: f32 матрицалық көбейту. Нәтиже `acc = a.mul_add(b, acc)` циклімен бит-бітімен бірдей.
- Құрылғы `robustBufferAccess`-пен ашылады: ядро буферден тыс жаза алмайды.

```rust
use rust_vulkan::{Device, Gemm, Ops};
let dev = Device::best()?;
let ops = Ops::new(&dev)?;
let a = dev.upload(&[1.0f32, 2.0, 3.0, 4.0])?;
let b = dev.upload(&[5.0f32, 6.0, 7.0, 8.0])?;
let c = dev.alloc::<f32>(4)?;
let mut cmd = dev.commands()?;
ops.gemm(&mut cmd, &Gemm::new(2, 2, 2), &a, &b, &c)?;
cmd.submit()?;
assert_eq!(c.download()?, [19.0, 22.0, 43.0, 50.0]);
```

## v0.2.0 (V2) — оқыту ядролары

Llama моделін оқытуға керек ядролардың бәрі `Ops`-та, forward және backward (rust-cuda G2-нің API-іне ұқсас, бірақ әр амал `Commands` batch-ына жазылады):

| Амал | CPU-мен салыстыру |
|---|---|
| `gemm` + `Gemm` (NN/NT/TN/TT, batch, strides, leading, offsets, `accumulate`) | бит-бітімен (`mul_add` циклі) |
| `add`, `add_assign`, `axpy` (`y + α·x`, екі рет дөңгелектеу), `scale` | бит-бітімен |
| `tokens` → `Tokens`, `embedding`, `embedding_backward` (`+=`) | бит-бітімен (`index_select`) |
| `rope_tables`, `rope` (inverse = backward), `permute_heads` | бит-бітімен (rust-grad `Rope`, f32) |
| `silu_mul`, `silu_mul_backward` | f64-пен 1e-6 (σ-дағы бөлу) |
| `rms_norm`, `rms_norm_backward` (`dx` жазу/қосу, `dw +=`) | f64-пен 1e-6 / 1e-5 |
| `causal_softmax`, `softmax_backward` | f64-пен 1e-6 / 1e-5 |
| `cross_entropy` (logits орнына градиент, жол бойынша loss) | f64-пен 1e-6 |
| `adamw` + `AdamWStep` | m, v бит-бітімен; параметр ≤ 1e-6·lr |
| `sum_squares` (градиент нормасы үшін) | f64-пен 1e-6 |

Неге бәрі бит-бітімен емес: Vulkan-да `+`, `−`, `×` дұрыс дөңгелектенеді, бірақ бөлу, `sqrt`, `log` бірнеше ulp қатемен есептеледі, ал Intel-де (Mesa ANV) `f64` жоқ. rust-grad жол қосындыларын `f64`-те жинайды, GPU `f32` ағашында. `exp` — rust-math-тың `exp_f32`-нің дәл көшірмесі (биттері бірдей, тек 2⁻¹²⁶-дан кіші нәтижелер нөлге айналуы мүмкін). Барлық қосынды тұрақты ретпен, сондықтан GPU нәтижесі әр іске қосуда бірдей.

Маңызды: Mesa ANV GLSL-дің `fma`-сын көбейту + қосуға бөліп, кейін қайта біріктіреді, бірақ `precise` болса немесе сол көбейтінді шейдерде басқа жерде де болса біріктірмейді. Сондықтан `fma`-ға арқа сүйейтін дөңгелектеу түзетулері (Newton бойынша бөлу) жұмыс істемейді. `precise` тек `fma`-сыз өрнектерде қолданылады.

## v0.3.0 (V3) — GPU-дағы Llama моделі

`GpuModel::new(&device, &gpt)` CPU-дағы `rust_gpt::Gpt<f32>`-ты (тек Llama, pre-norm, expert-сіз) GPU-ға көшіреді. Параметрлер `Gpt::parameters()` ретімен тұрады, `copy_to(&gpt)` оларды CPU моделіне қайтарады, сондықтан checkpoint файлдары `rustgpt`-тікімен бірдей.

- `forward_backward(ids, targets, batch, grad_scale, seed)`: forward, орташа cross-entropy және backward. Бүкіл қадам бір `Commands` batch-ына жазылып, бір рет жіберіледі. Градиенттер `+=` арқылы жиналады (градиент жинақтау тегін), `zero_grad()` нөлдейді.
- `loss`, `logits`, `gradient_norm`, `scale_gradients`, `set_parameter`, `last_gpu_time`.
- Dropout v0.4.0-де қосылды (`forward_backward`-тың `seed` аргументі).
- Тексеру (`tests/model_test.rs`): logits, loss және әр параметрдің градиенті CPU-дағы f64 моделімен салыстырылады (logits < 1e-5, loss < 1e-5, градиенттер < 2e-4), тегіс және тегіс емес пішіндерде; қайталанған қадам бит-бітімен бірдей.

Оқыту қадамының жылдамдығы (forward + backward, optimizer-сіз; `cargo run -p rust-vulkan --release --example vk_train_bench`, GPU мен CPU кезектесіп, CPU 2 ағын):

| Модель | Параметр | GPU, токен/с | CPU, токен/с | GPU/CPU |
|---|---|---|---|---|
| 4L D128 T128 B16 V4096 | 1.9M | 25 644 | 3 276 | 7.8× |
| 8L D256 T256 B8 V8192 | 10.6M | 6 828 | 909 | 7.5× |
| L8: 12L D512 T512 B2 V8192 | 46.3M | 1 168 | 222 | 5.2× |

L8-де GPU ≈ 360 GFLOP/с тиімді жұмыс істейді (6·N·токен/с + attention).

## v0.4.0 (V4) — `rustgpt-vk train`

```sh
cargo run -p rust-vulkan --release --bin rustgpt-vk -- devices
cargo run -p rust-vulkan --release --bin rustgpt-vk -- train --data FILE --arch llama --tokenizer byte-bpe --vocab-size 2048 --out DIR
cargo run -p rust-vulkan --release --bin rustgpt-vk -- train --resume DIR --data FILE
touch DIR/STOP     # келесі қадамнан кейін күйді сақтап тоқтайды
```

- Флагтар мен файлдар `rustgpt train`-дікі (`config.json`, `vocab.json`, `weights.bin`, `train_state.bin`, `--cache`). Генерацияны `rustgpt generate` жасайды. `--device N` — `devices` тізіміндегі нөмір (әдепкі: ең жақсысы).
- Тек pre-norm Llama (`--arch llama`), MoE-сіз, AdamW. Muon/MoE жүгірісін `rustgpt` немесе `rustgpt-gpu` жалғастырады.
- `train::train_resumable[_until]`: CPU trainer-дің циклі (сол батчтар, кесте, clipping), AdamW моменттері GPU-да. Сол құрылғыда resume бит-бітімен; `rustgpt`/`rustgpt-gpu` да жалғастыра алады (бит-бітімен емес).
- Dropout (`Ops::dropout`) rust-cuda-ның маскасын береді (splitmix64 хэші, сол seed-тер мен орындар); CPU маскаларды басқаша алады.
- Тексеру (`tests/train_test.rs`): dropout-сыз CPU trainer-мен loss/норма/салмақ 1e-4, үйренеді, resume және STOP бит-бітімен, күй айналымы, CLI end-to-end.

Нақты оқыту (`data/small.txt`, dropout 0.1, CPU = `rustgpt train` 2 ағын):

| Модель | Vulkan | CPU | GPU/CPU |
|---|---|---|---|
| 4L D256 T128 B16, byte-BPE 2048, 60 қадам | 9.0 с (≈ 14 500 токен/с) | 57.0 с | 6.3× |
| L8: 12L D512 T512 B2×4, V8192, 46.3M | ≈ 1 095 токен/с | ≈ 222 токен/с | ≈ 4.9× |

## v0.5.0 — Vulkan 1.1, телефонның GPU-ы

- Құрылғыдан Vulkan 1.1 сұралады, shaderc SPIR-V 1.3 шығарады (бұрын 1.2 / 1.5): Android-тағы Adreno 512 (Snapdragon 660) осылай іске қосылады. Intel UHD мен lavapipe-те барлық тест өтеді, GEMM жылдамдығы өзгермеді.
- Телефонда: `pkg install shaderc`, содан кейін Android-тың жүктегішімен (Termux-тың жүктегіші тек lavapipe-ті көреді; драйвер қатар ашуды көтермейді):

  ```sh
  RUST_VULKAN_REQUIRED=1 RUST_VULKAN_LIBRARY=/system/lib64/libvulkan.so cargo test -p rust-vulkan -- --test-threads=1
  ```

  Adreno-да барлық 45 тест өтеді (v0.5.1-ден; v0.5.0-де бит-бітімен GEMM-нің 3 тесті бірнеше ulp-ке ерекшеленді, төменде).
- `examples/vk_bandwidth`: GPU мен CPU-дың жадты оқу жылдамдығы, бір процесте кезектесіп (256 МБ, ГБ/с):

| Құрылғы | GPU | CPU 1 ағын | CPU барлық ағын |
|---|---|---|---|
| Fedora, Intel UHD (TGL GT2) | 44.5–47.2 | 8.9 | 22.0 (4) |
| Телефон, Adreno 512 | 8.1–9.1 | 2.7–4.9 | 4.4–6.3 (4) |

## v0.5.1 — `Device::fused_fma`

Adreno 512 GLSL `fma`-ны **екі рет** дөңгелектейді: `a·b`-ны f32-ге, содан кейін `+ c`-ны (`examples/vk_float_probe`: 1M кездейсоқ үштіктің 100%-ы `(a·b)+c`-мен бірдей, `mul_add`-пен 80%; 16 мүшелі fma тізбегі 100% / 41%). Vulkan бір рет дөңгелектеуді талап етпейді. Mesa ANV мен lavapipe бір рет дөңгелектейді.

- `Device::fused_fma()` мұны бір ағынды ядромен бір рет өлшеп, есте сақтайды (x = 1 + 2⁻¹², c = −(1 + 2⁻¹¹): `fma(x, x, c)` бір дөңгелектеуде 2⁻²⁴, екіде 0).
- `Ops::gemm` бір дөңгелектейтін құрылғыда `acc = a.mul_add(b, acc)` циклімен, екі дөңгелектейтінде `acc = a * b + acc` циклімен бит-бітімен бірдей; GEMM тесттері эталонды осыған қарай таңдайды. `vk_info` мұны да көрсетеді.
- Тесттер: Adreno 512, lavapipe (телефон) 45/45.

## v0.5.2 — Q8 GEMV бенчмаркы

`examples/vk_q8_gemv`: бір токенді генерациялаудағы `Q8_0` матрица × вектор көбейтіндісі GPU-да, rust-math-тың CPU ядросымен (`Q8Matrix::matvec_rows`, rust-llm сияқты 16 жолдық тапсырмалармен) кезектесіп. Әдепкі пішіндер — Qwen3-1.7B қабатының матрицалары және 32768 жолдық шығыс басы (`--vocab`), соңында бір токеннің барлық көбейтінділерінің бағасы.

- GPU нәтижесі CPU-мен **бит-бітімен бірдей** (әр жолы тексеріледі): блоктың бүтін қосындысы дәл, `sum · (s_w · s_x)` FMA-сыз `k mod 4` жолағына `k` ретімен қосылады, соңында `(l0 + l1) + (l2 + l3)`. Жолдың 4 жолағының әрқайсысы — бір ағынның ретті тізбегі; ағын `ROWS` жолдың жолақтарын ұстап, x блогын бір рет жүктейді.
- Нұсқалар: `ROWS` 1/4, бүтін немесе float көбейту (i8 көбейтінділері мен олардың блоктағы қосындысы < 2²⁴, сондықтан float та дәл), салмақтар CPU ретінде немесе GPU-ға қайта реттелген (`tile_rows`). «read» — сол байттарды жай ағынмен оқу (шек).
- GPU уақыты 16 көбейтінді бір batch-та (Adreno жиілігін тек ұзақ жүктемеде көтереді: 16 МБ бір dispatch 4.6 ГБ/с, 256 МБ 10.6); «wall» — бір көбейтіндінің submit + күту уақыты.
- CPU уақыты да 16 қатарлас көбейтіндіден (генерациядағыдай пул жұмысшылары айналып тұрады; үзілістен кейінгі жалғыз көбейтінді ұйықтаған жұмысшыларсыз басталады).

```sh
RUST_VULKAN_LIBRARY=/system/lib64/libvulkan.so cargo run -p rust-vulkan --release --example vk_q8_gemv   # телефон
cargo run -p rust-vulkan --release --example vk_q8_gemv [-- --gpu-only] [-- --threads 2] [-- ROWS COLS ...]
```

Телефон, Adreno 512 (2026-12-16, түзетілген CPU өлшеуімен 2 жүгіріс, GPU 647 МГц), ГБ/с (квант + масштаб):

| Матрица | GPU ең жақсы (64/4f, 64/4ft) | read | CPU ең жақсы (1 немесе 4 ағын) |
|---|---|---|---|
| q/o 2048×2048 | 3.7 | 12.1–12.5 | 3.8–5.0 |
| k/v 1024×2048 | 3.7 | 13.0–13.5 | 4.1–4.6 |
| gate/up/down (6144) | 3.7 | 11.3–11.9 | 5.7–6.3 |
| head 32768×2048 | 3.5 | 10.9–11.1 | 9.0–9.3 |
| **бір токен (28 қабат + бас)** | **450 мс** (бір submit-пен 597–605) | | **294–296 мс** (4 ағын) |

Телефонда ядро оқу шегінің ≈ 30%-ына жетеді, CPU 4 ағын одан ≈ 1.5× жылдам. Өлшенгендер: көп жолды топтау (`ROWS` 4: 1-мен салыстырғанда −25%), float көбейту (−8%), tile реті (±5%); пайдасыздары: x-ті int массиві етіп беру (жүктеу саны артып, баяу), x байттарын бір рет ашу (компилятор өзі жасайды), `ROWS` 8 (регистрлер жетпейді), тұрақты/толық grid айырмасы жоқ. Fedora-ның Intel UHD-ында әлі өлшенбеген.

## v0.6.0 — `Ops::q8_matvec`

Q8 GEMV ядросы (бенчмарктағы 64/4ft нұсқасы) енді API-де. Нәтиже rust-math-тың `Q8Matrix::matvec_rows`-імен (оның NEON, AVX2 және portable ядроларымен) әр құрылғыда бит-бітімен бірдей.

```rust
use rust_math::quant::quantize_q8;
use rust_vulkan::{Device, Ops};
let ops = Ops::new(&Device::best()?)?;
let w = ops.q8_weights(&quants, &scales, rows, cols)?;   // бір рет: GPU ретіне қайта реттеп жүктейді
let mut x = ops.q8_vector(cols)?;
let (mut xq, mut xs) = (Vec::new(), Vec::new());
quantize_q8(&activations, &mut xq, &mut xs)?;
x.upload(&xq, &xs)?;
let out = ops.device().alloc::<f32>(rows)?;
let mut cmd = ops.device().commands()?;
ops.q8_matvec(&mut cmd, &w, &x, &out)?;                  // басқа ops-пен бір batch-қа
cmd.submit()?;
```

- Тексерістер `Q8Matrix::from_parts`-тағыдай: бағандар 32-нің еселігі, ұзындықтар, масштабтар ақырлы және ≥ 0.
- Бір көбейтіндіге бөлек submit баяу (Fedora-да токенге 75–86 мс, CPU 55 мс): пайда бүкіл токен бір `Commands` batch-ында жүргенде ғана.
- Тесттер: Adreno 512 мен lavapipe-те 48/48. `vk_q8_gemv`-тің `Ops` бағаны 64/4ft-пен бірдей жылдамдықта.

## v0.14.0 — граф қозғалтқышының Vulkan орындаушысы (SPEC §5i E6)

`rustllm-vk --engine graph` модельді rust-llm-дің операциялар графы ретінде жүргізеді (`VkGraph`, `VkGraphEngine`). Енді iGPU-да Qwen3/Llama ғана емес, **Qwen3.5 (DeltaNet), Mistral (терезе) және Gemma 3** де жүреді, матрицалары Q8, Q4, bf16, f32 немесе аралас. Mistral мен Gemma 3 флагсыз да графқа барады. `rustllm-vk eval` те қосылды.

```sh
rustllm-vk eval --model models/qwen3.5-4b-q4.rglm --file crates/rust-llm/examples/kk_eval_test.jsonl --engine graph
rustllm-vk chat --model models/gemma3-1b-q8.rglm          # Gemma 3: графқа өзі барады
```

```rust
use rust_llm::rglm::Rglm;
use rust_vulkan::{Device, Ops, VkGraph, VkGraphEngine};
let ops = Ops::new(&Device::best()?)?;
let graph = VkGraph::load(&ops, &Rglm::open("models/qwen3.5-4b-q4.rglm")?, None)?;
let mut e = VkGraphEngine::new(&graph, 2048)?;
let logits = e.forward_all(&[9707, 11, 1879])?;
```

- Бір токен бір `Commands` batch-ында. Qwen3/Llama операциялары `GpuDecoder`-дің dispatch-тары, сол ретпен (бірдей `Ops` ядролары, ортақ `record_attention`), сондықтан Q8 файлда логиттер декодермен **бит-бітімен бірдей** (`the_graph_gives_the_decoder_bits`: Qwen3 байланған/бөлек, Llama, шектелген сөздікпен және онсыз, 40 қадам; prompt пен truncate те).
- Жаңа ядролар (`kernels/graph.comp`): `Q4_MATVEC` (rust-math `row_dot`-тың биттері: блок қосындысы дәл бүтін, 4 жолақ `k mod 4`), `FLOAT_MATVEC` (f32 / bf16, `dot`-тың 8 жолағы), `ROPE_PART` (жартылай RoPE, бірнеше кесте), `SCALE_OUT`, `GELU_MUL`, `DEINTERLEAVE`, `SIGMOID_MUL`, `GATED_RMS_NORM`, `CONV_SILU`, `DELTA_PREP`, `DELTA_STEP`. `decode.comp`-тың attention-ы терезені (`first`) біледі. Граф тек өзі қолданатын ядроларды жүктегенде компиляциялайды (`ops.compiled()` токендерде өзгермейді).
- Түйін буферлері liveness бойынша пулда (бірдей өлшемді буфер соңғы оқушысынан кейін қайта қолданылады), кванттық көшірме ені бойынша біреу. Әр түйінге жеке буфер декодерден 5–7% баяу еді; пулмен 2–3%.
- Жүктеу: `GraphModel::load` салмақтарды host-қа оқиды, әр салмақ GPU-ға жүктелген бойда host-тан босатылады; host-та тек ендіру кестесі қалады. Үлкен матрицалар буферге сыймаса жол-бөліктерге бөлінеді.
- Тесттер (`tests/graph_test.rs`, Intel UHD және lavapipe, 6/6): Q4/bf16/f32 Qwen3/Llama, Qwen3.5 (Q8/Q4/bf16/f32, prompt, truncate сақталған күйге), Mistral (терезе 7, терезесіз логиттер өзгереді), Gemma 3 — бәрі CPU графымен 1e-5 ішінде (f32/bf16 ≤ 1.3e-5); тек Q8-де 8-бит кванттың шекарада ауысуы бір қадамды ≈ 1e-2-ге жылжытады.
- Fedora (Intel UHD, 2026-12-26): Qwen3-1.7B Q8 декод 16.5 → 16.1, prompt 16 токен 19.2 → 18.6 ток/с (декодер → граф, кезектесіп 2 раунд). **Qwen3.5-4B-Kazakh Q4: декод 9.6–9.8 ток/с (контекст 512: 9.0), prompt 11.7** — CPU 2 ағынмен 4.4 / 8.9; процестің RSS-і 2.7 GB; `eval --engine graph` `kk_eval_test` 126/141 (CPU Q4 126), 14.3 мин.

## v0.13.0 — prompt-та head жоқ, `rustllm-vk bench`

`GpuDecoder::advance(token)` токеннің кілттері мен мәндерін ғана сақтайды: output head есептелмейді, logits оқылмайды. `rustllm-vk` prompt-тың соңғысынан басқа токендерін осымен өткізеді; кэштің биттері `forward`-тағыдай (`advance_stores_the_bits_of_forward`). Adreno 512, 1.7B Q8, 32 токен prompt: 19.96 → 15.28 с. `rustllm-vk bench` — `rustllm bench`-тің GPU нұсқасы (bf16 KV-дан бас тартады).

## v0.12.0 — `train --special on`, `--phrases N`

Корпус пен токенизаторды `rust_gpt::cli::training_corpus` дайындайды (rust-gpt v0.19.0), сондықтан флагтар `rustgpt train`-дегідей. GPU коды өзгерген жоқ.

## v0.11.0 — `rustgpt-vk sft`

```sh
rustgpt-vk sft --model models/nano-mix --data data/kk/chat/chat.jsonl --out models/nano-mix-chat --steps 10000
rustgpt-vk sft --resume models/nano-mix-chat --data data/kk/chat/chat.jsonl     # STOP-тан кейін
rustgpt chat --model models/nano-mix-chat
```

- Флагтар мен файлдар `rustgpt sft`-тікі. Loss тек жауаптарға есептеледі.
- `Ops::targets(ids, vocab, ignore)` → `Targets`, `Ops::cross_entropy_ignoring`: өткізілген жолдың loss-ы мен градиенті 0, қалғандары маскасыз ядромен бит-бітімен. `GpuModel::{loss, forward_backward}` `dataset::IGNORE`-ды өткізіп, қалғанының орташасын алады.
- Fedora, Nano (6.92M, B8 T256, сөздік 4099): ≈ 8 200 токен/с.

## v0.10.0 — CPU көшірмесінсіз жүктеу (`GpuQwen3`)

Модельдің салмақтары енді `GpuQwen3`-те, KV кэш пен уақытша буферлер `GpuDecoder`-де. `GpuQwen3::load` `.rglm` файлын тензор-тензорлап оқып, бірден GPU-ға жүктейді. Host-та тек ендіру кестесі қалады (әр токенге бір жолы оқылады). Бұрын `GpuDecoder` толық CPU `Qwen3`-ті қарызға алатын, сондықтан модель жадта екі рет тұратын.

```rust
use rust_llm::rglm::Rglm;
use rust_vulkan::{Device, GpuDecoder, GpuQwen3, Ops};
let ops = Ops::new(&Device::best()?)?;
let model = GpuQwen3::load(&ops, &Rglm::open("models/qwen3-1.7b-q8.rglm")?, None)?;  // None: толық шығыс сөздігі
let mut gpu = GpuDecoder::new(&model, 2048)?;
let logits = gpu.forward(9707)?;
```

- Q8 матрицалар файлдан байт күйінде оқылып, бөлік-бөлігімен tile етіледі, бүкіл матрицаның `i8` көшірмесі жасалмайды. Host-тағы ең үлкен уақытша жад — бір матрица (1.7B-де шығыс кестесі, 311 MB) мен бір бөлік.
- `GpuQwen3::from_model(&ops, &qwen3)` бұрынғы жол (жүктелген CPU модельден), тесттер мен салыстыру үшін. Екеуі бит-бітімен бірдей логит береді (`loading_from_the_file_gives_the_bits_of_the_loaded_model`: Qwen3 байланған/бөлек, Llama, шығыс сөздігімен және онсыз).
- `rustllm-vk` модельді `GpuQwen3::load` арқылы жүктейді (rust-llm v0.16.0: `Backend::load`). `vk_decode_bench` GPU-ны да файлдан жүктейді және GPU-дағы көлемін шығарады.
- Телефон (Adreno 512, 1.7B Q8, 24 токен): енді жүреді. Процестің ең үлкен RSS-і 2.64 GB (бұрын ≈ 3.9 GB керек еді, сыймайтын). 1.65 токен/с, CPU 4 ағынмен 4.14 токен/с: Adreno-ның Q8 GEMV-і CPU-дан баяу (v0.5.2-дегі өлшемге сай). Мәтін басы `rustllm`-нікімен бірдей.

## v0.9.0 — kernel-дер алғаш қолданылғанда компиляцияланады

`Ops::new` енді ештеңе компиляцияламайды (тек shaderc-тің барын тексереді). Әр kernel өзінің бірінші dispatch-ында shaderc-пен компиляцияланады, компиляция қатесін сол шақыру қайтарады. Бұрын барлық 29 kernel `Ops::new`-да компиляцияланатын: Intel UHD-де 4.6 с, ал декодерге олардың алтауы ғана керек.

- `Ops::compile_all()` бәрін бірден компиляциялайды: `GpuModel::new` (оқыту барлығын дерлік қолданады) мен бенчмарктар оны шақырады, өлшеуге компиляция кірмеуі үшін. `Ops::compiled()` → (компиляцияланғаны, барлығы).
- `GpuDecoder::new` өзі қолданатын алты `Ops` kernel-ін компиляциялайды, сондықтан бұл уақыт жүктеуге кіреді, бірінші токенге емес.
- rust-llm v0.15.1: `generate`-тің «loaded in» уақытына backend-тің engine-ін жасау да кіреді (GPU-да салмақтарды жүктеу, ≈ 2 с).
- Fedora, 1.7B Q8, `rustllm-vk generate` (42 токендік prompt, 24 токен): wall 20.1 → 12.6–12.9 с (`rustllm` 12.7 с). `ops_test` 4.4 → 1.9 с.
- Тесттер: `kernels_compile_on_first_use` (`Ops::new`-дан кейін 0/29, `add` екі рет шақырылса 1, `compile_all`-дан кейін 29); `decode_test` токендер жаңа kernel компиляцияламайтынын тексереді.

## v0.8.0 — `rustllm-vk`: generate мен chat GPU-да (D2)

`rustllm generate | chat`-тің GPU нұсқасы. Флагтары мен модель файлдары `rustllm`-дікімен бірдей, тек модельдің forward-ы GPU-да жүреді (`GpuDecoder`). Токенизатор, іріктеу (sampling), айыппұлдар, чат шаблоны мен кэшті қайта пайдалану rust-llm-дің өз кодында қалады.

```sh
cargo run -p rust-vulkan --release --bin rustllm-vk -- devices
cargo run -p rust-vulkan --release --bin rustllm-vk -- generate --model models/qwen3-1.7b-q8.rglm --prompt "Қазақстанның астанасы" --tokens 64
cargo run -p rust-vulkan --release --bin rustllm-vk -- chat --model models/qwen3-1.7b-q8.rglm --temperature 0.7 [--device N] [--vocab V.json]
```

- `rust_vulkan::llm`: `parse` (`--device N`, `devices`, қалғаны `rust_llm::cli::parse`; `--adapter` мен басқа командалар қабылданбайды), `Gpu` (`rust_llm::session::Backend`), `run`. `GpuDecoder` енді `rust_llm::session::Engine`-ді де жүзеге асырады: бірнеше токенді бірінен соң бірін өткізеді.
- Модель: Qwen3 немесе Llama, қабат матрицалары мен шығыс кестесі Q8 (`rustllm convert --dtype q8`). Q4, аралас файлдар, Qwen3.5 және LoRA тек `rustllm`-де. Жад: модель екі рет жүктеледі (≈ 2 × файл).
- Prompt токен-токендеп өтеді: GPU `rustllm`-дің генерация жолымен (Q8 активациялары) логиттер деңгейінде ≈ 2e-7 дәлдікпен сәйкес. `rustllm` prompt-ты бір batch-пен f32 GEMM арқылы өткізеді, бұл логиттерді ≈ 2e-2-ге жылжытады (шағын модельде өлшенді). Сондықтан жауаптар `rustllm`-нікінен тең дерлік токендерде ажырауы мүмкін, екеуі де модельдің дұрыс шығысы.
- Тесттер (`tests/llm_test.rs`): парсинг; `generate` (greedy және seed-пен іріктеу) мен екі айналымды `chat` (кэшті қайта пайдалану, `/clear`) GPU-да және бір-бірлеп жүретін CPU backend-інде бірдей мәтін береді; engine-нің бірнеше токені, `truncate`, қателер (сыймайтын токендер, кестеден тыс токен, ұзын контекст, bf16 модель). Adreno 512 мен lavapipe-те 3/3.
- **Үлкен матрицалар бөлінеді:** бір storage buffer `maxStorageBufferRange`-тен (lavapipe мен Adreno-да 128 MiB) аспауы керек, ал Qwen3-1.7B-нің шығыс кестесі (151 936 × 2048 Q8) 311 MB. `Q8Weights` енді жолдар бөлігінен тұрады (әрқайсысы өз буферінде, tile ретімен), `q8_matvec` әр бөлікке бір dispatch жібереді (`row0` ығысуымен). Нәтиже бит-бітімен бірдей (`q8_weights_split_into_parts_give_the_same_bits`; `Ops::q8_weights_with_limit`, `Q8Weights::parts`).
- Телефонда: `RUST_VULKAN_LIBRARY=/system/lib64/libvulkan.so` болмаса Termux loader-і тек lavapipe-ті көреді (CPU-дағы Vulkan, жылдамдыққа мағынасы жоқ). Adreno-ның Vulkan жады 1859 MB, ал 1.7B Q8-тің GPU көшірмесі ≈ 1.95 GB (+ CPU көшірмесі): `--vocab`-пен (шығыс кестесі кішірейеді) де шекарада.
- Fedora (Intel UHD, 2026-12-16): 1.7B Q8 `rustllm-vk` 15.6 токен/с, `rustllm --threads 4` 10.3. Нақты модельде логиттер әр қадамда ≈ 2e-2-ге ажырайды (кванттау шуы, қазақша NLL бірдей), сондықтан ұзақ жауаптар бөлек жолға түсуі мүмкін.

## v0.7.0 — `GpuDecoder`: Qwen3/Llama генерациясы GPU-да (D1)

rust-llm-дің `Qwen3`-ін (Qwen3 және Llama, `--dtype q8` файлы) GPU-ға жүктеп, бір токенді бүкіл қабаттарымен **бір `Commands` batch-ында** өткізеді. Нәтижесі `Qwen3::forward`-тың логиттерімен бірдей.

```rust
use rust_llm::{qwen3::Qwen3, rglm::Rglm};
use rust_vulkan::{Device, GpuDecoder, Ops};
let model = Qwen3::load(&Rglm::open("models/qwen3-1.7b-q8.rglm")?)?;
let ops = Ops::new(&Device::best()?)?;
let weights = rust_vulkan::GpuQwen3::from_model(&ops, &model)?;   // v0.10.0-ден: GpuQwen3::load
let mut gpu = GpuDecoder::new(&weights, 2048)?;   // KV cache: 2048 позиция
let logits = gpu.forward(9707)?;                       // келесі токеннің логиттері
```

- Бір токеннің жолы: RMSNorm → `Ops::q8_quantize` → `q8_matvec` (q, k, v) → q/k нормалары (Qwen3) → RoPE → KV cache → attention (`kernels/decode.comp`: scores, softmax, мәндер) → o → residual → FFN (gate, up, SwiGLU, down) → … → соңғы норма → шығыс кестесі. Ендіру жолы host-та оқылады.
- `Ops::q8_quantize`: rust-math-тың `quantize_q8`-і GPU-да. Бөлу амалы құрылғының өзінікі, сондықтан масштаб соңғы биттерде, ал шекарадағы квант ±1-ге ажырауы мүмкін.
- Дәлдік: көбейтінділер мен attention scores CPU-дың биттерін береді. RMSNorm (CPU-да f64), softmax, SiLU және квантизация құрылғының бөлуі мен `exp`-ін қолданады. Тесттерде логиттер CPU-дан ≈ 3e-7 (ең үлкен логитке қатысты) ауытқиды. Кейде бір активация кванты шекарада көршісіне ауысады (lavapipe-те 40 токеннің біреуінде), сонда сол қадамда айырма 7e-3-ке дейін жетеді.
- Шектеулер (D1): тек Q8 (Q4 жоқ), LoRA жоқ, Qwen3.5 жоқ, бір уақытта бір токен (prompt та токендеп өтеді), KV cache f32 және алдын ала бөлінеді (`2 · қабат · context · kv_heads · head_dim · 4` байт). CPU үлгісі де жадта тұрады (≈ 2 × файл).
- Тесттер (`tests/decode_test.rs`): Qwen3 (байланған және бөлек lm_head), Llama (Llama 3 RoPE масштабы), 40 токен, қысқартылған шығыс сөздігі, `truncate`/`clear`, қателер. Adreno 512 мен lavapipe-те өтеді.
- Бенчмарк: `cargo run -p rust-vulkan --release --example vk_decode_bench -- models/qwen3-1.7b-q8.rglm [--tokens 64] [--threads 4] [--gpu-only]`. GPU мен CPU әр токенде кезектесіп өлшенеді, логит қатесі мен greedy токендердің сәйкестігі де шығады. Fedora-да әлі өлшенбеген.

## Жылдамдық (Fedora, i3-1115G4, Intel UHD TGL GT2, 2026-12-15)

`cargo run -p rust-vulkan --release --example vk_gemm_bench [-- --gpu-only]`, GFLOP/с:

| M×K×N | GPU жалғыз | GPU (CPU-мен кезектесіп) | CPU 1 ағын | CPU 2 ағын |
|---|---|---|---|---|
| 512³ | 457 | 444 | 98 | 161 |
| 1024³ | 489 | 351 | 72 | 144 |
| 2048³ | 517 | 434 | 52 | 144 |
| 2048×512×2048 | 521 | 491 | 65 | 152 |
| 1000×700×300 | 268 | 266 | 94 | 172 |
| 2048×512×65 | 152 | 150 | 72 | 149 |

- CPU мен кіріктірілген GPU бір қуат шегін (12–28 Вт) бөліседі: CPU жұмыс істеп тұрғанда GPU баяулайды.
- Тегіс емес пішіндер (m, n 64-ке, k 16-ға еселі емес) шекарасы тексерілетін ядроға түседі, ол баяуырақ.
- v0.2.0: транспонирленген көбейтінділер де векторлы ядрода (4096×512 · 512×512): NN 524, NT (`dy·Wᵀ`) 506, TN (`xᵀ·dy`, k = 4096) 456 GFLOP/с. Шекарасы тексерілетін ядрода NT 340, TN 198 болатын.

Басқа ядролар (тек GPU, L8-ге жақын пішіндер; өлшеу шуы ±50%-ға дейін, себебі қуат шегі):

| Ядро | Пішін | мс | ГБ/с |
|---|---|---|---|
| `rms_norm` | 4096 × 512 | 0.95 | 17.6 |
| `rms_norm_backward` | 4096 × 512 | 1.9–2.6 | 13–18 |
| `silu_mul` | 2M | 1.4–1.7 | 15–18 |
| `causal_softmax` | 128 × 256 × 256 | 2.8–5.8 | 12–24 |
| `softmax_backward` | 128 × 256 × 256 | 2.3–3.3 | 31–44 |
| `cross_entropy` | 4096 × 4096 | 5.3–6.1 | 22–25 |
| `adamw` | 10M | 6.4 | 43.6 |
| `add_assign` | 10M | 3.0 | 40.2 |

Жолдық ядролардағы жұмыс тобы 256 болғанда RMSNorm пен softmax 2–3 есе баяу болды (барьерлер), сондықтан RMSNorm 32, оның backward-ы мен softmax 64, cross-entropy 256 ағын қолданады.
- GPU нәтижесі CPU-дың (rust-math AVX2) нәтижесімен барлық пішінде 100% бит-бітімен бірдей.

## Тесттер

```sh
RUST_VULKAN_REQUIRED=1 cargo test -p rust-vulkan                                 # бар GPU-да (ops, model)
VK_LOADER_DRIVERS_SELECT='*lvp*' RUST_VULKAN_REQUIRED=1 cargo test -p rust-vulkan  # Mesa CPU-да
```
