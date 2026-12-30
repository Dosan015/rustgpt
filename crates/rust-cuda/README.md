# rust-cuda

RustGPT модельдерін NVIDIA GPU-да оқыту, **тек std-мен** (SPEC §5d). Crate-тер де, `build.rs` да жоқ. CUDA driver (`libcuda.so.1`) пен NVRTC (`libnvrtc.so`) іске қосу кезінде `dlopen` арқылы жүктеледі. Сондықтан crate кез келген машинада жиналады, ал CUDA жоқ жерде `Error::Unavailable` қайтарады. Ядролар CUDA C тілінде жазылады, NVRTC оларды қолдағы GPU-ға компиляциялайды. cuBLAS пен cuDNN қолданылмайды.

## v0.29.0 — Эксперттер қоспасы графта (SPEC §5i E4.4)

- `Op::Moe` GPU-да: router көбейтіндісі құрылғыда, оның логиттері хостқа оқылып, CPU-дағыдай маршрутталады (`rust_llm::graph::route`; бір MoE қабатына бір синхрондау). Содан кейін әр таңдалған эксперт өсу ретімен өз жолдарын жинайды (`llm_gather_rows`), gate/up/down көбейтінділерін бар Q8/Q4/float ядроларымен жүргізеді, салмағына көбейтіп шығысқа қосады (`llm_scatter_add_rows`).
- T4: шағын Qwen3-MoE мен Mixtral GPU графы CPU графымен ≤ 3e-7 (Q8-де бір қадамда 8e-3: кванттау шекарасы), prompt бірден = токендеп бит-бітімен (`graph_test` 8/8).

## v0.28.0 — Prompt бірден (SPEC §5i E5)

- `GpuGraphEngine` бір шақырудағы токендерді 128 жолдық өтулермен өңдейді (`forward_all`, `chunk()`, `PREFILL_CHUNK`). Әр токеннің арифметикасы бір токендік қадамдікі, сондықтан нәтиже токендеп бергенмен бит-бітімен бірдей.
- Ядролар: `llm_q8_matmul`/`llm_q4_matmul` (dp4a, салмақ жолы 16 токенге бір рет оқылады), `llm_rope_rows`, `llm_attn_{scores,softmax,values}_rows`; DeltaNet пен конволюция токендеп.
- T4, Qwen3-1.7B Q8, prompt: 128 токен секундына 106 → 1243, 512 токен 99 → 1148, 2048 токен 78 → 603 токен. 141 сұрақ: шығысы бірдей, 112 → 86 с.

## v0.27.0 — Gemma 3 GPU-да (SPEC §5i E4.2)

- `llm_scale` және `llm_gelu_mul` ядролары; RoPE кестелері бір буферде қатар тұрады (кесте `t`-ның `p` позициясы `t · context + p` жолында), сондықтан `llm_rope` өзгерген жоқ.
- `rustllm-gpu` Gemma 3-ті `--engine graph`-сыз да графқа жібереді.
- T4: шағын Gemma 3 GPU vs CPU графы ≤ 3.4e-7; gemma-3-1b-it Q8 декод ≈ 120, gemma-3-4b-it Q4 ≈ 59 токен/с; 141 сұрақ: 1B 25, 4B Q4 87, 4B Q8 79.

## v0.26.0 — Mistral GPU-да (SPEC §5i E4.1)

- `llm_attn_scores`/`llm_attn_values` бірінші позицияны (`first`) алады: графтағы `Op::Attention` терезесі мен `scale`-і GPU-да орындалады (декодер 0 береді, биттері бұрынғыдай).
- `rustllm-gpu` Mistral-ды `--engine graph`-сыз да графқа жібереді (`GpuDecoder` бас тартады).
- T4: шағын Mistral GPU vs CPU графы ≤ 5.2e-7; Mistral-7B-Instruct-v0.3 Q4 ≈ 44, Q8 ≈ 28.5 токен/с.

## v0.25.0 — Qwen3.5 GPU-да граф арқылы (SPEC §5i E3)

- Qwen3.5 операцияларының ядролары: DeltaNet конволюциясы мен delta rule (бас = блок, күй матрицасының бағаны = ағын, қосу реті CPU-дағыдай), gated RMSNorm, query/gate бөлу, sigmoid қақпа; f32/bf16 матрицалар үшін `dot`-тың 8 жолақты ретімен matvec.
- Шағын Qwen3.5-те GPU графы CPU-дан ≤ 6.5e-6. Qwen3.5-4B-Kazakh Q4, T4: 141 сұрақ 127/141 (CPU-мен бірдей), декод ≈ 57 токен/с, prompt ≈ 64 токен/с.

## v0.24.0 — граф қозғалтқышының CUDA орындаушысы (SPEC §5i E2)

- `graph`: rust-llm-нің графы (`rust_llm::graph::Graph`) GPU-да, `llm.cu` ядроларымен жүреді. Жаңа архитектура енді тек rust-llm-де граф құрушы болып қосылады; жаңа операцияға бір ядро керек.
- `rustllm-gpu --engine graph`. Граф логиттері бүгінгі `GpuDecoder`-мен бит-бітімен бірдей (әр операция — декодердің дәл сол ядросы, сол ретпен).
- T4, Qwen3-1.7B Q8: 41 сұрақтың жауабы таңбасына дейін бірдей, жылдамдық бірдей (декод ≈ 92 токен/с).

## v0.23.0 — `rustllm-gpu`: rust-llm модельдері GPU-да

- `llm` модулі: `GpuQwen3` (`.rglm` файлынан тензорлап жүктеледі; қабат матрицалары мен шығыс кестесі Q8 не Q4, аралас файлдар да), `GpuDecoder` (бір қадамда бір токен, KV кэш GPU-да, `kernels/llm.cu`), `Gpu` — `rust_llm::session::Backend`. Токенизатор, сэмплер, чат, `eval`, `--docs`, `--tools` — rust-llm-нің өзі.
- `rustllm-gpu generate | chat | eval | bench | devices [--device N]`: опциялар `rustllm`-дікі.
- Q8/Q4 көбейтінділері CPU-дың бір токендік жолымен бит-бітімен бірдей (бүтін блок қосындылары `__dp4a`, CPU-дың 4 жолақты тізбегі); RMSNorm (double, ағаш) мен `expf` дөңгелектеумен ерекшеленеді. T4 (sm_75): кішкентай Q8/Q4 модельдерде логиттер CPU-дан ≤ 3e-7.
- T4, Qwen3-1.7B Q8: декод ≈ 92 токен/с (контекст 0), ≈ 68 (1024); prompt ≈ 100 токен/с (токендеп). Хост жады 624 МБ. `eval` 41 сұрақ `--docs`-пен ≈ 6.8 мин (телефонда ≈ 100 мин).

## Не керек (серверге көшіргенде де)

`rustgpt-gpu` бинарын (≈ 1 МБ) басқа серверге көшіре салуға болады, CUDA оған жинау кезінде қосылмайды. Серверде мыналар болуы керек:

| Не | Қайдан | Тексеру |
|---|---|---|
| NVIDIA драйвері, `libcuda.so.1` | драйвермен бірге келеді | `nvidia-smi` |
| NVRTC, `libnvrtc.so` | **бөлек орнату керек**: `sudo apt install cuda-nvrtc-13-2` (NVIDIA apt репозиторийі) | `cargo run -p rust-cuda --release --example gpu_info` |
| Linux x86_64, glibc ≥ 2.34 | Ubuntu 22.04+, Debian 12+, RHEL 9+ | `ldd --version` |
| Compute capability 8.0+ (bf16, fused attention) | A10G, A100, L40S, H100, RTX 30xx/40xx | `gpu_info` |
| Compute capability 7.5 (тек f32) | Tesla T4 (Colab), RTX 20xx | `bash scripts/colab_t4.sh` |

- Драйвер NVRTC-тен ескі болмауы керек: CUDA 13 үшін драйвер 580+ қажет. Драйвер ескі болса, NVRTC 12.x орнатыңыз (`cuda-nvrtc-12-8`).
- NVRTC-ті іздеу реті: `RUST_CUDA_NVRTC` (толық жол), `$CUDA_HOME/lib64`, `$CUDA_PATH/lib64`, `/usr/local/cuda/lib64`, содан кейін жүйедегі `libnvrtc.so`, `.so.13`, `.so.12`.
- Жаңа машинада бәрін бір командамен тексеруге болады: `RUST_CUDA_REQUIRED=1 cargo test -p rust-cuda --release`.
- Генерация үшін керек `rustgpt` бинарына CUDA мүлдем қажет емес.

## v0.30.0 — `rustgpt-gpu eval`

`rustgpt eval` енді GPU-да да жүреді: `rustgpt-gpu eval --model DIR [--text FILE] [--belebele FILE] [--sib200 FILE] [--limit N] [--device N] [--precision bf16|f32]`. Есеп `rustgpt eval`-дікімен бірдей (`rust_gpt::cli::run_eval`).

- `eval::GpuScorer`: `rust_gpt::eval::Scorer` `GpuModel::logits` арқылы. Бір шақырудың сұраулары бір толтырылған (padded) батч болып жүреді, ұзындық 64-ке еселі етіп дөңгелектенеді (ең көбі блок өлшемі), log-softmax хостта f64-те.
- Тек Llama моделі, бір GPU. `--weights bf16`, `--kv-cache`, `--precision fp8`, `--grad-exchange` бас тартылады (`rustgpt eval` қолдан).
- Тесттер: `tests/eval_test.rs` (GPU log-ықтималдықтары CPU `GptScorer`-мен: f32 1e-4, bf16 5e-2; CLI нәтижесі CPU nats/char-мен). Colab T4-те 2/2 өтті (2026-12-28, тек f32: bf16 жағдайы sm_80-нен төмен өткізіледі, әлі тексерілмеген).

## v0.21.0 — Colab T4 (sm_75)

T4-те (compute capability 7.5) `rustgpt-gpu train` f32 режимінде жұмыс істеуі керек. Ядроларға тиіспедік, тек хост жағы өзгерді.

- NVRTC архитектураны құрылғының cc-сінен алады (`DeviceInfo::arch_option`, T4-те `sm_75`), қатаң жазылған sm_86/89 жоқ. `Ops::new` cc < 8-де тек `gemm.cu` мен `ops.cu`+`moe.cu`-ды компиляциялайды. `gemm_pipe.cu`, `gemm_bf16*.cu`, `attention.cu` cc ≥ 8-де ғана компиляцияланады, FP8 бірінші шақырғанда және cc ≥ 8.9-да ғана. NVRTC 13.0-мен sm_75-ке тексерілді (телефонда, 2026-12-23): алғашқы екеуі компиляцияланады, қалғандары `cp.async`/`cvt.bf16x2` қатесімен құлайды, сондықтан шектеу міндетті.
- Ескі GPU-да sm80+ мүмкіндігі сұралса, түсінікті қате шығады: `the bf16 path requires sm_80+ (this GPU: sm_75)` (`DeviceInfo::require`, `DeviceInfo::sm`). `--precision` берілмесе, T4-те f32 таңдалады (бұрынғыдай).
- Іске қосқанда бір жол лог: `device: Tesla T4 (sm_75), precision: f32, GEMM: gemm.cu, attention: unfused (gemm + causal_softmax)` (`GpuModel::gemm_kernel`, `attention_kernel`, `Ops::has_f32_pipeline`).
- Тесттер: sm80+ тесттері cc < 8-де себебін жазып skip болады. `vectorised_split_reduction…` тестінің bf16 жағдайы T4-те құлайтын еді, енді ол тек sm_80+-те іске қосылады.
- `scripts/colab_t4.sh`: орта, `cargo build --release`, GPU тесттері, 200 қадамдық f32 оқыту (корпус — репоның өз мәтіні), bf16-дан бас тартуды тексеру. Әр қадам алдыңғысы құласа да орындалады. Colab-та әлі іске қосылған жоқ.

## v0.20.0 — `train --special on`, `--phrases N`

Корпус пен токенизаторды `rust_gpt::cli::training_corpus` дайындайды (rust-gpt v0.19.0). GPU коды өзгерген жоқ; CUDA бар машинада әлі іске қосылмады.

## v0.19.0 — ортақ эксперт (SPEC §5e, A3.5)

- `rustgpt-gpu train --shared-expert N`: `GpuModel` ортақ эксперттің көбейтінділерін бар `gemm`/`gemm_bf16` және SwiGLU epilogue-ларымен жасайды (жаңа ядро жоқ). bf16 жолы үшін N 8-ге еселі болуы керек. f32 және bf16 жолдары CPU моделімен, тренер CPU тренерімен (AdamW, Muon) салыстырылды.

## v0.18.0 — cp.async f32 GEMM

- f32 көбейтінділері енді `kernels/gemm_pipe.cu`-да орындалады. Ол cp.async конвейерін қолданады, нәтижені float4 етіп жазады, ал NT/TT B-ні NN бағаналық ретімен сақтайды.
- Тайл өлшемі `Ops::f32_plan`-да таңдалады:
  - 64×64, егер 128×128 тайлдары SM-дердің ¼-інен аз блок берсе;
  - 256×128, егер көбейтінді SM-дердің ¾-інен барлығына дейінгі бір толқын жасаса;
  - қалған жағдайда 128×128.
- Ескі `gemm.cu` ядросы fallback ретінде қалды. Оны `Ops::set_f32_pipeline(false)` арқылы қосуға болады. K бөлінулері бірдей болса, екі ядро бірдей бит береді.
- L40S, L8, толық f32 қадамы: 121.0 → 105.4 мс (+15%). bf16 жолы өзгерген жоқ.
- Мысалдар: `gemm_ab` (staged және pipe ядроларын кезектестіріп салыстырады), `gemm_one` (профайлерге арналған бір көбейтінді). Өлшеулер `exp/cuda-oxide` тармағының `BENCH.md` файлында.

## v0.17.0 — STOP файлымен тоқтату

```sh
touch models/run/STOP          # оқытып жатқан rustgpt-gpu: ағымдағы қадамнан кейін сақтап, шығады
rustgpt-gpu train --resume models/run --data data/kk/kazakh_full.txt   # жалғастыру
```

- Әр қадамнан кейін (соңғысынан басқа) `--out` каталогындағы `STOP` файлы тексеріледі (бір `stat`). Бар болса, `train_state.bin` атомды сақталады, `STOP` өшіріледі, бағдарлама шығады. Жалғастыру бит-бітімен бірдей.
- `train::train_resumable_until` / `train_data_parallel_until`: тоқтату шарты `stop: impl FnMut() -> bool`.

## v0.16.0 — маршрут ығысулары (SPEC §5e, A3.5)

- `Ops::moe_route_biased`, `Ops::moe_add_load`, `GpuModel::{expert_biases, set_expert_biases, take_expert_loads}`. `rustgpt-gpu train --expert-bias-rate γ` CPU тренерімен бірдей ығысуға келеді. Журналда `experts max/mean` шығады.

## v0.15.0 — топтық эксперт GEMM-і (SPEC §5e, A3.4)

- `Ops::gemm_bf16_experts` (бір көбейтіндінің барлық эксперттері бір іске қосылымда, SwiGLU epilogue-ларымен) және `Ops::gemm_bf16_expert_grads` (барлық эксперттің dW-сы бір іске қосылымда, әр эксперттің өз градиентіне тікелей). Нәтиже бөлінбеген жеке эксперт көбейтінділерімен бит-бітімен бірдей.
- Роутердің өз ядролары: `moe_router_logits`, `moe_router_weight_grad`, `moe_scatter_router`. `moe_route` кестелерді GPU-да жасайды да, хостты күттірмейді; жаңа `Ops::moe_aux`. `MoeRouting::counts()`/`blocks()` енді `Result` береді.
- L8, 8 эксперт, top-2: 42.2 → 31.7 мс (1.33×).

## v0.14.0 — MoE bf16 жолында (SPEC §5e, A3.3)

- MoE модельдері енді bf16-активация жолымен жүреді. Эксперттер bf16 cp.async GEMM-де, роутер f32-де. SwiGLU epilogue-лары `offset_c`-ты қабылдайды, ал `moe_gather` пен `moe_combine_backward` bf16-ны қолдайды. Жаңа `Ops::rms_backward`.
- L8, 8 эксперт, top-2: 58.9 → 42.2 мс (1.39×), жады 6.6 → 5.2 ГБ. Келесі қадам — топтық эксперт GEMM-і (кішкентай эксперт GEMM-дері GPU-ны толтырмайды).
- `model_bench … bf16 moe|moe-f32`.

## v0.13.0 — FP8 моделде (SPEC §5e, A2.2)

- `GpuModel::set_fp8`, `rustgpt-gpu train --precision fp8` (compute capability 8.9+): блоктардың forward және dx көбейтінділері FP8 e4m3-те. Активациялар мен градиенттер 1×64 топтық масштабпен (`Ops::fp8_quantize_groups`, `Fp8Scale::Groups`, `GroupScales`), салмақтар тензорлық масштабпен. dW, attention, lm_head bf16 күйінде қалады.
- `gemm_fp8` барлық epilogue-лармен, `gemm_fp8_rms_backward`; FP8 ядролары бірінші қолданғанда ғана компиляцияланады.
- Дәлдік: CPU f64 моделінен ауытқу bf16-дан ≈ 12× үлкен (логиттер 4.5e-2, градиенттер ≤ 1.4e-1). Жылдамдық: L8-де +1.5%, D 576-да +0.5%. Бұл пішіндерде SwiGLU epilogue-лары жадқа тіреледі, бөлек квантизация 1.4 мс алады. Квантизацияны біріктіру — келесі қадам.

## v0.12.0 — FP8 promotion, GPU-дағы MoE (SPEC §5e, A2.1, A3.2)

- **FP8 дәлдігі (L40S-те өлшенді):** бір FP8 `mma` барлық қосылғышын (кіріс жинағыш C-ны да) ең үлкенінің экспонентасына теңестіріп, 13 бөлшек битін ғана қалдырады (кеседі). Сондықтан `gemm_fp8` әр 64 элементтік K тайлын нөлден басталатын екі `mma`-мен есептеп, нәтижесін f32 жинағышқа кәдімгі қосумен қосады (promotion). Оң көбейтінділерде K = 8192: салыстырмалы қате 2.2e-3 → 2.1e-4. Жылдамдыққа әсері ≈ 3% (әр `mma` сайын қосқанда 30%).
- `Ops::{moe_routing, moe_route, moe_gather, moe_combine, moe_combine_backward, moe_router_backward, moe_scatter}`, `MoeRouting` (`kernels/moe.cu`, `atomicAdd` жоқ). `GpuModel` пен `rustgpt-gpu train --experts N` MoE-ні оқытады (тек f32-активация жолы; bf16 өнімдері staged GEMM арқылы). CPU f64 моделімен (логиттер, loss, aux loss-пен бірге әр градиент), ақырлы айырмамен және CPU тренерімен (AdamW, Muon) салыстырылып тексерілді; resume бит-бітімен.

## v0.11.0 — FP8 GEMM ядролары (SPEC §5e, A2.1)

- `Ops::gemm_fp8(&g, a, b, c)`: `C = alpha·sa·sb·A·Bᵀ + beta·C` FP8 тензорлық ядроларда (compute capability 8.9+: L40S, RTX 40xx, H100). Операндтар K-major (`Fp8Operand`: кодтар, `Fp8Format::{E4M3, E5M2}`, масштаб буфері). Жинақ f32-де, ретті бекітілген. C f32 немесе bf16 болады, split-K мен batch қолдау бар.
- `Ops::fp8_scale` (тензордың `amax`-ы → 2-нің дәрежесі `q`, бәрі құрылғыда), `Ops::fp8_cast` (f32/bf16 → FP8, қаласа транспонирлеп). `fp8::Fp8Format` — хосттағы эталон (`cvt.rn.satfinite`).
- `examples/fp8_bench.rs`: sozkz50 мен 8B қабатының пішіндерінде bf16 мен FP8-ті салыстырады, түрлендіру құнын да өлшейді.
- Телефонда тек компиляция (`scripts/nvrtc_check.py`, NVRTC GPU-сыз жұмыс істейді) мен хосттағы форматтар тексерілді. GPU тесттері серверде **әлі іске қосылмаған**. Модельге қосу (A2.2) бенчмарктың нәтижесіне байланысты.



- `rustgpt-gpu train ... --optimizer muon [--muon-momentum 0.95]` (`train::GpuMuon`): `rust_grad::optim::Muon` GPU-да. Newton–Schulz f32 GEMM-дермен (`Ops::gemm`, alpha/beta), momentum мен жаңарту бар ядролармен (`scale`, `add_assign`, `axpy`) есептеледі, жаңа CUDA ядросы жоқ. Әр матрицаның Frobenius нормасы үшін бір синхрондау бар. Жұмыс буферлері әр матрица пішініне біреуден, бәрі оқыту басталмай тұрып бөлінеді.
- Нәтиже CPU-мен тек дөңгелектеу дәлдігімен сәйкес келеді, бір құрылғыда бит-бітімен қайталанады. GPU-лар Newton–Schulz-ды әрқайсысы өзі қайталап есептейді.
- **Серверде әлі тексерілмеген** (бұл жерде CUDA жоқ): `RUST_CUDA_REQUIRED=1 cargo test -p rust-cuda --release`. Тәжірибе жоспары: SPEC §5e.

## v0.9.0 — бір qkv GEMM, bf16 g/u, bf16 градиент алмасу

- q, k, v бір көбейтіндімен есептеледі: салмақтардың bf16 көшірмесінде `wq|wk|wv` бір `[d, 3d]` матрица (`Ops::to_bf16_block`), RoPE тек алғашқы 2d бағанға (`Epilogue::Rope { columns }`). Біріктірілген attention оларды сол буферден оқиды: `Ops::flash_attention_packed`, `flash_attention_backward_packed`. `Gemm::offsets` буфер ішіндегі операндтарды береді.
- SwiGLU-дің g мен u кірістері bf16-да сақталады (`Input`): bf16 кіріс сол мәндердегі f32 кірістің биттерін береді.
- `--grad-exchange bf16` (`DataParallel::set_bf16_gradients`): GPU-лар арасында градиенттер bf16-да жіберіледі, әр GPU өзінікін де дөңгелектейді, сондықтан көшірмелер бірдей қалады. Пайдасы 1–3% қана, әдепкісі f32.
- L40S, `rustgpt-gpu train`, L8: 1 GPU B=16 **267K**, B=32 **294K**; 2 GPU B=16×2 **472K** (bf16 градиентпен 488K), B=32×2 **553K** токен/с. sozkz50: 1 GPU 297K (4.9 ГБ), 2 GPU 538K. PyTorch `torch.compile` (327K / 556K) бізден 1 GPU-да 9%, 2 GPU-да 3% жылдам.
- sozkz50 толық оқытуы (10 000 қадам, 2 GPU): 12.0 → 11.2 мин, толық val 3.482 (v0.8.0 3.474): сапа өзгерген жоқ.
- Корпус кэші (rust-gpt v0.8.0, `--cache ҚАЛТА|off`): токенизатор мен токендер `<корпус>.cache`-ке сақталады, кодтау барлық ядрода жүреді. Оқытудың басы 41 с → 27 с (бірінші рет), кэштен 4.5 с.

## v0.8.0 — bf16 активациялар (G7)

- `Ops::gemm_bf16`: операндтары жадта bf16 (`Bf16`) болатын GEMM. Тайлдар shared memory-ге `cp.async`-пен 3 сатылы конвейерде көшіріледі, padding орнына XOR-swizzle қолданылады. C f32 немесе bf16, epilogue-лар бұрынғыдай. A мен B-ның жол ұзындығы, leading dimension және stride 8-ге еселі болуы керек. Бірдей мәндерде f32 C бұрынғы ядроның биттерін береді. L40S-те GEMM 80–110-нан 120–170 TFLOP/с-ке өсті.
- `rms_norm`, `dropout`, `cross_entropy`, `flash_attention[_backward]` енді bf16 тензорларды да қабылдайды (`Activation`). bf16 нұсқасы f32 нәтижесін дөңгелектеп береді (тест бит-бітімен тексереді).
- `GpuModel` (`--precision bf16`, head 64, V мен FFN 8-ге еселі): әр көбейтіндінің операнды bf16-да сақталады, салмақтардың bf16 көшірмесі параметрлер өзгергенде жаңарады. Residual ағыны, салмақтар, градиенттер және AdamW f32-де қалады.
- L40S, `rustgpt-gpu train`, L8: 1 GPU B=16 **245K**, B=32 **271K**; 2 GPU B=16×2 **445K**, B=32×2 **505K** токен/с (v0.7.0: 172K, 191K, 322K, 368K). sozkz50 пішіні: 1 GPU 190K → 281K (жад 7.6 → 5.6 ГБ), 2 GPU 358K → 505K. Толық оқыту 16.5 → 12 мин, val өзгерген жоқ (3.489 → 3.485). PyTorch `torch.compile` (327K / 556K) бізден 1 GPU-да 14%, 2 GPU-да 9% ғана жылдам.

## v0.7.0 — бірнеше GPU (G6)

```sh
target/release/rustgpt-gpu train --data data/kazakh_full.txt --out models/l8 --arch llama \
    --tokenizer bpe --vocab-size 8192 --layers 12 --embd 512 --heads 8 --block 512 \
    --batch 16 --grad-accum 2 --device 0,1
```

- `DataParallel`: әр GPU-да модельдің толық көшірмесі бар. Қадамның `--grad-accum` micro-batch-тары GPU-ларға кезекпен бөлінеді (`j % n`), сондықтан `--grad-accum` GPU санына еселі болуы керек. Батчтар мен dropout seed-тері бір GPU-дағыдай алынады.
- Градиенттерді қосу backward-пен қатар жүреді. Бір топтың (шығыс қабаты, бір блок, embedding) градиенттері дайын болғанда, бөлек stream оларды pinned хост жадына көшіреді. Әр басқа GPU-дағы екінші stream оларды өз буферіне алып, қосады. P2P қажет емес (бұл машинада жоқ: PCIe host bridge).
- Қосу реті бекітілген: әр GPU-да `((g₀ + g₁) + g₂) + …`. Сондықтан көшірмелердің градиенттері де, AdamW-дан кейінгі салмақтары да бит-бітімен бірдей. Сол құрылғыларда resume бит-бітімен бірдей. Бір GPU-мен тек дөңгелектеу дәлдігінде сәйкес келеді (f32, dropout-сыз L8: 30 қадамда loss 4 таңбаға дейін бірдей).
- `train_state.bin` өзгерген жоқ: 2 GPU-да басталған оқытуды бір GPU немесе CPU жалғастыра алады.
- `Tokens` буферлері қайта қолданылады: `cuMemFree` бүкіл құрылғыны күтеді, сондықтан ол хостты тоқтатып, екінші GPU-ның жұмысын 17 мс кешіктірді (2 GPU 255K → 325K).
- 2 × L40S (48 ГБ, PCIe, P2P жоқ, pinned арқылы ≈ 26 ГБ/с), L8, `rustgpt-gpu train`:

| GPU | Қадам | Токен/с |
|---|---|---|
| 1 | B=16 | 172 000 |
| 1 | B=32 | 191 000 |
| 2 | B=8 × 2 (қадамда 16) | 275 000 |
| 2 | B=16 × 2 | 322 000 (1.87×) |
| 2 | B=32 × 2 | 368 000 (1.93×) |

- `cargo run -p rust-cuda --release --example parallel_bench -- GPUS BATCH MICRO_PER_GPU`.

## v0.6.0 — GEMM epilogue-ларына біріктіру (G5 жалғасы)

- `Ops::gemm_with(g, a, b, c, Epilogue::…)`: көбейтінді жазылмай тұрып өңделеді.
  - `Residual { x, p, seed }`: `x + dropout(v)`.
  - `SwiGlu { gate, h }`.
  - `SwiGluBackward { gate, up, d_up }`.
  - `Rope { tables, t }`.
  - Бөлек ядролардың биттерін береді. Формулалар бір файлда: `kernels/common.cu`.
- bf16 GEMM нәтижесін shared memory арқылы float4-пен жазады: 4096³ 37 → 47, logits 25 → 36 TFLOP/с.
- `flash_attention_backward(…, Some(&rope))`: dq/dk кері RoPE-мен жазылады. `rms_norm_backward_add`: `dx +=`.
- L8, B=16: `model_bench` 112.7 → **99.1 мс (82 700 токен/с)**. `rustgpt-gpu train`: B=16 84K, B=32 92K токен/с.

## v0.5.0 — жылдамдық (G5)

| Өзгеріс | Нәтиже |
|---|---|
| `Gemm::bf16()`: `mma.sync` bf16 тензорлық ядролары, `ldmatrix`, f32 жинақтау, жадта f32 | L8 пішіндері 25–40 TFLOP/с (f32: 13–17) |
| f32 редукциялар (cross_entropy, rms_norm, softmax; FP64 A10G-де 64× баяу) | cross_entropy 11.5 → 2.1 мс, rms_norm 5× |
| `Ops::flash_attention[_backward]` (hd 64, causal, dropout, `[b,t,h,64]`, `atomicAdd`-сыз) | [T,T] сақталмайды, 8 permute жоқ |

- `GpuModel::set_bf16(true)`: барлық көбейтулер bf16-да; hd = 64 болса attention біріктіріледі (`uses_flash`). Салмақтар, градиенттер және AdamW f32.
- `rustgpt-gpu --precision bf16|f32` (әдепкісі bf16, compute capability 8.0+).
- L8 (46.3M, B=16, T=512), `model_bench -- 16 bf16`: 293 → **112.7 мс, 72 700 токен/с**, 8.0 → 4.6 ГБ. B=32: 75 500. `rustgpt-gpu train`: B=16 74K, B=32 81K токен/с.
- Сапа: 1500 қадам (20M байт), bf16 val 4.83, f32 4.95; уақыт 187 с және 391 с.

## v0.4.0 — `rustgpt-gpu train` (G4)

```sh
cargo build --release -p rust-cuda
target/release/rustgpt-gpu train --data data/kazakh_full.txt --out models/l8 --arch llama \
    --tokenizer bpe --vocab-size 8192 --layers 12 --embd 512 --heads 8 --block 512 --batch 16
target/release/rustgpt-gpu train --resume models/l8 --data data/kazakh_full.txt
target/release/rustgpt generate --model models/l8 --prompt "Қазақстан"
```

- Флагтар мен файлдар `rustgpt train`-дікі (`config.json`, `vocab.json`, `weights.bin`, `train_state.bin`). Қосымша тек `--device N` бар (v0.7.0-ден `--device 0,1`). Тек `--arch llama` (pre-norm) оқытылады.
- `train::train_resumable` CPU тренерін қайталайды: батчтар сол `Rng`-нен алынады, LR кестесі, accumulation, clipping және валидация да сол. `GpuAdamW` моменттерін GPU-да ұстайды.
- GPU-дағы resume бит-бітімен бірдей. `rustgpt train --resume` GPU-да басталған оқытуды жалғастыра алады, кері бағытта да солай (бірақ бит-бітімен емес).
- A10G, L8 өлшемі (46.3M параметр, B=16, T=512): ≈ 29 000 токен/с. 400 қадам (3.3M токен) 2 минут алды, `small.txt`-те val 8.32 → 6.69.

## v0.3.0 — GPU-дағы Llama (G3)

`GpuModel::new(&device, &gpt)` `rust_gpt::Gpt<f32>` моделін (Llama, pre-norm) GPU-ға көшіреді. Параметрлер `Gpt::parameters()` ретімен сақталады. Forward, loss және backward `Ops` арқылы қолмен жазылған, `Gpt` autograd-пен есептейтін математиканың дәл өзі.

- `forward_backward(ids, targets, batch, grad_scale, seed)` орташа loss-ты қайтарады және градиенттерді `+=` арқылы қосады. Сондықтан градиент жинау өзінен-өзі жұмыс істейді (`grad_scale = 1/N`). `zero_grad`, `loss` (градиентсіз), `logits`, `copy_to(&gpt)` (checkpoint үшін), `set_parameter`, `set_training` бар.
- Dropout GPU-дың counter-based маскасын қолданады (бөлек `seed`), сондықтан dropout-пен CPU мен GPU нәтижелері әртүрлі болады. Dropout-сыз немесе eval режимінде олар дөңгелектеу дәлдігімен сәйкес келеді.
- Тесттер (`tests/model_test.rs`):
  - logits, loss және **әр параметрдің градиенті** CPU f64 моделімен салыстырылады (2 және 3 қабат, 2 және 4 head, T < block және T = block; қате < 2·10⁻⁴);
  - екі жарты градиенттің қосындысы бүтін градиентке бит-бітімен тең;
  - dropout-пен нәтиже бит-бітімен қайталанады;
  - dropout-пен градиент ақырлы айырымдармен сәйкес келеді (1%).
- `cargo run -p rust-cuda --release --example model_bench -- 16` (A10G, L8: 12 қабат, D 512, T 512, V 8192, 46.3M параметр, dropout 0.1): 8192 токендік қадам **293 мс → 28 000 токен/с**, 8.0 ГБ (B=8: 25 000 токен/с, 4.4 ГБ). Fedora CPU-да ≈ 215 токен/с еді, яғни ≈ 130 есе жылдам.

## v0.2.0 — оқыту ядролары (G2)

`Ops::new(&device)` барлық ядроны бір рет компиляциялайды (A10G-де ≈ 0.5 с). Әр шақыру буфер ұзындығын өлшемдермен, құрылғыны және токен id-лерін сөздікпен салыстырып тексереді, сондықтан ядро ешқашан өз буферінен тыс оқымайды да, жазбайды да.

| Операция | Forward | Backward | CPU-мен салыстыру |
|---|---|---|---|
| `gemm` (`Gemm`: NN/NT/TN/TT, batched, `ld`, stride, α/β, split-K) | ✅ | (сол GEMM-дер) | f64, қате ≤ 2·10⁻⁶·Σ\|a·b\| |
| `embedding` (`Tokens`: id + CSR индекс) | ✅ | ✅ `+=` | f32 бит-бітімен |
| `rms_norm` (жолдардың сомасы f64-те) | ✅ | ✅ dx, dw `+=` | 1e-6 / 1e-5 |
| `rope` (`RopeTables`, `[b,t,h,hd]`, offset), `permute_heads` | ✅ | ✅ (кері бұру) | 1e-6 |
| `silu_mul` (SwiGLU) | ✅ | ✅ | 1e-6 |
| `causal_softmax`, `softmax_backward` | ✅ | ✅ | 1e-6 / 1e-5 |
| `cross_entropy` (жол loss-тары + градиент орнында) | ✅ | ✅ | 1e-6 |
| `dropout` (counter-based маска, seed бойынша қайталанады) | ✅ | ✅ | статистика |
| `adamw` | ✅ | — | f32 **бит-бітімен** (`__fmul_rn` …) |
| `sum_squares` (градиент нормасы), `add`, `add_assign`, `axpy`, `scale` | ✅ | — | f64 / дәл |

Детерминизм: `atomicAdd` жоқ. Әр шығыс K бойынша өсу ретімен қосылады, ал split-K бөліктері және RMSNorm салмағының жол бөліктері бекітілген ретпен қосылады. Бір GPU-да нәтиже бит-бітімен бірдей. Split саны SM санына тәуелді, сондықтан басқа GPU моделі басқаша дөңгелектеуі мүмкін.

GEMM: 128×128 тайл, 256 ағын, әр ағын 8×8 нәтиже есептейді (екі float4 топ, shared memory-де bank қақтығысы жоқ), K-тайлдары қос буферленген. Тайлдар `2 × SM` санынан аз болса, K бөлінеді. `cargo run -p rust-cuda --release --example gemm_bench` (A10G, 2026-12-09):

| Пішін (L8: 8192 токен, D 512, FFN 1376, V 8192) | TFLOP/с |
|---|---|
| шаршы 4096³ | 17.4 |
| `x·W` NN 8192×512×512 / ×1376×512 / ×512×1376 | 13.1 / 15.9 / 13.7 |
| lm_head NN 8192×8192×512 | 16.7 |
| `dy·Wᵀ` NT, `xᵀ·dy` TN (split-K 4) | 14.9–15.2, 14.5–17.3 |
| attention batched 128 × (512×512×64, 512×64×512) | 6.5–9.9 |

## v0.1.0 — негіз (G1)

```rust
use rust_cuda::{Device, LaunchConfig};
let dev = Device::new(0)?;
let module = dev.compile(r#"
    extern "C" __global__ void add(const float* a, const float* b, float* c, unsigned n) {
        unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) c[i] = a[i] + b[i];
    }"#, "add.cu", &[])?;
let (a, b) = (dev.upload(&[1.0f32, 2.0])?, dev.upload(&[3.0f32, 4.0])?);
let c = dev.alloc::<f32>(2)?;
module.kernel("add")?.launch(LaunchConfig::linear(2, 256), &[a.arg(), b.arg(), c.arg(), 2u32.into()])?;
assert_eq!(c.download()?, [4.0, 6.0]);
```

- **`Device`**: GPU-дың primary context-і және `DeviceInfo` (атауы, compute capability, жад, SM саны, shared memory шегі). Бір ағынға бір `Device` (`Send` емес).
- **`DeviceBuffer<T>`**: типтелген GPU жады (`f32`, `f64`, `i32`, `u8` …, sealed `DeviceCopy`). Көшірулер ұзындықты тексереді. Бос буфер болмайды.
- **`Device::compile` → `Module` → `Kernel`**: NVRTC тікелей cubin жасайды (`sm_XY`, PTX JIT жоқ). `Kernel::launch` аргументтердің санын және әрқайсысының өлшемін `cuFuncGetParamInfo` бойынша тексереді.
- **`Event`**: GPU-дағы уақытты өлшейді.
- Буферлер, ядролар және оқиғалар контекстті `Rc` арқылы ұстайды, сондықтан олар `Device`-тан ұзағырақ өмір сүре алады.

### `unsafe` саясаты

`unsafe` тек екі жеке модульде бар: `sys.rs` (`dlopen`/`dlsym`, C функцияларының сигнатуралары) және `driver.rs` (олардың қауіпсіз қаптамалары). Crate-тің қалған бөлігі `#![deny(unsafe_code)]` астында. Хост жады CUDA-ға тек дәл өлшемі бар Rust slice ретінде беріледі. Handle-дар өз иесінен шықпайды. Ядро аргументтерінің массиві ядро параметрлерінен ешқашан қысқа болмайды. Қате ядро GPU жадын бүлдіруі мүмкін, бірақ хост жадының қауіпсіздігін бұза алмайды.

### Тесттер

```sh
cargo test -p rust-cuda                     # CUDA жоқ болса, тесттер "skipped" деп өтеді
RUST_CUDA_REQUIRED=1 cargo test -p rust-cuda  # GPU машинасында: CUDA табылмаса, тест құлайды
cargo run -p rust-cuda --release --example gpu_info
```

NVRTC іздеу реті: `RUST_CUDA_NVRTC` (толық жол), `$CUDA_HOME/lib64`, `$CUDA_PATH/lib64`, `/usr/local/cuda/lib64`, содан кейін жүйелік `libnvrtc.so`.

### Өлшеулер (Brev, A10G, 2026-12-09)

`gpu_info`: sm_86, 80 SM, 23.7 ГБ, драйвер мен NVRTC 13.2. Хосттан GPU-ға 13.0 ГБ/с, GPU-дан хостқа 10.1 ГБ/с (pageable жад). GPU ішіндегі көшіру ядросы 475 ГБ/с (шыңы 600 ГБ/с).
