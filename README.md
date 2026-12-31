# RustGPT

GPT архитектурасын Rust тілінде **нөлден** жазу жобасы. `unsafe` код тек `rust-math`-та (`simd.rs`-тегі NEON/AVX2 matmul ядролары және `parallel.rs`-тегі ағындар пулы) және `rust-cuda` мен `rust-vulkan`-ның FFI қабаттарында бар. PyTorch, TensorFlow, Burn, Candle
сияқты дайын ML фреймворктары қолданылмайды: математика, autograd, attention,
optimizer және tokenizer — бәрі өзіміз жазған код.

Толық спецификация: [`SPEC.md`](SPEC.md). Claude Code-қа арналған нұсқаулық: [`CLAUDE.md`](CLAUDE.md).

## Құрылымы (Cargo workspace)

| Crate | Мазмұны | Күйі |
|---|---|---|
| `crates/rust-math` | Scalar/Vector/Matrix/Tensor, broadcasting, matmul, transpose, редукциялар (sum/mean/var/max/argmax), exp/ln/sqrt , Rng + Xavier/Kaiming, concat/split | ✅ v0.27.0 (+ NEON және AVX2 FMA matmul/GEMV, көп ағынды бір жолды көбейтінді, bf16 GEMV, slice BLAS, ағындар пулы, Q8/Q4 квантизация, бірнеше векторлы Q8/Q4 көбейтінді, ортақ `Store` буфері) |
| `crates/rust-grad` | autograd (`Var`, `backward`, `gradcheck`), nn (Linear, Embedding, LayerNorm, Dropout), loss (cross-entropy, MSE), optim (SGD, AdamW, Muon, `clip_grad_norm`) | ✅ v0.16.0 (2–5-этаптар, `no_grad`, `Var::custom`, fused операциялар, RMSNorm/SiLU/RoPE, Muon, `scatter_rows`, `causal_softmax`, `swiglu`, біріккен `cross_entropy`, `split_heads`/`merge_heads`, `cross_entropy_ignoring`) |
| `crates/rust-gpt`  | tokenizer, dataset, attention, transformer, GPT, trainer, sampling, inference, checkpoint, `rustgpt` CLI | ✅ v0.23.0 (6–20-этаптар, `Decoder`, byte-level BPE, `--arch llama`, параллель кодтау, корпус кэші, `rustgpt eval`, `--optimizer muon`, MoE `--experts N`, `--expert-bias-rate`, `--pretokenizer words`, `eval --text`, `--tokenizer unigram`, `--case marker`, `--shared-expert`, чат: `rustgpt sft`/`chat`, `--weights bf16`, `--special on`, `--phrases N`, жылдам сэмплинг, SFT replay `--replay`, деректер тазалығы `rustgpt clean`) |
| `crates/rust-llm`  | ашық модельдерді (Qwen3, Llama, Qwen3.5, Mistral, Gemma 3, Phi-3, Qwen3-MoE, Mixtral) таза Rust-та іске қосу: safetensors, `.rglm` форматы, `rustllm` CLI | 🚧 v0.35.0 (L1 салмақтар, L2 tokenizer, L3 Qwen3, L4 ағындар + Q8/Q4, L5 `rustllm chat`, L7 LoRA, `rustllm eval`, аралас Q4/Q8, калибрленген Q4 (Qwen3.5 да), қысқартылған шығыс сөздігі, Llama архитектурасы, L6 Qwen3.5 гибриді, GPU-ға арналған `Engine`/`Backend`, Llama 2 SentencePiece, `rustllm bench`, ағындағы attention, bf16 KV тәжірибесі, қысқа prompt Q8/Q4 салмақтарымен, speculative decoding `--draft`, бір рет кванттайтын декод, BM25 RAG `--docs`, калькулятор құралы `--tools calc`, іздеуде мақала атауына басымдық, граф қозғалтқышы `--engine graph`, Qwen3.5 графта, Mistral, Gemma 3, `--kv-cache` generate/chat/eval-да, Phi-3, MoE: Qwen3-MoE мен Mixtral, `--load mmap`, `rustllm asr`, `--docs-min`) |
| `crates/rust-cuda` | NVIDIA GPU-да оқыту және rust-llm модельдерін іске қосу (`rustllm-gpu`): CUDA driver + NVRTC (`dlopen` арқылы, тек std), өз ядроларымыз, cuBLAS-сыз | 🚧 v0.30.0 (G1: `Device`, `DeviceBuffer`, NVRTC → `Kernel`, `Event`; G2: оқыту ядролары `Ops`, GEMM 13–17 TFLOP/с; G3: `GpuModel`, L8 forward+backward 28K токен/с; G4: `rustgpt-gpu train`, бит-бітімен `--resume`; G5: bf16 тензорлық ядролар, біріктірілген attention, GEMM epilogue-ларына біріктіру, L8 84–92K токен/с; G6: бірнеше GPU, `--device 0,1`, 2 × L40S 322–368K токен/с; G7: bf16 активациялар, cp.async GEMM; v0.9.0: бір qkv GEMM, bf16 g/u, `--grad-exchange bf16`, L8 1 GPU 267–294K, 2 GPU 472–553K токен/с; v0.10.0: `GpuMuon`, `--optimizer muon`; v0.11.0: FP8 GEMM ядролары; v0.12.0: FP8 f32 promotion, MoE GPU-да; v0.13.0: `--precision fp8`, 1×64 топтық масштаб; v0.14.0: MoE bf16 жолында; v0.15.0: топтық эксперт GEMM-і; v0.16.0: маршрут ығысулары; v0.17.0: `STOP` файлымен тоқтату; v0.18.0: cp.async f32 GEMM, L8 f32 қадамы 121 → 105 мс; v0.19.0: ортақ эксперт; v0.21.0: Colab T4 (sm_75) f32-де; v0.22.0: `rustgpt-gpu sft`; v0.23.0: `rustllm-gpu`, Qwen3/Llama Q8/Q4 декодері, T4-те 1.7B Q8 ≈ 92 токен/с; v0.24.0: граф қозғалтқышының CUDA орындаушысы `--engine graph`; v0.25.0: Qwen3.5-4B-Kazakh GPU-да, T4 ≈ 57 токен/с; v0.26.0: Mistral, 7B Q4 T4-те ≈ 44 токен/с; v0.27.0: Gemma 3, 4B Q4 T4-те ≈ 59 токен/с; v0.28.0: prompt бірден, T4-те 1.7B 128 токен 106 → 1243 токен/с; v0.29.0: MoE графта — Qwen3-MoE мен Mixtral; v0.30.0: `rustgpt-gpu eval`) |
| `crates/rust-vulkan` | Vulkan арқылы кез келген GPU-да, ноутбуктың кіріктірілген GPU-ында да: Vulkan + shaderc (`dlopen` арқылы, тек std), GLSL ядролары | ✅ v0.20.4 (V1: `Device`, `Buffer`, shaderc → `Kernel` + SPIR-V рефлексиясы, `Commands`, `Ops::gemm` — CPU-мен бит-бітімен; Intel UHD ≈ 500 GFLOP/с, 2 ағынды CPU-дан 1.5–3.2×. V2: оқыту ядролары — `Gemm` (NN/NT/TN/TT, batch), embedding, RMSNorm, RoPE, SwiGLU, causal softmax, cross-entropy, AdamW, grad norm. V3: `GpuModel` — Llama forward/loss/backward GPU-да, CPU-дан 5–8× жылдам. V4: `rustgpt-vk train` — `rustgpt train`-мен бірдей флагтар мен файлдар, нақты оқыту CPU-дан 4.9–6.3×. v0.5.0: Vulkan 1.1 / SPIR-V 1.3, телефонның Adreno 512-сі де іске қосылады. v0.5.1: `Device::fused_fma` — Adreno `fma`-ны екі рет дөңгелектейді, GEMM тесттері соған сай. v0.5.2: `vk_q8_gemv` — Q8 GEMV бенчмаркы, CPU-мен бит-бітімен. v0.6.0: `Ops::q8_matvec` — Q8_0 матрица × вектор GPU-да, rust-math-пен бит-бітімен. v0.7.0: `GpuDecoder` — Qwen3/Llama Q8 генерациясы GPU-да, бір токен бір batch-та. v0.8.0: `rustllm-vk generate | chat`. v0.10.0: `GpuQwen3` — CPU көшірмесінсіз жүктеу, 1.7B телефонда жүреді. v0.9.0: kernel-дер алғаш қолданылғанда компиляцияланады, `rustllm-vk` 7 с жылдам іске қосылады. v0.11.0: `rustgpt-vk sft` — чатқа үйрету GPU-да. v0.13.0: prompt-та head жоқ (Adreno prefill 1.31×), `rustllm-vk bench`. v0.13.1: Mistral-ды (тек граф) анық қатемен қабылдамайды. v0.14.0: граф қозғалтқышының Vulkan орындаушысы `--engine graph` — Qwen3.5, Mistral, Gemma 3, Q4/bf16 iGPU-да; Qwen3.5-4B-Kazakh Q4 Intel UHD-де ≈ 9.7 токен/с, CPU-дан 2.2×. v0.15.0: граф prompt-ты 32 токендік өтулермен өңдейді, токендеп бергенмен бит-бітімен бірдей; Intel UHD prefill 1.7B Q8 18.5 → 51, Qwen3.5-4B Q4 11.8 → 21.6 токен/с. v0.16.0: prompt көбейтінділері int8 dot product-пен (`dotPacked4x8EXT`), бит-бітімен бірдей; Intel UHD prefill 1.7B Q8 51 → 133, Q4 55 → 152, Qwen3.5-4B Q4 22 → 60 токен/с. v0.16.1: prompt attention-ы бірнеше query-ге кілт/мәнді бір рет оқиды, vec4 жинақтауыштар; 1.7B Q8 prefill 1024 токен 60 → 134, 2048: 35 → 113 токен/с. v0.16.2: бір токендік attention (vec4, GQA бастары кілтті бөліседі); 1.7B Q8 декод 2048 контекстте 8.2 → 13.3 токен/с, енді KV кэшті оқу жолағына тіреледі. v0.16.3: int8 prompt көбейтінділерінің x тайлы shared memory-де (≤ 8 KB, қосындылармен ортақ массив); prefill 128 токен 1.7B Q8 155 → 189, Q4 183 → 245, Qwen3.5-4B Q4 61 → 84 токен/с. v0.17.0: bf16 KV кэш опция ретінде (`--engine graph --kv-cache bf16`): кэш жады екі есе аз, 2048 контекстте декод +4%. v0.18.0: dispatch профилі (`Device::set_profiling`, `vk_decode_profile`), барьер тек тәуелділікте, инференс үшін кең RMSNorm; 1.7B Q8 декод 16.1 → 18.7 токен/с. v0.19.0: `Commands::flush` — бір токен ішінде жазу GPU-мен қатар, 18.7 → 19.2 токен/с. v0.20.0: MoE (Qwen3-MoE, Mixtral) графта. v0.20.1: Adreno-да 25+ токендік prompt тұрып қалмайды (prompt өтуінде flush жиірек), драйвер тастап кеткен жұмыс мәңгі күтудің орнына қате береді; Adreno 512 prefill 2.1 → 2.7 токен/с. v0.20.2: Q4 декод ядросы x блогын бір рет жүктейді, 4 жол бірге; Adreno 512 1.7B Q4 декод 1.10 → 1.75 токен/с, енді Q8-ден жылдам. v0.20.3: Q8 салмақтары 16 МиБ бөліктерге бөлінеді, шығыс кестесі 146 → 98 мс; Adreno 1.7B декод Q4 1.78 → 1.98, Q8 1.63 → 1.78 токен/с) |
| `crates/rust-asr` | Сөйлеуді тану (ASR), тек std: аудио кірісі, белгілер, transducer модельдері (SPEC §5j) | 🚧 v0.8.0 (`rustllm asr`, WAV және Telegram/WhatsApp Opus хабарлары, әдепкіде Q8 encoder; S6: encoder ағындармен, beam топпен; телефонда 4 ағын, RTF greedy 0.17, beam 4 0.20. S5: WAV → мәтін, greedy және beam 4; dev-50-де numpy эталонымен 50/50 бірдей, WER 8.0%. S3: WAV оқу, қайта дискреттеу, FFT, Kaldi fbank — torchaudio-мен ≤ 8.1e-5, numpy f64 эталонымен f32 дөңгелектеуінше) |

## Жол картасы

- [x] 1. Математикалық негіз (`rust-math`): v0.1.0 деректер моделі ✅, v0.2.0 операциялар ✅, v0.3.0 редукциялар ✅, v0.4.0 RNG + layout ✅
- [x] 2. Autograd (`+ - * / pow exp log tanh relu gelu`, `loss.backward()`): `rust-grad` v0.1.0
- [x] 3. NN ядросы: Linear, Activation, Dropout, Embedding, LayerNorm
- [x] 4. Loss: CrossEntropy, MSE
- [x] 5. Optimizer: SGD → AdamW
- [x] 6. Tokenizer: Character → BPE
- [x] 7. Dataset: txt / jsonl / csv, batch, shuffle
- [x] 8–9. Token + Position Embedding
- [x] 10–11. Attention → Multi-Head Attention
- [x] 12–14. FeedForward, Residual, Transformer Block
- [x] 15. GPT моделі
- [x] 16–18. Training, Inference, Sampling (Greedy / Temperature / Top-K / Top-P)
- [x] 19. Save/Load (`weights.bin`, `config.json`, `vocab.json`)
- [x] 20. CLI: `rustgpt train | generate | tokenize | benchmark`

## rust-math

Толығырақ: [`crates/rust-math/README.md`](crates/rust-math/README.md).

## rust-grad

Толығырақ: [`crates/rust-grad/README.md`](crates/rust-grad/README.md).

## rust-gpt

Толығырақ: [`crates/rust-gpt/README.md`](crates/rust-gpt/README.md).

```sh
cargo build --release -p rust-gpt
./target/release/rustgpt train --data corpus.txt --out model --steps 2000   # токендер corpus.txt.cache/-ке сақталады
./target/release/rustgpt generate --model model --prompt "Бір күні " --tokens 300
```

## rust-cuda (GPU-да оқыту)

Толығырақ: [`crates/rust-cuda/README.md`](crates/rust-cuda/README.md).

```sh
cargo build --release -p rust-cuda
./target/release/rustgpt-gpu train --data corpus.txt --out model --arch llama --batch 16 --grad-accum 2 --device 0,1
```

Серверде мыналар болуы керек:
- NVIDIA драйвері (`nvidia-smi` жұмыс істеуі керек);
- **NVRTC**. Ол драйвермен бірге келмейді, бөлек орнатылады: `sudo apt install cuda-nvrtc-13-2`. CUDA 13 үшін драйвер 580+ керек, ескі драйверге NVRTC 12.x жарайды;
- Linux x86_64, glibc ≥ 2.34.

Бинарды басқа серверге көшіре салуға болады: CUDA кітапханалары іске қосылғанда `dlopen` арқылы жүктеледі. Жаңа машинада тексеру: `RUST_CUDA_REQUIRED=1 cargo test -p rust-cuda --release`.

## rust-asr (сөйлеуді тану)

Толығырақ: [`crates/rust-asr/README.md`](crates/rust-asr/README.md). TinyASR-дің қазақ моделін «таза бөлме» тәсілімен өз қозғалтқышымызда іске қосу (SPEC §5j). S5 дайын: WAV-тан мәтінге дейін (encoder, decoder, joiner, TDT greedy және beam). S6 басталды: encoder ағындармен жүреді, beam іздеуі жылдамдатылды, `rustllm asr` encoder-ді әдепкіде Q8-де жүргізеді (`--weights f32`: сақталған күйінде).

```sh
cargo run -p rust-asr --release --bin rustasr -- --model MODEL_DIR --threads 4 FILE.wav   # не: rustllm asr …
cargo run -p rust-asr --release --example features -- FILE.wav
```

## rust-vulkan (кіріктірілген GPU)

Толығырақ: [`crates/rust-vulkan/README.md`](crates/rust-vulkan/README.md). Негіз бен GEMM (V1), оқыту ядролары (V2) GPU-дағы Llama моделі (V3, `GpuModel`) және `rustgpt-vk train` (V4: `rustgpt train`-мен бірдей флагтар мен checkpoint, бит-бітімен resume, CPU-дан 4.9–6.3× жылдам) дайын.

```sh
cargo run -p rust-vulkan --release --example vk_info      # Vulkan құрылғылары, шектеулері
cargo run -p rust-vulkan --release --example vk_gemm_bench # GPU мен CPU-дың GEMM жылдамдығы
cargo run -p rust-vulkan --release --example vk_train_bench # оқыту қадамы: GPU мен CPU
cargo run -p rust-vulkan --release --example vk_q8_gemv     # Q8 GEMV (генерация): GPU мен CPU
cargo run -p rust-vulkan --release --bin rustgpt-vk -- train --data FILE --arch llama --out DIR   # iGPU-да оқыту
RUST_VULKAN_REQUIRED=1 cargo test -p rust-vulkan
```

Керегі: Vulkan драйвері (Intel үшін Mesa) және shaderc (`libshaderc_shared.so.1`; Fedora-да `libshaderc` пакеті).

## Оқыту нұсқаулығы

Модельді қалай оқыту керек және неге солай істелетіні егжей-тегжейлі түсіндірілген веб бет: `docs/guide/index.html`. Компьютерде де, телефонда да оқуға ыңғайлы, интернетсіз ашылады.

```sh
python3 -m http.server 8000 -d docs/guide   # сосын браузерде http://localhost:8000
```

ЖИ және осы жоба туралы ЖИ білмейтін оқырманға арналған түсіндірме: `docs/ai/index.html` (қазақша) және
`docs/ai/en.html` (ағылшынша аудармасы). Мәтіні `docs/ai/src/kk.md` пен `en.md`-де; өзгерткен соң `python3 docs/ai/src/build.py`.

## Іске қосу

```sh
cargo test
cargo clippy --all-targets
```

> Termux (proot) ортасында линкер `.cargo/config.toml` арқылы баптаулы.
