# RustGPT

GPT архитектурасын Rust тілінде **нөлден** жазу жобасы. PyTorch, TensorFlow, Burn, Candle
сияқты дайын ML фреймворктары қолданылмайды: математика, autograd, attention,
optimizer және tokenizer — бәрі өзіміз жазған код.

Толық спецификация: [`SPEC.md`](SPEC.md). Claude Code-қа арналған нұсқаулық: [`CLAUDE.md`](CLAUDE.md).

## Құрылымы (Cargo workspace)

| Crate | Мазмұны | Күйі |
|---|---|---|
| `crates/rust-math` | Scalar/Vector/Matrix/Tensor, broadcasting, matmul, transpose, редукциялар (sum/mean/var/max/argmax), exp/ln/sqrt , Rng + Xavier/Kaiming, concat/split | 🔨 v0.4.0 |
| `crates/rust-grad` | autograd, nn қабаттары, loss, optimizer | ⏳ 2–5-этаптар |
| `crates/rust-gpt`  | tokenizer, dataset, attention, transformer, train, inference, CLI | ⏳ 6–20-этаптар |

## Жол картасы

- [ ] 1. Математикалық негіз (`rust-math`): v0.1.0 деректер моделі ✅, v0.2.0 операциялар ✅, v0.3.0 редукциялар ✅, v0.4.0 RNG + layout ✅
- [ ] 2. Autograd (`+ - * / pow exp log tanh relu gelu`, `loss.backward()`)
- [ ] 3. NN ядросы: Linear, Activation, Dropout, Embedding, LayerNorm
- [ ] 4. Loss: CrossEntropy, MSE
- [ ] 5. Optimizer: SGD → AdamW
- [ ] 6. Tokenizer: Character → BPE
- [ ] 7. Dataset: txt / jsonl / csv, batch, shuffle
- [ ] 8–9. Token + Position Embedding
- [ ] 10–11. Attention → Multi-Head Attention
- [ ] 12–14. FeedForward, Residual, Transformer Block
- [ ] 15. GPT моделі
- [ ] 16–18. Training, Inference, Sampling (Greedy / Temperature / Top-K / Top-P)
- [ ] 19. Save/Load (`weights.bin`, `config.json`, `vocab.json`)
- [ ] 20. CLI: `rustgpt train | generate | tokenize | benchmark`

## rust-math

Толығырақ: [`crates/rust-math/README.md`](crates/rust-math/README.md).

## Іске қосу

```sh
cargo test
cargo clippy --all-targets
```

> Termux (proot) ортасында линкер `.cargo/config.toml` арқылы баптаулы.
