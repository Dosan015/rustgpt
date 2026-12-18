## Introduction {#intro}

Artificial intelligence (AI) is a computer program that learns from examples. Nobody writes rules for it: it is shown many examples and finds the patterns in them by itself.

This document is for someone who knows nothing about AI. No mathematics is needed: every idea is explained with an everyday example. The first half explains how AI works, and more precisely how the "language models" that write text work. The second half is about the RustGPT project: all of these models written from scratch, without anyone else's ready-made library.

Everyday examples of AI:

- **A phone keyboard** suggests the next word.
- **A translator** (for example, Google Translate) turns text into another language.
- **Chatbots such as ChatGPT and Claude** answer questions, write letters and write code.
- **Face recognition** unlocks a phone from a photo of its owner.

Of these, this document is only about AI that works with text.

## A language model: a machine that predicts the next word {#lm}

A language model does one thing only: it reads the beginning of a text and predicts **how it continues**. ChatGPT and the models in RustGPT work on exactly this principle.

An example. Anyone who reads "Almaty is the largest … of Kazakhstan" knows at once that the next word is "city". A model thinks the same way, but it states its confidence as numbers:

| Next word | The model's estimate |
| --- | --- |
| city | 82% |
| metropolis | 9% |
| centre | 4% |
| every other word | 5% |

(These numbers are made up for the explanation.)

The model picks one word, adds it to the end of the text and predicts the next one. Word by word, a whole answer appears. A long story, a poem, program code: all of it is this one step repeated thousands of times.

A phone keyboard suggests the next word too, but it looks only at the last word or two. A language model takes the whole text into account: it "remembers" who the sentence was about and what the question asked. That is the difference.

## The tokenizer: turning text into numbers {#tokenizer}

A computer does not understand letters; it only computes with numbers. So text is first split into **tokens**, pieces of words, and each token gets its own number. This is the **tokenizer**'s job.

The tokenizer's "vocabulary" is limited: 4096 pieces in our small models. A frequent word becomes a single token, a rare word is split into several pieces. The examples below are the output of RustGPT's real tokenizer on Kazakh text:

| Text | Tokens | Count |
| --- | --- | --- |
| Алматы — Қазақстанның ең үлкен қаласы. ("Almaty is the largest city of Kazakhstan.") | Алматы · — · Қазақстанның · ең · үлкен · қаласы · . | 7 |
| Жасанды интеллект мысалдардан үйренеді. ("Artificial intelligence learns from examples.") | Жас · анды · ин · тел · л · ек · т · мыс · ал · дар · дан · үйрен · еді · . | 14 |

The words of the first sentence are frequent in Wikipedia, so each is one token. In the second sentence "интеллект" (intelligence) is rare and was split into five pieces. And "мыс·ал·дар·дан" (from examples) shows how Kazakh builds words: the stem and each suffix are separate tokens.

On average one token holds about 3 letters. The tokenizer itself also learns from text: it searches millions of letters for the pieces that repeat most often and fills its vocabulary with them. We tried two methods: **BPE** (merge pairs that often stand side by side) and **Unigram** (keep the most probable pieces). Unigram was slightly better on Kazakh text.

## A neural network: millions of dials {#network}

A model's "knowledge" is a set of numbers called **weights** (parameters). Our Nano model has 6.9 million of them; large models such as ChatGPT have hundreds of billions.

Think of the weights as the dials on a mixing desk. Each dial makes something a little stronger or a little weaker. One dial means nothing on its own, but when millions of dials are turned the right way together, the system knows that "city" follows "the largest … of Kazakhstan".

What happens inside the model:

1. Each token becomes a list of numbers (for example, 256 of them). The list describes the word's "meaning" in numbers: words with similar meanings get similar lists.
2. These numbers are multiplied by the weights and added up. This operation is called **matrix multiplication**, and it is most of the model's computation.
3. The result passes through several layers: each layer processes the previous layer's output.
4. At the end the model gives an estimate for every token in its vocabulary (each of the 4096): this is the table of percentages in the "language model" section.

There is no "mind" in it besides multiplying and adding. The larger the model (more parameters, more layers), the more complex the patterns it can capture, and the more computation it needs.

## Training: learning by making mistakes {#training}

At the start of training the weights are random numbers and the model knows nothing. Training corrects them step by step in this loop:

1. **Take a piece of text.** For example, 256 tokens from Wikipedia. The answer is known: at every position the next token is right there in the text.
2. **Predict.** The model predicts the next token at every position.
3. **Measure the error (loss).** If the model gives the correct token a low percentage, the loss is large; a high percentage, it is small.
4. **Turn the dials (gradient).** For every weight we compute the answer to "if we change it a little, which way does the error move?". The optimiser (AdamW here) moves each weight a little in the direction that lowers the error.
5. **Repeat.** Thousands of times.

Someone walking down a mountain in fog cannot see the valley; they only feel the slope under their feet and take a step downhill. The gradient is exactly that slope, only in millions of dimensions.

@@chart:loss@@

The loss starts at the level of random guessing (8.32 = ln 4096). The line is not smooth because every step sees a different piece of the mixed text.

Two important ideas:

- **The validation (val) set.** Part of the text is never shown to the model. If the model predicts that text well too, it has not memorised; it has really learned the language. Like not showing the exam questions in advance.
- **An epoch.** Reading the whole text once from start to finish. The 70-minute test on the phone saw only a quarter of the text.

## The transformer: words "pay attention" to each other {#transformer}

All of today's language models are built on a design called the **transformer** (invented in 2017). It is the T in GPT: Generative Pre-trained Transformer.

The transformer's key idea is **attention**. Take the sentence "Aigul finished the book, then gave it to a friend." To understand what "it" is, you have to look back: it is "the book". Attention lets each word compute which of the earlier words matter to it. For "it", the weight of "the book" comes out high and the weight of "Aigul" low.

The model is made of layers. Each layer (block) has two steps:

1. **Attention.** Each token gathers the information it needs from the tokens before it. The model may look only at *earlier* tokens: if it could see the future, "predict the next word" would be cheating.
2. **Thinking (MLP).** The gathered information is processed inside each token. This part is mainly where the model "stores" facts.

Our Nano model has 6 such layers; large models have 30–100.

Two more important parts:

- **RoPE (position signal).** Attention on its own does not know the order of words: "the dog chased the cat" and "the cat chased the dog" look the same to it. RoPE gives each token an "angle" that depends on its position, so the model can sense how far apart words are.
- **The KV cache.** When generating text, the model keeps what it computed for each earlier token so that it does not recompute the whole text for every new word. A new token computes only itself. This makes generating long texts much faster.

## Generating text and chat {#generation}

At every step the model gives an estimate for every token, and we **choose** one of them. The way we choose changes the character of the answer:

| Method | How it chooses | Result |
| --- | --- | --- |
| Greedy | Always the highest estimate | Stable, but often repeats the same words |
| Temperature | "Softens" the estimates and picks at random | Low (0.3): careful; high (1.2): bold, with more mistakes |
| Top-k | Only among the best k options | Completely out-of-place words never appear |
| Top-p | Among the best options that together reach probability p | A flexible version of top-k |

For example, for the Qwen3.5-4B-Kazakh model we recommend `--temperature 0.7 --top-p 0.8`.

### How a chat model is made

A model trained only on text (a **base model**) cannot answer questions: it only continues text. Ask it "What is inflation?" and it may simply write a few more questions.

Making a chat model takes a second stage: **SFT** (supervised fine-tuning). The model is shown thousands of question-and-answer dialogues. Questions are marked with a special `<|user|>` token and answers with `<|assistant|>`, and the error is counted only on the *answer part*. So the model learns to answer instead of repeating the question.

In RustGPT we ran SFT on the phone with 61,691 Kazakh dialogues. The model learned the chat format: it answers and stops at the `<|end|>` token. But the content is still weak: «Инфляция деген не?» ("What is inflation?") → «Жүкен жоспарлау - бұл пикцияда қолданылатын архитектура…» (a fluent-sounding but meaningless sentence about "an architecture used in fiction"). This is normal for a 7-million-parameter model: it knows little.

## RustGPT: writing everything from scratch {#project}

RustGPT is a project that writes everything described above, from the tokenizer to chat, from scratch in the **Rust** language. Its main goal is to train and run Kazakh-language models in pure Rust with few resources, even on a phone.

The project's main rules:

- **No outside libraries.** AI developers usually use ready-made tools such as PyTorch. Here there is only Rust's standard library (std): everything, starting with matrix multiplication, is written by hand.
- **Accuracy is checked.** Every computation is compared with an independent reference (Python/numpy, Hugging Face). For example, the Qwen3 model's results match the reference to about 0.00001.
- **Runs are repeatable.** Train twice with the same settings and the weights come out identical to the last bit. The same holds when a stopped training run is resumed.
- **Step by step.** The work is divided into milestones, and each milestone ends with tests.

The project does two kinds of work:

1. **Training our own models.** Small GPT models trained from scratch on Kazakh Wikipedia and web text (7–50 million parameters).
2. **Running existing models.** Open models such as Qwen3, Llama 3.2 and Qwen3.5-4B-Kazakh run on a phone or laptop with our own engine, and are adapted to Kazakh (LoRA).

The project runs in three places: an Android phone (Samsung, Termux), a Fedora laptop (Intel i3 with integrated graphics) and a rented NVIDIA GPU server.

## How the project is organised {#structure}

The project is split into six parts (in Rust they are called **crates**). They are like the floors of a house: the lowest is the foundation and the upper ones rest on it.

@@chart:crates@@

The benefit of this order: when rust-math gets faster, everything that rests on it gets faster too. The graphics-card versions (rust-cuda, rust-vulkan) re-implement rust-gpt's model and are checked against it. That is why the three programs (rustgpt, rustgpt-gpu, rustgpt-vk) read the same model files and can continue each other's training runs.

## The project's history {#history}

The project began in early December 2026 with a matrix library. Two weeks later it trains and runs models on a phone, a laptop and a GPU server. The most recent entry is at the top.

| Date | What was done | Result |
| --- | --- | --- |
| 2026-12-18 | Base models compared on Wikipedia, web text and a mix of both | The mix is best on the average of the two tests |
| 2026-12-17 | Faster training on the phone; chat (SFT) | ≈ 300 → ≈ 480 tokens/s on the phone; the Nano model learned the chat format |
| 2026-12-16 | An existing model on the laptop's integrated graphics (Vulkan) | Qwen3-1.7B: 15.6 tokens/s (10.3 on the processor) |
| 2026-12-15 | Training on the laptop's integrated graphics; an arithmetic test | 5–7 times faster than the processor; a model learned a+b with 99.4% accuracy |
| 2026-12-10 | The Muon optimiser, FP8, mixture of experts (MoE) | MoE trained better than a dense model in the same number of steps |
| 2026-12-09 | Training on an NVIDIA GPU (CUDA) | A 46-million-parameter Kazakh model trained in 58 minutes; speed close to PyTorch |
| 2026-12-06 | Running the Qwen3.5-4B-Kazakh model | 130 of 141 Kazakh questions answered correctly |
| 2026-12-04 | Running an existing model on the phone; compression (Q8/Q4) | Qwen3-1.7B at ≈ 4–5.5 tokens/s on the phone |
| 2026-12-03 | Direction chosen: run existing open models in pure Rust (rust-llm) | Qwen3-0.6B matches the reference to ≈ 0.00001 |
| early December | Matrices (rust-math), gradients (rust-grad), GPT (rust-gpt) | All 20 SPEC stages done: a model learns and writes text |

## The latest experiment: which text should a model learn from? {#experiment}

The model trained on a mix of Wikipedia and web text generalised best. Three identical Nano models (6.9 million parameters) were each trained on the phone for about 70 minutes. The only difference was the training text:

- **Wiki model**: 20 million letters of Kazakh Wikipedia;
- **Web model**: Kazakh text collected from the internet (FineWeb-2), 20 million letters;
- **Mix model**: both in equal shares, 19 million letters in total.

Then each model predicted two texts it had never seen. The measure is **nats/char**: the average error per letter. It does not depend on the tokenizer, so different models can be compared directly.

@@chart:compare@@

Each pure model wins on its own kind of text but falls behind on the other. The web model is especially weak on Wikipedia: web text is noisier (advertising, machine translation). The mix model was even better on web text than the pure web model: Wikipedia's clean language helps there too.

Each model was trained only once, but the differences are larger than the random variation measured earlier (0.01–0.02).

**Next step:** train the full mix (40 million letters) for longer on the Fedora laptop (5600 steps). The data is ready. After that, chat SFT can be done on top of that base model.

## Glossary {#glossary}

| Term | Meaning |
| --- | --- |
| AdamW, Muon | Optimisers: the rules that decide how to move the weights given the gradient |
| Base model | A model that has learned to continue text but not yet to answer questions |
| GPU (graphics card) | A chip that does thousands of simple computations at once; it multiplies matrices much faster than a processor |
| Gradient | Numbers that show which way to change each weight to lower the error |
| KV cache | Keeping the computations for earlier tokens during generation instead of recomputing them |
| LoRA | Adapting a large model by adding a small number of extra weights instead of retraining all of it |
| Loss (error) | A number for how far the model's prediction is from the right answer; lower is better |
| MoE | Mixture of experts: each token is processed by only two of the model's several parts |
| nats/char | Average error per letter; suitable for comparing models with different tokenizers |
| Parameter (weight) | One of the numbers adjusted during training; together they are the model's "knowledge" |
| Q8, Q4 (compression) | Storing weights in 8 or 4 bits: the file shrinks and accuracy drops slightly |
| SFT | Further training of a base model on question-and-answer dialogues to turn it into a chat model |
| Seed | The starting point of the random numbers; the same seed gives the same result |
| Token | A piece of text the model reads: a word, part of a word or a punctuation mark |
| Transformer | The design of today's language models: attention plus processing layers |
| Val (validation set) | Text the model never sees in training, kept only for evaluation |
| Epoch | One full pass over the whole training text |
