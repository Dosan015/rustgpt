## Introduction {#intro}

Artificial intelligence (AI) is a computer program that learns from examples. Nobody writes rules for it: it is shown many examples and finds the patterns in them by itself.

This document is for someone who knows nothing about AI. Every idea is explained with the real code, real models and real numbers of the **RustGPT** project. RustGPT writes text-generating models from scratch, without anyone's ready-made AI library. So nothing here "happens by magic somewhere": we can point to the file where each step is written.

The main "character" of this document is the **Nano** model: a small Kazakh language model that RustGPT trained from scratch on a phone (Samsung, Android) in 70 minutes. It has 6 917 376 numbers (parameters). It is thousands of times smaller than models like ChatGPT, but it works on exactly their principle. What happens inside a big model is easier to see in a small one.

How one sentence passes through the model (each step has its own section below):

1. **Text** "Мен мектепке" ("I [go] to school") →
2. **Tokens** «Мен» · « мектеп» · «ке» (the tokenizer cuts the text into pieces) →
3. **Ids** 2266 · 864 · 297 (each piece's number in the vocabulary) →
4. **Lists of numbers** each id becomes a list of 256 numbers →
5. **Model** 6 layers process these numbers →
6. **Scores** a probability for each of the 4096 tokens in the vocabulary that "this comes next" →
7. **Choice** one token is chosen and appended to the text, and everything repeats.

**Training** is showing the model millions of examples so that the scores of step 6 get closer to the truth. We will see that in full too.

:::tip How to read this
The sections build on one another in order. When you meet an unfamiliar word, see the Glossary at the end. Numbers in tables come from real RustGPT runs; only those marked "example" are made up for explanation. Kazakh examples are kept as they are, with a translation in brackets.

## Language model: a machine that predicts the next word {#lm}

A language model does one thing only: it reads the beginning of a text and predicts **what the next token will be**. ChatGPT and Nano both work on this principle. A long answer, a poem, program code: all of them are this one action repeated thousands of times.

The model does not give one answer: it gives a probability to *every* token in the vocabulary, adding up to 100%. For example, we gave Nano (the version trained on a Wikipedia + web mix) the text "Мен мектепке" ("I … to school"). It scored the next token like this:

| Next token | Nano's score |
| --- | --- |
| «,» (comma) | 4.9% |
| « қарай» (towards) | 2.3% |
| « » (a space) | 2.3% |
| « бар» (go) | 2.0% |
| « де» (too) | 1.1% |
| « кел» (come) | 1.1% |
| « жет» (reach) | 0.9% |
| the other 4089 tokens | 85.5% |

This is a real result (2026-12-18, `nano-mix-ug4096-s1`). The top scores make sense: "to school *towards*", "to school I *went*", "*came* to school", "*reached* school". The model does not "know" what the sentence means, but it has noticed that in Kazakh text a verb of motion follows "to school".

Let us show the small model's limits honestly too. Given "Алматы — Қазақстанның ең үлкен" ("Almaty is Kazakhstan's largest"), a person would say "қаласы" ("city") at once. Nano's top five: a space 2.5%, « 1» 2.4%, « «» 2.0%, « оңтүстік» ("south") 1.5%, « Қазақстан» 1.3%. "city" is not even in its top eight. Such knowledge does not fit into 7 million numbers (and 70 minutes of reading). A large model with billions of parameters says "city" right here: the principle is the same, the difference is size.

### Probability and a measure of "surprise"

An untrained model gives every token roughly the same score: with 4096 tokens, 1/4096 ≈ 0.024% each. The goal of training is to raise the score of the right token.

We measure how good a model is by asking "what percentage did it give the right answer?" We check this at thousands of places in a text and take the average. On average, Nano gives the right token about 0.6%. That looks small, but it is 25 times the starting 0.024%. Put differently: where the untrained model is lost among 4096 options at every step, Nano is "torn" between only about 164.

(These numbers come from the measure called **loss** in the following sections: Nano's val loss is 5.10, and e⁻⁵·¹⁰ ≈ 0.6%, e⁵·¹⁰ ≈ 164.)

## Tokenizer: turning text into numbers {#tokenizer}

Computers do not understand letters, they only compute with numbers. So text is first cut into **tokens** (pieces of words), and each token gets its own number. This is the job of the **tokenizer**. In RustGPT it lives in `crates/rust-gpt/src/tokenizer/`.

### The computer sees text as bytes

In a computer's memory each letter is stored as one or more **bytes** (a byte is one number from 0 to 255). The Latin letter "a" is one byte (97). The Kazakh letter "Қ" is two bytes (210 and 154). RustGPT's tokenizers work **at the byte level**: the first 256 "tokens" of the vocabulary are these 256 bytes. So any text, even a letter the model has never seen, can be turned into tokens: in the worst case it falls apart into bytes.

But working with bytes alone is wasteful: a Kazakh word is 10–20 bytes, and the model would need 10–20 steps per word. So frequent **pieces** are added to the vocabulary.

### BPE: merging frequent pairs

The first method is **BPE** (Byte Pair Encoding). Example (made up): suppose the text has many of the words "ата", "ана", "атам", "анам".

1. At first everything is single letters: а·т·а, а·н·а, а·т·а·м, а·н·а·м.
2. We look for the pair that most often stands together. Say "а·т". We merge it into one new token: «ат»·а, а·н·а, «ат»·а·м, а·н·а·м.
3. The next most frequent pair is "а·н" → «ан». Then «ат·а» → «ата», and so on.
4. We repeat until the vocabulary reaches the size we want (4096 for Nano).

In the end frequent words become whole tokens and rare words are split into pieces. RustGPT's BPE is in `bpe.rs`. Its merges are checked against a simple reference algorithm (`learn_merges_reference`): the fast version must not deviate from it by a single step, or saved models' vocabularies would break.

### Unigram: splitting by probability

The second method is **Unigram** (`unigram.rs`). It works the other way round: it starts with many candidate pieces, estimates how useful each piece is in the text, and drops the least useful ones step by step (25% per round). When a word can be split in several ways, it picks the most probable one.

On Kazakh, Unigram came out slightly better (1.531 instead of 1.542 nats/char on the same model, lower is better; this measure is explained in "Training"), with 3% fewer tokens. So Nano uses Unigram.

### Real results of Nano's tokenizer

| Text | Tokens | Count |
| --- | --- | --- |
| Мен мектепке бардым. (I went to school.) | Мен · ␣мектеп · ке · ␣бар · ды · м · . | 7 |
| мектептерімізде (in our schools) | мек · теп · тер · іміз · де | 5 |
| 2026 жылы (in 2026) | 2 · 0 · 2 · 6 · ␣жылы | 5 |
| ҚАЗАҚСТАН (KAZAKHSTAN) | Қ · А · З · А · Қ · С · Т · АН | 8 |

("␣" is the space before a word. A token carries its leading space with it, so the start of a word and the middle of a word are different tokens.)

What we can see:

- **Suffixes are separate.** «бар·ды·м» (go·past·I), «тер·іміз·де» (plural·our·in): the tokenizer found the agglutinative nature of Kazakh by itself; nobody taught it grammar.
- **Digits are always separate.** This is deliberate (`--pretokenizer words`): if "2026" were one token, the model would have to memorise every number separately. With separate digits it can see how numbers are built.
- **Words in capitals are expensive.** "ҚАЗАҚСТАН" became 8 tokens, while "Қазақстан" is 1. We also tested giving capitals as a special marker (`--case marker`), but it did not help the small model (1.539 vs 1.531), so Nano does not use it.

### How many tokens should the vocabulary have?

A larger vocabulary cuts text into fewer tokens (easier for the model), but the model's input and output tables grow (more computation). We measured with the same small model (4 layers):

| Vocabulary size | Error (nats/char, lower is better) |
| --- | --- |
| 1024 | 1.628 |
| 2048 | 1.592 |
| 4096 | 1.542 |
| 8192 | 1.539 (but 1.45× slower) |

Beyond 4096 there is almost no gain, so Nano uses 4096. On average one token holds 3.1 characters: the 19 035 120-character training text became 5 839 173 tokens.

:::why The tokenizer learns too
The tokenizer's vocabulary is not written by hand: it is built automatically from the training text. That takes a few minutes, so RustGPT stores the finished vocabulary and tokens in a `.cache` folder next to the text. Later runs do not compute it again.

## Numbers and matrices: the foundation of everything {#math}

Inside the model there are only numbers. They come in three shapes:

- **Vector**: a list of numbers. For example, one token's "meaning" in Nano is a vector of 256 numbers.
- **Matrix**: a table of numbers (rows and columns). For example, a 256 × 256 table.
- **Tensor**: a table with more dimensions. For example, in one training step, 8 texts × 256 tokens × 256 numbers.

Most of the model's computation is one operation: **matrix multiplication**. It means "multiply each row by each column and add up". Example (made up): multiply the vector [1, 2, 3] by a 3 × 2 matrix:

| | column 1 | column 2 |
| --- | --- | --- |
| row 1 | 1 | 0 |
| row 2 | 0 | 1 |
| row 3 | 1 | 1 |

The result: the first number is 1·1 + 2·0 + 3·1 = 4, the second 1·0 + 2·1 + 3·1 = 5. That is [4, 5]. This took 6 multiplications and 6 additions.

In Nano, processing one token once takes about 14 million such operations (twice the parameter count). Training triples that: computing the error backwards (below) costs twice as much as the forward pass. An 800-step training run is about 70 trillion operations. The phone did it in 70 minutes, that is, about 16 billion operations per second.

### rust-math: fast multiplication

In RustGPT this multiplication is done by the `rust-math` crate (`crates/rust-math/src/kernels.rs`, `simd.rs`). Speed rests on three things:

1. **SIMD.** The phone's processor (ARM, NEON) multiplies 4 numbers with one instruction, the laptop's (Intel, AVX2) 8. This code had to be written by hand with the processor's special instructions.
2. **Blocks.** The matrix is cut into small blocks so they fit into the processor's fast memory (cache) and are reused there as much as possible.
3. **Threads.** The phone's 4 big cores compute different parts of one multiplication at the same time. On Android waking threads is itself expensive (0.5–1.4 ms per wake-up, ≈ 5 ms to start threads), so the threads do not sleep: they "spin" for 10 ms waiting for the next job.

Thanks to this work, Nano's training on the phone sped up from about 300 to 480 tokens/s (2026-12-17).

:::why Why bit-identical results matter
On a computer, adding fractional numbers depends on the order: (a + b) + c and a + (b + c) may differ in the last digit. In RustGPT the order of additions is the same whatever the number of threads. So if you train twice with the same settings, the weights come out identical to the bit. This makes bugs easy to find: if a result changes, the cause is a code change, not chance.

## Neural network: what is inside Nano {#network}

A model's "knowledge" is numbers called **weights** (parameters). Think of them as the knobs on a mixing desk. One knob means nothing, but when millions of knobs are turned just right together, the system knows that "I went" follows "to school".

Nano's settings (`config.json`): vocabulary 4096, vector length 256, 6 layers, 4 "heads", a text window of 256 tokens. Its 6 917 376 parameters split like this:

| Part | Shape | Parameters |
| --- | --- | --- |
| Input table (embedding) | 4096 × 256 | 1 048 576 |
| Each layer's attention (Q, K, V, output) | 4 × 256 × 256 | 262 144 |
| Each layer's MLP (3 matrices) | 3 × 256 × 704 | 540 672 |
| Each layer's two RMSNorms | 2 × 256 | 512 |
| **One layer in total** | | 803 328 |
| **6 layers** | | 4 819 968 |
| Final RMSNorm | 256 | 256 |
| Output table (lm_head) | 256 × 4096 | 1 048 576 |
| **Total** | | **6 917 376** |

Each number takes 4 bytes (f32), so the model file `weights.bin` is 27.7 MB. For comparison: Qwen3-1.7B has 1.7 billion parameters, and GPT-4-class models have hundreds of billions.

### What the parts do

1. **Input table.** A table of 4096 rows: each token's id picks one row. «мектеп» (id 864) → the 256 numbers of row 864. At the start of training these numbers are random; at the end, tokens with similar meanings have similar vectors.
2. **6 layers.** Each has "attention" (tokens take information from one another) and an "MLP" (each token thinks on its own). In full in the next section.
3. **Output table.** Turns the final 256 numbers into 4096 scores: one number per token (called a **logit**). Then the **softmax** operation turns them into percentages: it takes the exponential of each number and divides by their sum. The result is the table in the "Language model" section.

Two helper parts:

- **The main channel (residual).** A layer does not replace the vector, it *adds a correction* to it: x → x + layer(x). Information passes through all 6 layers without getting lost, and during training the gradient reaches the lower layers too. Without this idea deep models do not train.
- **RMSNorm.** Before entering each layer, the vector's "size" is brought to a standard level (the numbers are divided by the square root of their mean square). Numbers do not grow or shrink from layer to layer.

:::why How the starting numbers are chosen
At the start of training the weights are random, but not just any random: they are drawn from a normal distribution with mean 0 and spread 0.02, and the matrices that write into the main channel are √12 times smaller still. Once we started with another method (Xavier): a 12-layer model learned nothing for 380 steps. It looks like a small detail, but it is decisive.

## Training: learning by making mistakes {#training}

At the start of training the weights are random and the model knows nothing. Training corrects them step by step in this loop. We trained Nano on the phone with exactly this command:

```
rustgpt train --data data/kk/mix/train-20m.txt --arch llama \
  --layers 6 --embd 256 --heads 4 --block 256 --batch 8 \
  --tokenizer unigram --vocab-size 4096 --pretokenizer words \
  --steps 800 --lr 3e-3 --min-lr 3e-4 --warmup 80 --threads 4 --seed 1
```

In one step (`crates/rust-gpt/src/trainer.rs`):

1. **Take text pieces.** Pieces of 256 tokens from 8 random places of the training text (`--batch 8 --block 256`): 2048 tokens in total. The answer is known: the next token at every position is in the text itself. So one piece gives 256 questions.
2. **Predict.** At every position the model scores the next token.
3. **Measure the error (loss).** At every position: if the model gave the right token probability p, the error is −ln p. 100% gives 0, 1% gives 4.6, 0.024% gives 8.3. The average over the 2048 positions is the step's loss.
4. **Compute the gradient.** For each weight: "if we changed it slightly, which way and how much would the loss change?"
5. **Move the weights.** The optimiser (AdamW) moves each weight a little in the direction that lowers the loss.

Nano's 800 steps saw 1.6 million tokens: 28% of the training text. One step took about 5 seconds on the phone, 4200 seconds (70 min) in total.

### Gradient: "feeling the slope"

A person walking down a mountain in fog cannot see the bottom. But they feel the slope with their feet and take a step downhill. The gradient is exactly that "slope", only in 6.9 million dimensions: one direction per weight.

An example with one weight (made up). The model is y = w · x, the input x = 2, the right answer 3, the weight now w = 0.5.

- Prediction y = 1, error (y − 3)² = 4.
- Gradient: if we increase w slightly, y grows and the error falls. By calculation its value is 2 · (y − 3) · x = −8 (the minus sign means w should increase).
- Step: w := w − 0.05 · (−8) = 0.9. Now y = 1.8 and the error is 1.44. It went down.

The model does exactly this, only with millions of weights and a long chain: token → table → 6 layers → softmax → loss. The derivative of each link is known; multiplying them along the chain is **backpropagation**.

### rust-grad: computing the gradient automatically

Deriving the gradient of each weight by hand is impossible. RustGPT's `rust-grad` crate does it automatically (`crates/rust-grad/src/var.rs`, `ops.rs`). As each operation (multiply, add, softmax…) runs, it records a "graph": which number came from where. Once the loss is computed, it walks the graph backwards and spreads the gradient with each operation's own rule.

Each operation's backward rule is checked with **gradcheck**: we actually nudge a weight by 0.000001, measure how the loss changes, and compare that with the automatic gradient. If they disagree, there is a bug.

### AdamW: a smarter step

In the example above each weight moved by "gradient × a constant". AdamW is smarter:

- **Momentum.** It averages the gradients of recent steps, so the "noise" of one step does not spoil the direction. Like a ball rolling down a hill.
- **Its own step for each weight.** A weight whose gradient is always large moves carefully; one that rarely changes moves more boldly.
- **Weight decay.** At every step all weights are pulled slightly towards zero, so the model does not memorise individual examples.

During training each parameter also has its gradient and AdamW's two numbers, so memory is four times the model itself.

### Learning rate and schedule

The **learning rate** is the size of one step. Too large and training "jumps" and breaks; too small and it takes forever. Nano's log:

| Step | Learning rate | What is happening |
| --- | --- | --- |
| 0 | 0.0000375 | Warm-up: the random model starts carefully |
| 50 | 0.00191 | Warm-up continues |
| 100 | 0.00299 | Reached the peak (0.003) |
| 400 | 0.00188 | Falling gradually (along a cosine curve) |
| 799 | 0.0003 | Ten times smaller at the end: fine corrections |

|g| in the log is the overall size of the gradient. At step 0 it was 3.57, then it settled around 0.5. A gradient larger than 1.0 is scaled down to 1.0 (`--clip`), so that one "bad" piece cannot wreck the model.

@@chart:loss@@

The starting loss is at the random-guess level: 8.37 ≈ ln 4096 = 8.32. The line is not smooth because each step sees a different piece of text: some easy, some hard.

### Validation set, epochs and chance

- **The val (validation) set.** We never show part of the text to the model. Ours is 268 articles (408 417 characters), split off by a hash of the Wikipedia article title. If the model predicts that text well too, it has not memorised: it has really learned the language. Like not showing the exam questions in advance.
- **Memorising (overfitting).** If a model sees one text over and over, its training loss keeps falling, but at some point its val loss starts to rise. For example, a 50-million-parameter model stopped improving on val after about 6 epochs of Wikipedia.
- **Epoch.** One full pass over the whole training text. Nano covered 0.28 epochs in 800 steps.
- **Seed.** The starting point of the random numbers. Same seed, same result. Retraining with another seed moves a Nano-sized model's result by about 0.01–0.02 nats/char. So we do not trust two results that differ by less than that.
- **Stop and resume.** Training can be stopped at any step and continued later. In RustGPT a resumed run is bit-identical to an uninterrupted one: the optimiser's state and the random generator's state are saved in `train_state.bin` too.

:::why What nats/char means
Loss is computed per *token*, and each tokenizer's tokens have different lengths. For a fair comparison we divide the total error by the number of *characters*: this is **nats/char** (`rustgpt eval --text`). Nano: 1.55 (a version trained for 7 times more steps: 1.25). Our 46-million-parameter model (trained on a GPU): ≈ 0.83. The best ready-made Kazakh model, Qwen3.5-4B-Kazakh: 0.595. (They were tested on different texts, so this is only a rough comparison.)

### How big should the model be?

A bigger model (more parameters) learns language better, but it also needs more text. Our Kazakh text is limited, so we tested this: on one corpus (12.3M tokens) we trained five model sizes (from 0.4 to 19.5 million parameters), and trained two of them on the same text 2 and 4 times (epochs). All in the same way, on Colab's T4 graphics card, in about 2.5 hours.

| Model (parameters, without embeddings) | 1 epoch | 2 epochs | 4 epochs |
| --- | --- | --- | --- |
| S1 (0.4M) | 1.272 | | |
| S2 (1.8M) | 1.207 | 1.132 | 1.063 |
| S3 (4.8M) | 1.167 | | |
| S4 (9.9M) | 1.133 | 1.036 | **0.990** |
| S5 (19.5M) | 1.127 | | |

The numbers are the error on unseen Wikipedia text, nats/char (lower is better). What they show:

- **If the text is seen only once, a bigger model gains little.** S5 is twice the size of S4 but only 0.006 better. The model ran out of text to learn from.
- **Repetition helps.** The small S2 trained four times on the text (1.063) beat S5, ten times bigger, trained once (1.127), with less computation.
- **Best of all: a medium model and repetition.** S4 at 4 epochs gave 0.990: the lowest error we have seen on these texts (the earlier Nano run: 1.251).

@@chart:scaling@@

Such a relation is called a **scaling law**: the error falls along a smooth, predictable curve as the model and the text grow. A curve fits our measurements well (deviation 0.0075), but it counts repeated text as if it were new, so we do not yet trust it beyond 4 epochs. In S4 the gain from repetition has started to shrink: 0.097 from 1 to 2 epochs, 0.046 from 2 to 4. The next experiment showed what happens further.

**The limit of repetition, and dropout.** We went on to 8 and 16 epochs. The small S2 kept improving up to 16 epochs (1.019), while S4 got slightly worse at 8 epochs (0.997): it started to memorise the text. A bigger model memorises more readily. A simple brake is **dropout**: during training 10% of the neurons are switched off at random, so the model cannot memorise single sentences and has to learn the general patterns. With dropout S4 reached **0.957** at 8 epochs (web 1.018): today's best result.

**A new base and chat.** We trained this model further on chat dialogues for 10,000 steps (mixing in 25% of the base text so that it does not forget). On unseen dialogues the error of the reply was 0.804 nats/char; our best chat model before (twice the size) had 0.995. It forgot little of the base text (0.957 → 0.981). It answers a greeting with a greeting and a poem request with a poem, but it knows no facts ("the capital of Kazakhstan is China") and sometimes repeats one word over and over. A "repetition penalty" reduces that: when the model would pick again a word it already used in the reply, its score is lowered a little (`rustgpt chat --presence-penalty`, default 1). On 100 unseen questions the repeated word triples fell from 9.4% to 1.8%.

## Transformer: tokens "pay attention" to each other {#transformer}

All modern language models are built on the **transformer** (2017). The T in GPT stands for it: Generative Pre-trained Transformer. Nano uses its **Llama** variant (`--arch llama`): the improvements used in Meta's models (RoPE, RMSNorm, SwiGLU). RustGPT also has the older GPT-2 variant. On the same small model the Llama variant came out better (val 5.171 vs 5.531).

### Attention

Take the sentence "Aigul read the book, then gave it to her friend". To understand "it" you have to look back: it is "the book". Attention lets each token work out which of the earlier tokens matter to it and gather information from them.

It works with three vectors, a bit like a library. Each token multiplies its vector by three matrices and gets three new vectors:

- **Q (query):** "what do I need?" For "it": "I am a pronoun; which thing is being talked about?"
- **K (key):** "what do I have?" For "the book": "I am a thing, an object of the verb."
- **V (value):** "if you pick me, this is what you get": the information the token hands over.

Then:

1. The Q vector of "it" is compared with the K vector of each earlier token (multiply and add). A good match gives a large number.
2. Softmax turns the numbers into percentages.
3. The V vectors of the earlier tokens are added up, each with its percentage. "it" receives this sum.

Example (numbers made up for explanation):

| Earlier token | Q·K number | Share of attention |
| --- | --- | --- |
| Aigul | 1.0 | 10.4% |
| the book | 3.0 | 76.9% |
| read | 0.5 | 6.3% |
| it (itself) | 0.5 | 6.3% |

More than three quarters of the new vector of "it" came from "the book". So "it" now carries information about the book.

Three more details:

- **No looking into the future.** A token attends only to *earlier* tokens (the causal mask). Otherwise "predict the next token" would be cheating: the answer would be visible. RustGPT's tests check this specifically: changing a later token must not change the results for earlier ones.
- **Several heads.** In Nano attention is split into 4 "heads" of 64 numbers each. Each head looks for its own thing: one grammar, one the previous word, one the topic (roles the model learns by itself; we do not assign them).
- **Scaling.** The Q·K numbers are divided by √64 = 8. Otherwise they get too large, softmax gives 100% to one token, and learning stalls.

### RoPE: marking positions

On its own, attention does not know the order of words: "the dog chased the cat" and "the cat chased the dog" look the same to it. **RoPE** "rotates" each token's Q and K vectors according to its position. When two tokens are compared only the difference of the angles remains, so the model senses "this token is 3 positions before me".

### MLP: each token "thinks"

After attention each token processes its vector on its own: 256 numbers → 704 numbers → 256 numbers. In the middle there is a "gate" called **SwiGLU**: of two different 704-number vectors, one decides how much of the other passes through. This is where the model mainly "stores" facts: 67% of each layer's parameters are here.

### KV cache: faster text generation

When generating text, each new token attends to the earlier ones. The K and V vectors of earlier tokens do not change, so RustGPT keeps them (the **KV cache**). A new token only computes itself. For Nano a 256-token cache is 6 layers × (K + V) × 256 tokens × 256 numbers × 4 bytes ≈ 3.1 MB. A test checks that generation with and without the cache gives the same result (`crates/rust-gpt/src/decoder.rs`).

## Text generation and chat {#generation}

At every step the model scores all tokens, and we **choose** one of them (`crates/rust-gpt/src/sampling.rs`). How we choose changes the character of the answer.

### Temperature: a real example

We gave Nano "Қазақстан Республикасының астанасы —" ("The capital of the Republic of Kazakhstan is"). Probabilities from the same logits at three temperatures (a real result):

| Next token | T = 0.5 (careful) | T = 1 (normal) | T = 2 (bold) |
| --- | --- | --- | --- |
| « 1» | 81.1% | 24.6% | 1.9% |
| « 2» | 6.6% | 7.0% | 1.0% |
| « Ертіс» (Irtysh) | 3.3% | 5.0% | 0.9% |
| outside the top eight | 2.8% | 50.2% | 93.2% |

Temperature is a number the logits are divided by before softmax. With a small T the best option dominates; with a large T the scores even out and any token may come out (many mistakes). Here the model wants to start with "1" and write a year (in Wikipedia texts a number often follows a dash). "Astana" is not in its knowledge: again the limit of the model's size.

### The greedy trap

If we always take the highest-scoring token (greedy), Nano quickly gets stuck. Real results:

- "Қазақстан Республикасының Президенті" ("The President of the Republic of Kazakhstan") → "… Мемлекеттік мемлекеттік мемлекеттік мемлекеттік …" ("state state state …")
- "Ол 1995 жылы" ("In 1995 he") → "… 1999 жылы 2019 жылы 1999 жылы 2019 жылы"

A word that once got a high score raises its own probability again, and the model goes round in a circle. So in practice random choice is used, with limits:

| Method | How it chooses |
| --- | --- |
| Top-k | Only among the best k options |
| Top-p | Among the best options whose total probability reaches p |
| Presence penalty | Lowers the scores of tokens already in the text: holds back repetition |

For example, for chatting with Qwen3.5-4B-Kazakh we recommended `--temperature 0.7 --top-p 0.8`, and a presence penalty stopped its loops in chat.

### How a chat model is made

A model trained only on text (a **base model**) cannot answer questions: it only continues text. Ask "What is inflation?" and it may write a few more questions, because lists of questions are common on the internet.

Making a chat model takes a second stage, **SFT** (supervised fine-tuning, `rustgpt sft`). The model is shown thousands of "question and answer" conversations. RustGPT wraps them like this:

```
<|user|>Инфляция деген не?<|end|><|assistant|>Инфляция — бағалардың жалпы өсуі…<|end|>
```

- `<|user|>`, `<|assistant|>`, `<|end|>` are three **special tokens** added to the vocabulary. Ordinary text never turns into them: even if a user types "<|end|>", it stays plain letters. This protects the model from being tricked.
- The new tokens' input vectors start as the average of the existing vectors.
- The error is computed **only on the answer** (a mask): the model learns to answer, not to predict the question.

In RustGPT we ran SFT on the phone with 61 691 Kazakh conversations. The val loss on the replies fell 3.95 → 3.41 in 800 steps (81 min), and to 3.26 after 600 more. The model learned the chat format: it answers and stops at `<|end|>`. But the content is still weak: "What is inflation?" → "Жүкен жоспарлау - бұл пикцияда қолданылатын архитектура…" (grammatical-looking nonsense). The format comes from SFT; the knowledge comes from the base model. A 7-million-parameter base model knows little.

Later we trained the Nano that had been trained for longer on all the conversations on the laptop's graphics for 10 000 steps (41 minutes). The sentences were fluent, but the reply did not fit the question: asked about inflation, it wrote about climate. The cause was a bug in our code. The model reads text through windows of 256 tokens, and we cut each window at a random place. Most of the text is in long replies, so a window often began in the middle of one: for 84% of the tokens it learned from, the question was not fully visible.

After the fix every window begins at the start of a conversation. To check, we had the model predict the replies of 400 conversations after their own question and after someone else's. The difference between the two shows how much the model uses the question: it grew from 0.083 to 0.209. Now it writes a poem when asked for a poem and gives a list when asked for advice. But its facts are still wrong: 7 million parameters know little. To look for other bugs we compared the whole chain again with an independently written calculation: the tokenizer, the model, the graphics card and the text generation all agreed. One more observation: the chat-trained model became worse at predicting plain text (on wiki 1.25 → 1.59 nats/char). Forgetting the old while learning the new is typical of neural networks.

## Running large ready-made models {#llm}

Training a model with billions of parameters from scratch takes thousands of GPU-months. But some companies publish the weights of trained models (**open-weight models**): Alibaba's Qwen, Meta's Llama. ISSAI (Nazarbayev University) adapted Qwen3.5-4B to Kazakh. RustGPT's `rust-llm` crate runs these models with its own engine: from the file format (`safetensors`) to the tokenizer and the model.

### Checking against a reference

Because we wrote the model ourselves, "does it work correctly?" is the key question. Every model is compared with an independent Python/numpy program (at high precision, f64). On Qwen3-0.6B the difference is 0.000013, on Llama 3.2 1B 0.000023: the natural rounding of fractional numbers. The tokenizer must match the Hugging Face library token for token.

### Compression: Q8 and Q4

A model's weights are usually stored as 2-byte numbers (bf16): Qwen3-1.7B is ≈ 3.5 GB. That is heavy for a phone's memory. **Quantisation** squeezes each weight into 8 or 4 bits.

Q8 works like this (`crates/rust-math/src/quant.rs`): weights are grouped 32 at a time. In each group the largest absolute value is found, and scale = that value / 127. Each weight becomes a whole number between −127 and 127. Example (made up, three numbers of a group):

| Original | Whole number (scale 0.5 / 127) | Restored |
| --- | --- | --- |
| 0.50 | 127 | 0.500 |
| −0.12 | −30 | −0.118 |
| 0.03 | 8 | 0.031 |

The error is small, and 32 numbers take 36 bytes instead of 128 (f32): 32 whole numbers and a 4-byte scale. Qwen3-1.7B's files: Q8 1.95 GB, Q4 1.24 GB.

But the cost of compression depends on the language: on Qwen3-0.6B, Q4 raised the error (perplexity) of English text by 5.6% and of Kazakh by 25%. So RustGPT has **mixed** compression: sensitive layers stay Q8, the rest become Q4. And **calibrated** Q4: it measures activations on real text and keeps the important weights more precisely. On Qwen3-1.7B the calibrated mixed version is only 0.4% worse than Q8, at 1.44 GB.

### Memory limits the speed

To produce one token, the model must read *all* its weights once. The phone reads about 5.5 GB per second from memory. So a 1.7B Q8 model gives ≈ 4 tokens/s on the phone, and Q4 ≈ 5.5 tokens/s: however much faster we make the arithmetic, we cannot beat the memory's read speed.

One more trick: of the model's 151 936-token vocabulary, keep only those that occur in Kazakh text (`--vocab`). The final table shrinks and generation gets about 20% faster.

### LoRA: adaptation, and its lesson

**LoRA** adapts a large model without retraining it fully: small "correction" matrices are added to each matrix, and only those are trained. We trained Qwen3-1.7B on Kazakh text for 300 steps (5.1 hours): the error on Kazakh text (PPL) improved 7.50 → 6.32.

But on a 41-question test the result got *worse*: 19/41 → 14/41. The model continued Kazakh better but mixed up facts (it said "Berlin" where the right answer was "Paris"). The lesson: predicting text well and answering correctly are different things. Test models not only by their error but with real questions too (`rustllm eval`).

The best result is ISSAI's Qwen3.5-4B-Kazakh: 130 of 141 Kazakh questions right (in RustGPT, on the Fedora laptop, ≈ 4–5 tokens per second).

## Graphics cards: why a GPU is fast {#gpu}

A processor (CPU) is a few very clever workers: they do any complex task quickly, but there are only 4–8 of them. A graphics card (GPU) is thousands of simple workers: each is slow, but all work at once. Matrix multiplication is millions of identical, independent multiplications, so it suits the GPU exactly.

RustGPT has two GPU paths:

- **rust-cuda (NVIDIA).** On a rented NVIDIA L40S server. All compute kernels are written by hand in CUDA C (no ready-made library such as cuBLAS). A 46-million-parameter Kazakh model was trained in 28 000 steps in 58 minutes. One training step of the same model takes 26.0 ms, and 23.8 ms in the best-tuned PyTorch: only 9% slower than the world's most popular tool.
- **rust-vulkan (any GPU).** On the Fedora laptop's built-in Intel graphics, training is 5–7 times faster than the processor (46M model: 1095 vs 222 tokens/s). Qwen3-1.7B generation: 15.6 tokens/s (10.3 on the processor). Through the graph engine the strongest Kazakh model, Qwen3.5-4B-Kazakh (Q4), runs on the card too: 9.7 tokens/s, 4.4 on the processor.

But on the phone's Adreno GPU, generation came out *slower* than the processor (1.65 vs 4.14 tokens/s). The reason is in the previous section: generation is limited by memory, and on a phone the GPU and CPU share the same memory. A GPU only wins when there is a lot of computation.

:::why Why speed depends on bf16 and FP8
A GPU's special units multiply 2-byte (bf16) and 1-byte (FP8) numbers several times faster than 4-byte ones. In RustGPT training with bf16 is about 4 times faster than f32, at the same quality (the same val). FP8 sped up our model sizes by only 0.5–1.5%, so that direction was closed.

## RustGPT: writing everything from scratch {#project}

RustGPT writes everything described above, from the tokenizer to chat and the GPU kernels, from scratch in the **Rust** language. The main goal is to train and run Kazakh models in pure Rust with few resources (even on a phone).

The project's main rules:

- **No external libraries.** AI developers usually use ready-made tools such as PyTorch. Here there is only Rust's standard library (std): from matrix multiplication to reading JSON, everything is written by hand. Even the graphics driver is only loaded when the program starts.
- **Accuracy is checked.** Every computation is compared with an independent reference (Python/numpy, Hugging Face, an f64 model on the processor). The GPU versions are compared with the model on the processor.
- **Reproducible.** Train twice with the same settings and the weights are identical to the bit. The same holds when a stopped run is continued.
- **Risky code is limited.** Code marked "unsafe" in Rust, which the compiler cannot check, is allowed in only four places (SIMD, the thread pool, the boundary to the CUDA and Vulkan drivers), each with an explanation.
- **Step by step.** Work is split into milestones (`SPEC.md`); each ends with tests (`cargo test`), a lint check (`clippy`) and documentation.

The project runs in three places: an Android phone (Samsung, Termux), a Fedora laptop (Intel i3, built-in graphics) and a rented NVIDIA GPU server.

## Project structure {#structure}

The project is split into six parts (in Rust they are called **crates**). They are like the floors of a house: the lowest is the foundation, the upper ones rest on it.

@@chart:crates@@

Where the topics of this document live in the code:

| Topic | File |
| --- | --- |
| Matrix multiplication, SIMD, threads | `crates/rust-math/src/kernels.rs`, `simd.rs`, `parallel.rs` |
| Gradients, layers, AdamW | `crates/rust-grad/src/var.rs`, `ops.rs`, `nn/`, `optim/` |
| Tokenizers | `crates/rust-gpt/src/tokenizer/` |
| Attention, MLP, model | `crates/rust-gpt/src/attention/`, `transformer/`, `model/` |
| Training loop | `crates/rust-gpt/src/trainer.rs` |
| Generation, KV cache, sampling | `crates/rust-gpt/src/decoder.rs`, `sampling.rs` |
| Chat (SFT) | `crates/rust-gpt/src/chat.rs` |
| Ready-made models, compression, LoRA | `crates/rust-llm/src/qwen3.rs`, `convert.rs`, `finetune/` |
| GPU | `crates/rust-cuda/src/kernels/`, `crates/rust-vulkan/src/kernels/` |

The benefit of this order: when rust-math gets faster, every part that rests on it gets faster too. The graphics-card versions (rust-cuda, rust-vulkan) repeat rust-gpt's model and are checked against it. That is why the three programs (rustgpt, rustgpt-gpu, rustgpt-vk) can read the same model file and continue each other's training.

## Inside rust-math: the number store {#inside-math}

`rust-math` is the foundation of the whole project: 20 modules, about 5 200 lines of code, 157 tests. There is nothing about AI in it: only storing numbers and computing with them fast. The other five crates rest on it.

### How numbers are stored

| Module | What is in it | In plain words |
| --- | --- | --- |
| `numeric.rs` | `Numeric`, `Float` | What a "number" is: a type you can add and multiply. Two today: f32 (4 bytes, fast) and f64 (8 bytes, precise, for checking) |
| `dtype.rs` | `DType` | A label for the kind of numbers stored in a file |
| `shape.rs` | `Shape` | The shape: a scalar (one number), a vector [256], a matrix [256, 704], a tensor [8, 256, 256] |
| `memory.rs` | `Buffer`, `Layout` | The numbers lying in one row in memory, and the sum "where is element (i, j)?" |
| `scalar.rs`, `vector.rs`, `matrix.rs`, `tensor.rs` | `Scalar`, `Vector`, `Matrix`, `Tensor` | Four containers. The model mostly uses `Tensor` |
| `error.rs` | `MathError` | Kinds of error: shapes do not match, index out of range, empty container, bad argument |

There are three strict rules:

- **Numbers always lie in a row, row by row.** The matrix [[1, 2], [3, 4]] sits in memory as 1, 2, 3, 4. So the position of element (i, j) = i · number of columns + j. This simplicity makes fast kernels possible.
- **No empty containers.** Every dimension is at least 1. Trying to make an empty tensor is an error.
- **The program does not crash.** If shapes do not match, a function returns an error (`MathError`) instead of stopping the program. For example, multiplying a [2, 3] matrix by a [4, 5] one gives "inner dimension: expected 3, found 4".

### Operations

| Module | What it does |
| --- | --- |
| `broadcast.rs` | Adding numbers of different shapes (below) |
| `macros.rs` | Writes `+ − × ÷` once for every container instead of repeating them |
| `reduce.rs` | Sum, mean, variance, max/min, argmax: over a whole tensor or along one axis |
| `vmath.rs` | A fast eˣ over many numbers at once, with an error below 1 ulp (one unit of the last digit) |
| `kernels.rs` | The heart of matrix multiplication (below) |
| `simd.rs` | The phone (NEON) and PC (AVX2) versions of that kernel |
| `parallel.rs` | Splitting one product across several cores; a persistent worker pool |
| `blas.rs` | Using the inner kernel directly on lists of numbers, without tensors (for other crates) |
| `quant.rs` | Q8 and Q4 compression and dot products of compressed numbers |
| `random.rs` | Random numbers and filling the starting weights |

Tensors have many methods of their own too: changing the shape (`reshape`), swapping axes (`transpose`, `permute`), joining (`concat`, `stack`), cutting (`split`, `chunk`, `narrow`), picking rows (`select_rows`).

### Broadcasting: adding different shapes

The model often has to add a [256] vector (a bias, say) to every row of a [2048, 256] matrix. Instead of copying the vector 2048 times, `rust-math` "stretches" it over each row. The rule (as in NumPy): dimensions are compared from the right; they match if they are equal or one of them is 1. For example, [4, 1, 3] and [2, 1] → [4, 2, 3].

### The multiplication kernel: 4 × 16 tiles

Matrix multiplication takes the most time, so it got the most work (`kernels.rs`, `simd.rs`). The obvious way is three nested loops: each row, each column, each term. It is correct but slow: it reads every number from memory again and again.

The kernel computes the result in **tiles** of 4 rows × 16 columns. The 64 results stay in the processor's registers (its fastest "pockets"). One row of matrix B is read from memory once and used 4 times; one number of A is used 16 times. Pieces of B are "packed" into a convenient order in advance, so they do not push each other out of the processor's cache.

Most importantly, this kernel gives results **identical to the bit** to the plain three loops (its portable version). A test checks this on many shapes. The NEON/AVX2 version uses FMA (multiply and add in one step, with one rounding), so it may differ in the last digit, but it is always the same whatever the number of threads.

To multiply by a transposed matrix (Aᵀ, Bᵀ) it does not copy it: it reads the same data with a different "stride" (`View`: element (r, c) = data[offset + r·rs + c·cs]). Backpropagation needs this all the time.

### Threads: sharing one product

`parallel.rs` cuts a large product into bands of rows (at least 64 rows each). The worker threads are started once when the program begins; waiting for work they "spin" for 10 ms, then sleep. That is because on the phone starting a new thread costs ≈ 5 ms, more than one product of a small model takes.

Each result element is computed by exactly one thread, in one order. So the results with 1 thread and with 4 threads are identical to the bit. The default is 2 threads; with `--threads 0` the library measures for itself whether threads really help.

### Random numbers

`Rng` is the xoshiro256** algorithm. One seed gives the same sequence of numbers on every device (the phone, Intel, the NVIDIA server). The sequence is "pinned" by a test: if the algorithm changes by accident, the test fails. From it come the normal distribution (Box–Muller) and starting-weight methods such as Xavier and Kaiming. The generator's state can be saved and resumed from exactly the same place (`RngState`): continuing a stopped run to the bit depends on this.

## Inside rust-grad: the gradient machine {#inside-grad}

`rust-grad` is the layer on top of `rust-math`: 18 files, about 3 000 lines, 96 tests. It provides three things: automatic gradients (`Var`), the parts of a neural network (`nn`, `loss`), and the rules for updating weights (`optim`).

### Var: a number that remembers its history

A `Var` is a tensor plus "where it came from". Inside (`var.rs`):

| Field | Meaning |
| --- | --- |
| `value` | The tensor itself |
| `grad` | The accumulated gradient (only in trainable weights) |
| `requires_grad` | Whether this number needs a gradient (a weight: yes; the input text: no) |
| `parents` | Which numbers this one was computed from |
| `backward` | The backward rule: a function that turns the output's gradient into the inputs' gradients |

A real example from the documentation (it runs as a test): x = [1, 2] (a constant), w = [3, −1], b = 0.5 (weights), y = Σ (w·x + b)².

1. Forward: w·x = [3, −2], + b → [3.5, −1.5], squared → [12.25, 2.25], sum y = 14.5. Each step creates a node of the graph.
2. `y.backward()` walks the graph in reverse (topological order: a node only after everything that came after it is done).
3. Result: ∂y/∂w = [7, −6], ∂y/∂b = 4. b had been "stretched" over two positions, so its gradient is the sum over both: 2·3.5 + 2·(−1.5) = 4.

A few important details:

- **A backward rule never holds a `Var`**, only constants (an axis, an exponent). It receives the values as arguments. So the graph never forms a cycle and its memory is freed.
- **The graph is torn down iteratively.** The default teardown would recurse once per link and overflow the stack on long chains, so `Drop` is written as a loop.
- **`no_grad`.** Generation needs no gradients: in this mode no graph is recorded at all, saving memory and time.
- **Gradients accumulate.** `zero_grad` must be called before each training step. This property is useful for `--grad-accum` (adding up the gradients of several batches).
- **`Var::custom`.** Another crate (for example rust-llm's LoRA) can add its own operation together with its forward and backward rules.

### Operations (`ops.rs`)

Each of the 34 operations has a forward and a backward rule:

| Group | Operations |
| --- | --- |
| Arithmetic | `add`, `sub`, `mul`, `div`, `neg`, `scale`, `powf` |
| Functions | `exp`, `ln`, `tanh`, `relu`, `gelu`, `silu` |
| Products | `matmul`, `matmul_nt` |
| Sums | `sum`, `mean`, `sum_axis`, `mean_axis` |
| Shape | `reshape`, `transpose`, `split_heads`, `merge_heads` |
| Probability | `softmax`, `log_softmax`, `causal_softmax` |
| Normalisation, position | `layer_norm`, `rms_norm`, `rope` |
| Selection | `index_select`, `scatter_rows`, `pick`, `masked_fill` |
| Llama MLP | `swiglu` |

Some are **fused**: for example `causal_softmax` does scaling + mask + softmax in one operation, and `split_heads` replaces reshape and transpose with a single copy. The result is identical to the bit to the separate operations (there is a test), but it costs less memory and time. Part of the phone's speed-up came from this.

### gradcheck: every rule is checked

Writing a backward rule by hand is easy to get wrong. `gradcheck` checks it numerically: it nudges each input number by ε = 0.000001 forwards and backwards, computes (f(x + ε) − f(x − ε)) / 2ε, and compares it with the automatic gradient. The project's rule: every new operation needs a gradcheck test in f64, with an error below 0.000001.

### nn: the network's parts

| Part | What it does | In Nano |
| --- | --- | --- |
| `Linear` | x · W (+ b): turns a vector into one of another length | The Q, K, V and MLP matrices |
| `Embedding` | Token id → vector | The input table |
| `RmsNorm`, `LayerNorm` | Bring a vector's size to a standard level | RMSNorm (Llama); LayerNorm in the GPT-2 variant |
| `Rope` | Rotation by position | In attention |
| `Dropout` | During training, randomly sets numbers to 0 (against memorising) | 0 in Nano (off) |
| `Activation` | Non-linear functions such as ReLU, GELU, SiLU | SiLU (inside SwiGLU) |

Each part comes in two forms: a struct that owns its weights (the `Module` trait: `parameters()` returns all the weights) and a weightless "functional" form (`nn::functional`). The functional form is convenient for gradcheck.

### loss: measuring the error

- `cross_entropy`: −ln p (the loss of the Training section). Fused: log_softmax → pick → mean in one operation, with rows split across threads.
- `cross_entropy_ignoring`: skips some positions (the question part in SFT).
- `mse`: mean squared error (for tasks that predict numbers, not words).

### optim: updating the weights

| Rule | What it does |
| --- | --- |
| `Sgd` | The simplest: weight −= learning rate × gradient (with momentum if you like) |
| `AdamW` | Momentum + a step of its own for each weight + weight decay. Nano uses this |
| `Muon` | "Orthogonalises" the update of matrix weights, so the update is equally strong in every direction. Computed with a Newton–Schulz iteration. Embedding and norm weights stay on AdamW |
| `clip_grad_norm` | Scales the gradient down if its overall size exceeds a limit (the g number in the log) |

An optimiser's state (AdamW's two numbers, Muon's momentum) can be saved and loaded again: `train_state.bin` stores it.

### Examples

`rust-grad` has its own examples. `xor` is a tiny 2 → 8 → 1 network that learns the XOR logic (1 when exactly one of the two inputs is 1) with plain gradient descent. `bigram` is the simplest character-level language model: Embedding → Linear → cross_entropy, trained with AdamW, predicting the next letter from the previous one only. The code calls it "the smallest ancestor of GPT". Both show the whole chain without a transformer:

```
cargo run -p rust-grad --example xor
cargo run -p rust-grad --release --example bigram
```

## Inside rust-gpt: building your own model {#inside-gpt}

`rust-gpt` is the crate that assembles `rust-grad`'s parts into a complete language model: 35 files, about 7 800 lines, 125 tests. Nano was built, trained and made to speak with it. Its `rustgpt` program knows these commands: `train`, `generate`, `tokenize`, `eval`, `sft`, `chat`, `benchmark`.

### Modules

| Module | What is in it | In plain words |
| --- | --- | --- |
| `tokenizer/` | `char`, `bpe`, `byte_bpe`, `unigram`, `pretokenize`, `case`, `parallel`, `vocab` | Five ways of cutting text into tokens, and their helpers |
| `token_cache.rs` | Token cache | Text is tokenized once and the result kept on disk. The next start takes 4.5 s instead of 27 s |
| `dataset/` | `loader`, `batch`, `json`, `csv` | Reading text files (the JSON and CSV readers are hand-written) and making batches |
| `model/` | `GptConfig`, `Gpt` | The model's settings and the model itself |
| `attention/` | `CausalSelfAttention` | The attention mechanism |
| `transformer/` | `Block`, `FeedForward`, `MixtureOfExperts`, `norm` | A transformer layer, the MLP, a mixture of experts |
| `trainer.rs` | `TrainConfig`, `TrainState`, `StepLog` | The training loop: learning-rate schedule, clipping, validation |
| `checkpoint.rs` | Saving and loading | `config.json`, `vocab.json`, `weights.bin`, `train_state.bin` |
| `decoder.rs`, `inference.rs` | `Decoder`, `generate` | The fast text-generation path (with a KV cache) |
| `sampling.rs` | `Sampler` | Choosing the next token: temperature, top-k, top-p |
| `chat.rs` | Chat format | SFT data and `rustgpt chat` |
| `eval.rs` | Evaluation | The Belebele and SIB-200 tests, nats/char |
| `cli.rs` | Commands | Argument parsing (a pure function, checked by tests) |

### One config, three architectures

`GptConfig` describes the model's whole shape: number of layers, D, number of heads, context length, vocabulary size. Two fields choose the kind of model: `Architecture` (GPT-2 or Llama) and, for GPT-2, `NormPosition` (where the norm goes). Three kinds in all:

- **GPT-2 (norm first)**: LayerNorm, GELU, biases, a table of its own for positions.
- **GPT-2 (norm last)**: as in the original transformer, the norm after the addition.
- **Llama** (`--arch llama`): RMSNorm, RoPE, SwiGLU, no biases. Nano is this kind.

In one small experiment (4 layers, D 128, Kazakh text) the Llama kind reached a validation loss of 5.171 and GPT-2 5.531. That is why Nano is a Llama.

If you like, the MLP can be replaced by a **mixture of experts** (MoE: `--experts 8 --expert-top-k 2`). A small "router" sends each token to only two of 8 MLPs. Many parameters, but little computation per token.

### The model's forward pass (`Gpt::forward`)

1. Token ids → vectors from the embedding table.
2. 6 times `Block`: norm → attention → add; norm → MLP → add.
3. Final norm → `lm_head` → 4096 numbers (logits) at every position.
4. In training: `cross_entropy` → one number, the loss.

This path runs on `Var`s, so `backward` gives the gradients of all 6.9 million weights.

### The fast decoder: the model written a second time

Generating text needs no gradients, but the `Var` graph still costs time and memory. So `decoder.rs` writes the very same model **a second time** on plain lists of numbers: no graph, no new memory at each step, with a KV cache. The two paths must predict the same: a test compares them in f64 to 10⁻¹². If the model's maths changes, the decoder has to change with it, and the test does not let that rule be broken.

On the phone, generation speed is limited by reading the weights from memory: every token reads all of the model's weights once. So the decoder can keep the weights as **bf16** (2 bytes instead of 4, `--weights bf16`). The arithmetic itself stays in f32. Nano writes 1.7 times faster, and the prediction quality (nats/char) is unchanged to four digits. It helps on the laptop's processor too: the 46M-parameter model writes 1.4 times faster.

### The training loop and resuming to the bit

In one step `trainer.rs` does: take a batch → forward → backward → clip → AdamW (or Muon) → update the learning rate. Every `eval_interval` steps the loss on the validation data is measured.

Training can be stopped anywhere and continued (`--resume`). `train_state.bin` keeps everything: the optimiser's two numbers, the random-number generator's state, the step number, and a "fingerprint" of the data (`DataFingerprint`: if the data has changed, resuming stops). The project's strict rule: a run that was stopped and resumed gives weights **identical to the bit** to an uninterrupted run. `resume_test.rs` checks it.

All three programs understand this file: `rustgpt` (the processor), `rustgpt-gpu` (NVIDIA) and `rustgpt-vk` (any graphics card). A run started on the phone can be continued on the Fedora laptop's graphics card.

## Inside rust-llm: running other people's large models {#inside-llm}

`rust-llm` is the crate that runs open models trained by others (Qwen3, Llama 3, Qwen3.5, Mistral, Gemma 3): 30 files, about 14 000 lines (4 600 of them generated Unicode tables), 160 tests. Its program is `rustllm`: `bench`, `convert`, `inspect`, `tokenize`, `generate`, `chat`, `perplexity`, `eval`, `finetune`, `quantize`, `calibrate`, `mix`, `vocab`.

### From file to model

| Module | What it does |
| --- | --- |
| `safetensors.rs`, `checkpoint.rs` | Reading Hugging Face's file format (also files split into several parts) |
| `dtype.rs` | Converting bf16, f16 and f32 numbers |
| `rglm.rs` | The project's own `.rglm` format: one file, starting with the mark "RGLM", a version, a header and its checksum |
| `convert.rs` | safetensors → `.rglm`, piece by piece (even when the model does not fit in memory) |
| `qwen3.rs` | The model itself: Qwen3, Llama, Qwen3.5, the KV cache, Q8/Q4 weights |
| `tokenizer/`, `unicode/` | An exact copy of the Hugging Face tokenizer, and the Unicode 16.0 tables |
| `tokenizer/chat.rs` | Chat templates (ChatML, Llama 3, Qwen3.5) |
| `session.rs`, `generation.rs` | A chat session, text generation, penalties against repetition |
| `eval.rs` | The 141-question test |
| `finetune/` | LoRA: training an adapter |
| `mix.rs`, `calibrate.rs` | Mixed and calibrated Q4 |
| `vocab.rs` | Narrowing the output vocabulary |
| `bench.rs` | Measuring speed and memory (`rustllm bench`) |

The main rule: **every file is checked completely before use**. Sizes in the header are compared with the file's length, and every tensor's position is checked. If a file says "this is 100 GB", the program does not believe it: it reports an error before asking for any memory. On the phone a model can be larger than memory, so weights are read piece by piece. An output file is first written under a `.tmp` name and renamed only when complete: if something interrupts it, no half-written file is left.

### The tokenizer: not one bit off

A model understands only the tokens it was trained on. If one token is cut differently, the model "hears a foreign language". So `rust-llm`'s tokenizer must give results **exactly equal** to Hugging Face's. References made by independent code check this: Python `re` (the splitting rules), jinja2 (the chat template), a classic GPT-2 BPE loop. If an unknown setting appears, the program does not approximate it: it reports an error.

The chat template (the order of marks around questions and answers) must be exact too. It is recognised by the hash of its text; an unknown template is an error. The user's text never turns into special marks: if someone writes `<|im_end|>` in a message, it stays plain text.

### The model: three architectures in one file

`qwen3.rs` runs three families:

- **Qwen3**: a plain transformer (Llama-like, with an extra norm on Q and K).
- **Llama 3**: RoPE scaling for long contexts, its own tokenizer.
- **Qwen3.5**: a hybrid: part of its layers are not attention but **Gated DeltaNet**. It collects the whole past text not in an ever-growing cache but in a fixed-size "memory matrix". The drawback: that state cannot be wound back token by token. So the session returns to the last saved state and feeds the rest again.

The maths is checked against an independent reference written with numpy in f64 (`qwen3_reference.py`). The difference is 1.3·10⁻⁵ on Qwen3-0.6B and 2.3·10⁻⁵ on Llama 3.2 1B.

### The session: remembering the conversation

`ChatSession` keeps the conversation history in the KV cache. When a new question comes, it does not recompute the whole history: it compares the tokens in the cache with the new history and computes only the difference. The rule: `cached` always equals the tokens in the cache, also after an error. A session runs on the processor (`CpuEngine`) and on a graphics card (`GpuDecoder`) alike: the `Engine` trait presents both the same way.

### Measuring speed: `rustllm bench`

`rustllm bench` measures one model again and again under the same conditions: the time to read a prompt (time to first token), the time to write one token with `C` tokens in the cache, the time to choose the next token, the peak memory, and the processor's temperature and clock. 1 thread and 4 threads are measured in turn. The phone switches between two speeds (the same program wrote a token in 609 ms and in 910 ms), so the old and the new program are run in turn and compared only within one round.

Attention is split into "heads" that do not depend on each other. Now each head is computed on its own core. Each head's sums run in the same order whatever the number of cores, so the result is bit for bit the same.

To choose the next token, all 151 936 tokens used to be sorted. Now only the tokens not too far below the most likely one are sorted. The others weigh so little that adding them does not change the sum even in its last bit: the result is bit for bit the old one, but 10 times faster.

Reading the prompt (prefill) used to turn the 8- or 4-bit weights into full f32 numbers first and then run one big matrix product (GEMM). That pays off for long texts, but for a short prompt the conversion itself is expensive: reading 2 tokens was slower than writing one. Now a Q8 model reads prompts of up to 12 tokens (up to 24 on Q4) the way it writes tokens: each token is turned into 8-bit numbers, and each row of weights is read from memory once and used for all the tokens. Sums of whole numbers are exact, so the result is bit for bit the same as feeding the tokens one at a time. On the laptop (2 cores), Qwen3-1.7B Q8 reads a 2-token prompt at 17.1 tokens per second instead of 4.4, an 8-token one at 30.8 instead of 17.4. On the laptop longer prompts are faster the old way, so that path stays. On the phone the new way was faster at every length measured, so the whole prompt is read like that, 8 tokens at a time: an 8-token prompt at 13.45 tokens per second instead of 1.64, a 128-token one at 11.98 instead of 7.70.

This made "speculative decoding" possible (`--draft N`). A reply often repeats words of the question or words it wrote itself. When the last 2–3 tokens occurred earlier in the text, the program takes the N tokens that followed them there as a guess and shows the model all of them at once. At every position the model decides which token it would choose exactly as usual: a guessed token stays if it matches that choice; otherwise the model's own choice is taken and the rest of the guess is removed from the cache. So the text is bit for bit the text without guessing. On the laptop, Qwen3-1.7B Q8 rewrote a corrected text at 16.2 tokens per second instead of 8.5 (`--draft 4`), and the free answers to 41 questions came 1.22 times faster, with not one answer changed. On the phone it helps little: rewriting was 1.06–1.27 times faster, the 41 questions 1.11 times.

A smaller model can make the guess too (`--draft-model`): Qwen3-0.6B writes the next few tokens for 1.7B, and 1.7B checks them. The text does not change here either. But on the laptop it brought nothing: when rewriting, almost all of 0.6B's guesses were right, yet the speed stayed the same (8.1 tokens per second), and free answers even got slower (41 questions in 247 s instead of 208). The reason: 0.6B is only 2.6 times faster than 1.7B, because a large part of its weights is the vocabulary table, and checking several tokens is not cheap on the laptop's processor either. So on the laptop the guess from the text itself (`--draft 4`) is the one to use.

### finetune: training LoRA in Rust

For LoRA the model's forward pass is written **once more** with `Var` operations (`finetune/model.rs`). The large weights stay frozen in Q8; gradients flow only into the small adapter matrices. Every operation has a gradcheck test. An interrupted fine-tuning run also resumes to the bit (`train.json`).

## Inside rust-cuda: training on an NVIDIA card {#inside-cuda}

`rust-cuda` trains on NVIDIA cards: 23 files, about 10 000 lines (2 700 of them CUDA C kernels), 107 tests. Its program is `rustgpt-gpu train`. It uses no ready-made libraries (cuBLAS, cuDNN, NCCL): every kernel, including matrix multiplication and attention, is written by hand.

### Layers

| Module | What it does |
| --- | --- |
| `sys.rs`, `driver.rs` | The connection to NVIDIA's driver. The library is opened only at run time (`dlopen`), so the crate builds even on a computer without a card |
| `device.rs`, `buffer.rs` | Choosing a card, memory on the card (`DeviceBuffer`) |
| `kernel.rs` | Compiling CUDA C text with NVRTC while the program runs |
| `kernels/*.cu` | The kernels: GEMM (f32, bf16, FP8), attention, MoE, the other operations |
| `ops.rs` | `Ops`: safe functions that check and launch each kernel (dozens of them) |
| `model.rs` | `GpuModel`: the Llama model on the card, by hand (forward + backward) |
| `train.rs` | The training loop (the same schedule, batches and AdamW/Muon as on the processor) |
| `parallel.rs` | Several cards: a copy of the model on each, gradients added together |
| `fp8.rs` | 8-bit numbers |

### No autograd: backward by hand

`rust-grad`'s `Var` graph does not suit a card: asking for memory for every operation is too slow. So `GpuModel` writes the whole model's forward and backward passes **by hand**, with buffers fixed in advance. To catch mistakes, `model_test.rs` compares the card's results with the f64 model on the processor: the logits, the loss and the gradient of **every** weight (difference below 2·10⁻⁴).

### Number precision: f32, bf16, FP8

- **f32**: the same precision as the processor; it stays the reference.
- **bf16**: 16 bits: 8 exponent bits (as in f32), 7 mantissa bits. The card's special units (tensor cores) multiply it several times faster. Check: a model trained in bf16 is as good as one in f32 (1500 steps: val 4.83 and 4.95).
- **FP8**: 8 bits. On the L40S, multiplication was 1.5–1.85 times faster, but the gain for the whole model was only 0.5–1.5%: the models are small. So this direction was closed.

### Fused kernels and flash attention

On a card the most expensive thing is writing to and reading from memory. So many operations are fused into one kernel: as soon as a matrix product is done, before the result is written to memory, RoPE, SwiGLU or the residual addition is applied to it (`Epilogue`). **Flash attention** never writes the T × T attention matrix to memory at all: it computes it in small tiles and multiplies by V right away. Every fused kernel gives results identical to the bit to the separate operations, and a test checks it.

The result: one L40S card trains the L8 model (46 million parameters) at ≈ 270 000–295 000 tokens per second. On the Fedora processor the same model does ≈ 220 tokens per second. PyTorch's best setup does one step in 23.8 ms, `rustgpt-gpu` in 26.0 ms.

### Determinism

None of the kernels uses `atomicAdd` (an operation where many threads add into one number in no fixed order): every sum runs in a fixed order. So a run started twice on one card is identical to the bit. On two cards each copy adds the gradients in the same order too, so the copies never drift apart.

## Inside rust-vulkan: any graphics card {#inside-vulkan}

`rust-vulkan` is for non-NVIDIA cards (the Fedora laptop's Intel UHD, the phone's Adreno 512): 24 files, about 7 700 lines (1 170 of them GLSL kernels), 72 tests. It has two programs: `rustgpt-vk` (training, chat training) and `rustllm-vk` (running large models).

### How it differs from CUDA

| | rust-cuda | rust-vulkan |
| --- | --- | --- |
| Card | NVIDIA only | Any that supports Vulkan |
| Kernel language | CUDA C (compiled by NVRTC) | GLSL (compiled to SPIR-V by shaderc) |
| Memory | The card's own memory; copying needed | On a built-in card, memory shared with the processor |
| Precision | f32, bf16, FP8 | f32 |
| Model | Llama, MoE, several cards | Llama (dense), one card; generation through the graph: Qwen3, Llama, Qwen3.5, Mistral, Gemma 3 (Q8/Q4/bf16/f32) |

### Modules

| Module | What it does |
| --- | --- |
| `sys.rs`, `driver.rs` | The connection to the Vulkan and shaderc libraries (`dlopen`). The memory layout of the structures is checked against the official `vulkan_core.h` |
| `spirv.rs` | Reads a compiled kernel and finds its inputs (number of buffers, parameters). Every launch is checked against this |
| `kernels/` | `gemm`, `ops` (RMSNorm, RoPE, softmax, AdamW, …), `q8` (compressed matrix × vector), `decode` (attention), `graph` (Q4 and f32/bf16 products, Qwen3.5's DeltaNet, Gemma's GELU, …) |
| `ops.rs` | `Ops`: checked functions. Kernels are compiled "lazily": only when first needed |
| `model.rs`, `train.rs` | The Llama model and the training loop (as in rust-cuda, but simpler) |
| `decode.rs`, `llm.rs` | `GpuDecoder`, `GpuQwen3`: making Qwen3/Llama Q8 models speak on the card |
| `graph.rs` | `VkGraph`: the graph engine's Vulkan executor (`--engine graph`): runs the graph of operations rust-llm builds on the card, so a new kind of model needs no new Vulkan code |

### One command list, one token

Sending every task to the card separately is expensive: on Fedora, sending one token's matrices one by one took 75–86 ms for the sending alone, while the card's computing took only 37 ms. So a whole token's computation (≈ 24 kernels per layer) is written into one `Commands` list and sent once. The result on Fedora: Qwen3-1.7B Q8 at 14.7 tokens per second on the card, 6.5 on the processor.

### Every card has its own character

The same GLSL code may compute slightly differently on each card:

- On Intel, `a·b + c` (fma) is done with one rounding; on the Adreno 512 with two. So `Device::fused_fma()` measures the card once, and the tests pick the reference that matches that card.
- On Intel, division, square root and logarithm are off in the last digit or two, and f64 is missing altogether. So the tests state clearly, for each operation, whether it must be "identical to the bit" or "within 10⁻⁶ of f64".

On the phone the Adreno turned out slower than the processor (1.7B: 1.65 versus 4.14 tokens/s), because on the phone the card and the processor share one slow memory. On Fedora it is the other way round: the card is twice as fast as the processor. This is a real measurement showing that "a graphics card is always faster" is not always true.

## The project's path {#history}

The project started in early December 2026 with a matrix library. Two weeks later it trains and runs models on a phone, a laptop and a GPU server. The newest entry is at the top.

| Date | What was done | Result |
| --- | --- | --- |
| 2026-12-31 | Measured the speech recogniser and the new loading mode (`--load mmap`) on the laptop (Fedora, x86). The recogniser ran on 50 sentences (11.7 minutes of audio) with compressed (Q8) and uncompressed numbers, at 2 and 4 threads, interleaved | The error count equals the phone's exactly: 59–63 of 742 words. The laptop is ≈ 4.7 times faster than the phone: 11.7 minutes of audio become text in ≈ 25–37 seconds. But here compressed numbers are slower: Q8 is 1.25–1.4 times slower than uncompressed (the reverse of the phone), though it halves the memory. `--load mmap` cut the 1.7B model's loading from 7 to 5 seconds, and the program's own memory from 2 GB to 108 MB. Generation speed did not change |
| 2026-12-31 | Fully checked the code written on the phone and Colab in recent days on the laptop (Fedora, x86 processor and Intel GPU): every test, the code-quality check (clippy) and the documentation | 925 tests passed, none failed; the Vulkan tests passed 80/80 both on the laptop GPU and on its CPU stand-in (lavapipe). A newer clippy asked for one loop in the speech decoder (Opus) to be written as a plain iteration; after the change the output is bit for bit the same |
| 2026-12-31 | Added a repetition penalty to chat (`--presence-penalty`, `--repeat-penalty`): the model is less inclined to pick again a word it already used in the reply | On 100 unseen questions the repeated word triples within a reply fell from 9.4% to 1.8% (default presence 1). Too strong a penalty (repeat 1.3) also "penalised" word endings and produced odd words. Facts are as made up as before |
| 2026-12-31 | Measured a scaling law: five model sizes (0.4–19.5M parameters) on one Kazakh corpus (12.3M tokens), some repeating the text 2–16 times, with dropout and chat training, ≈ 7 hours on a Colab T4 | A bigger model that sees the text once gains little (19.5M only 0.006 better than 9.9M). Repetition pays far more: the 9.9M model at 4 epochs reached 0.990 nats/char, the best on these texts (Nano 1.251). At equal compute, training a small model repeatedly beats a bigger one. At 8 epochs it began to memorise; dropout 0.1 stopped that and gave 0.957. The chat model made from it (12.5M) beats our earlier 23M chat model on unseen dialogues: 0.804 vs 0.995 nats/char, but it knows no facts |
| 2026-12-31 | We added a limit to the search: a passage that matches the question poorly is not given to the model (`--docs-min`). We tried six values on a separate set of 48 questions with both models | It did not help. Low limits left the number of correct answers unchanged (23 for the smaller model, 45 for the strong one) and high limits lowered it: a text sharing the question's words does not always answer it, and a useful one sometimes shares few. The limit is off by default. Search itself helped on these questions too: without it the scores were 17 and 41 |
| 2026-12-31 | We asked two models the 141 questions twice: from their own knowledge, and after reading three passages found in Wikipedia. The models were not trained again | The smaller model (1.7 billion parameters) went from 51 to 86 correct answers. The strong one (4 billion) went from 127 to 132, but so small a difference may be chance. An unhelpful passage sometimes misleads a model: one gave the last month of the year from the Muslim calendar. Answering with search takes 3–4 times longer |
| 2026-12-31 | We trained the smaller model (1.7 billion parameters) on the questions and answers written by the strong model: one pass over 914 pairs. The model itself does not change; a small add-on (LoRA) is trained beside it. Training took about 1 hour 40 minutes on a rented computer's processor | It did not help. The model now predicts Kazakh text better (the error measure fell from 11.0 to 8.3) and has learnt to answer briefly, but it answered only 41 of the 141 test questions correctly instead of 51. For example, it now says the capital of France is Berlin. We stopped this direction |
| 2026-12-30 | We prepared to pass knowledge from a strong model (4 billion parameters) to a smaller one (1.7 billion). The strong model read 500 Wikipedia passages and wrote three questions with answers for each. A program removed pairs that did not rest on the passage, were unclear, or resembled our test questions | 978 of the 1509 pairs were kept. We compared a random 40 with their passages: three were inaccurate. The smaller model has not learnt from them yet, so we do not know whether this helps |
| 2026-12-30 | We tested the speech recogniser on real voice messages for the first time: two messages from Telegram and WhatsApp, 84 words. A person wrote down the correct text | 14 of the 84 words were wrong. 12 of those are Russian or English words and names; of the 67 Kazakh words only 2 were wrong. Telegram's own program fails on the same words, so this is the model's limit. Two messages are few, so the number is approximate |
| 2026-12-30 | The speech recogniser now opens Telegram and WhatsApp voice messages directly. They are compressed with a method called Opus; we wrote the part that unpacks it ourselves, so no other program is needed. High sounds the model cannot hear are not unpacked at all, which saves work | The unpacked sound equals that of the method's official program number for number. A 31-second message was unpacked in 0.08 seconds and became text in 5 seconds. The variant meant for music, and mp3, cannot be opened yet |
| 2026-12-30 | The speech recogniser's command (`rustllm asr`) now uses the compressed numbers (Q8) by default. For comparison, `--weights f32` runs it without compression | In all 50 sentences the text came out as in the previous check, both compressed and uncompressed. The command takes 194 megabytes of memory instead of 357 |
| 2026-12-30 | We compressed the numbers of the speech recogniser's main part (Q8, ≈ 9 bits instead of 32) and checked on 50 sentences whether the quality drops | It did not drop: 7.82% of the words were wrong, against 7.95% without compression (a difference of 1 word, so chance). Memory fell from 365 to 198 megabytes and the main part became ≈ 13% faster. For now it is optional and off by default |
| 2026-12-30 | The speech recogniser now works as one command: `rustllm asr` takes a WAV audio file and prints its text. The model can listen to only 30 seconds at a time, so a long recording is cut at its quietest places automatically | On a cool phone 701 seconds of audio became text in 137 seconds (5× faster than speech). In a recording of 2 minutes 20 seconds made by joining 10 sentences, 15 of 148 words were wrong; with the same sentences given separately, 13 |
| 2026-12-30 | We built that lossless way (laying the numbers out in memory in a better order) into the main part of the speech recogniser | The main part became 1.2–1.4× faster with the same result bit for bit; the texts of the 50 sentences did not change. The phone got hot from the long measuring and slowed its processor down, so the full 701 seconds will be timed again on a cool phone |
| 2026-12-30 | We measured whether storing the speech recogniser's numbers in compressed form (Q8, ≈ 9 bits instead of 32) makes it faster. This was only a speed test; nothing has been built into the model yet | The main multiplications are ≈ 2× faster: 0.83 instead of 1.63 seconds. But without any compression, just by laying the numbers out in memory in a better order, they take 1.04 seconds with exactly the same result, bit for bit. So this lossless way should come first |
| 2026-12-30 | We sped up the part of the speech recogniser that searches 4 variants side by side. It had been reading one large table of numbers from memory again for every variant; now it reads it once for all 4 | The search went from 87 to 26 seconds, and 701 seconds of audio are recognised in 178 seconds, with the same texts. On the same two files we are ≈ 10% faster than the Telegram binary, but our share of wrong words is still higher (8.0% against 6.7%) |
| 2026-12-30 | We measured which part of our speech recogniser is slow. It turned out that its main part had been running on only one of the phone's processor cores; we split it across several (4 threads) | Recognising 701 seconds of audio went from 486 to 238 seconds (searching 4 variants side by side), with the same texts. With the simple search we are about as fast as the Telegram binary (measured on two files); with 4 variants still ≈ 1.25× slower |
| 2026-12-30 | We added a filter to our speech recogniser that removes characters not on the list (in practice, the extra quotation mark) from the finished text. The search itself was not touched | When the same 50 sentences were recognised again, extra final quotation marks fell from 29 to 0 and texts identical to the Telegram binary rose from 12 to 33. The share of wrong words is still 8.0% |
| 2026-12-30 | We checked why our speech recogniser puts an extra quotation mark at the end of texts. The model's settings file lists the characters allowed in Kazakh, and this quotation mark is not among them. We tried forbidding it during the search, and removing it from the finished text | Telegram's binary wrote no character outside the list in any of 120 texts. With the mark removed from the finished text, 33 of 50 texts are identical to the binary's instead of 12. The share of wrong words does not change (8.0%): this is not the cause of the remaining gap to the binary |
| 2026-12-30 | We moved the second half of the speech recogniser (the part that writes text from the sound numbers) to pure Rust too. A WAV file now becomes text entirely in our own program. The text is searched for in two ways: taking the most likely piece at every step (greedy), and following 4 variants side by side (beam 4) | In 50 of 50 sentences the text is exactly the same as the Python version's, both ways. Words wrong: greedy 8.5%, beam 4 8.0%; Telegram's binary 8.0% and 6.7%. The phone recognised 701 seconds of audio in 491 seconds with beam 4 (≈ 1.4× faster than real time), still ≈ 3× slower than Telegram's binary: speed is the next stage |
| 2026-12-29 | We moved the first half of the speech recogniser (the part that turns sound into rows of numbers, the encoder) from Python to pure Rust, and compared the output of every inner part with the Python version | All 150 parts match: the largest difference is 4 parts in a million. The second half, which writes the text, is not moved yet. On 20 separate sentences the Python version gets 8.1% of the words wrong, Telegram's binary 7.5% |
| 2026-12-29 | We narrowed the speech recognition gap. The model now sees the whole recording at once (before, it saw it piece by piece), and from 460 variants of the part that predicts the text we chose the one closest to the text of Telegram's binary. Then we measured how much coarse rounding of the weights (4 bits) changes the text | On 50 dev sentences the share of wrong words fell from 13.6% to 8.5%, and to 8.0% with a wider search (beam 4); the binary has 8.0% and 6.7%. Our text differs from the binary's by 5.2%; coarse rounding alone changes 7.7%, but the binary's rounding is probably finer. We also switched off the model's four parts one at a time: nothing shows that the error sits in one of them, so the cause of the remaining difference is still unknown |
| 2026-12-29 | We looked for the part of the speech recogniser that causes the gap. First we checked that the numbers in Telegram's binary file equal our model's. Then each part of the model was made "a bit stronger / weaker": in a properly trained model that must not improve the likelihood. We also switched one part off inside the binary's file and compared with ours | Same model. The most suspect part is a branch of the text-predicting part (decoder): switching it off makes us better (13.6% → 10.9% words wrong) and the binary worse. Moving the branch (after the embedding) shrank the suspect signals. Sound processing (fbank) is not the cause. Target (≤ 8.7%) not reached: best 10.2% |
| 2026-12-29 | We looked for why our own speech recognition (TinyASR's weights, our code) is worse than Telegram's binary. Both ran on the same 50 dev sentences, and we checked whether our model rates its own wrong text as "more likely" than the correct one. Then we tried the decoding rules (word durations, a wider search: beam) and changed 16 of the model's constants one at a time | Word error rate (WER): binary 6.7%, ours 13.6%, with the wider search 13.9%. In all 14 sentences the binary got right, our model rates its own wrong text higher: the fault is in the model's formula, not the search. The duration rule was confirmed; none of the constants tested closed the gap |
| 2026-12-28 | We started speech recognition with our own code (the new `rust-asr` part). First step: turning sound into the model's input: reading WAV files, converting them to 16 kHz, and splitting the sound every 10 ms into the energy of 80 frequency bands (fbank; the model's "eyes"). We do not read TinyASR's code (its licence is different): the model's structure is rebuilt from its weights and open research | Our fbank agrees with a well-known audio library (torchaudio) to 0.0001 and fully with an independent exact computation. The phone processes 15 seconds of audio in under 0.1 s |
| 2026-12-28 | We tried speech-to-text (ASR). Telegram's TinyASR model (the Kazakh-Kyrgyz pack, 42 MB, a Rust library) was built on the phone and checked on 20 Kazakh sentences of the FLEURS set. This is not our code: the next step is running such a model in our own engine; its plan and the licence question are in SPEC §5j | Phone, 4 threads: 7.5% of 358 words wrong (WER), 2.0% by letter; 344 s of audio recognised in 75 s (≈ 4.6× faster than real time). Half the errors are numbers and foreign names |
| 2026-12-28 | A new way to load a model: `--load mmap`. Before, the program copied the whole model file into its own memory. Now the file is mapped into memory: the weights are read from the file's own pages, with no copy. When memory runs short, the system drops those pages instead of writing them to swap, and reads them from the file again when needed. This needed `unsafe` code for the first time (the user allowed it, limited to one file). The result is bit for bit the same | Phone, Qwen3-1.7B: loading 7.8 → 5.5 s, the program's own memory 1.7 GB → 88 MB, writing speed unchanged (≈ 5.7 tokens/s). Qwen3.5-4B: loading 24.3 → 14.5 s, own memory 3.4 GB → 0.18 GB, 2.7 tokens/s, same text. Not yet measured when memory is very short |
| 2026-12-28 | The `eval` command that measures a model's quality (nats/char on unseen text, the Belebele and SIB-200 tests) used to run only on the processor. Now it runs on an NVIDIA graphics card too: `rustgpt-gpu eval`. The model scores the questions in groups, in one pass; the report looks the same as on the processor | Colab T4: the card's probabilities match the processor's to 0.0001, and nats/char is the same (2 tests pass). Speed on a real model is not measured yet |
| 2026-12-27 | The latest graphics-chip changes made on the phone were checked on the laptop's built-in graphics chip (Intel): every test passes. The measurement showed one problem: the Q4 kernel tuned for the phone (4 rows per group) made writing slower on the laptop, because on small matrices too few of the chip's work groups get work. Now the number of rows is chosen per chip: 2 on Intel, 4 on the phone. The result is bit for bit the same as before | Laptop, Qwen3-1.7B Q4: writing 22.8 → 25.6 tokens/s (24.5 before the phone change); Qwen3.5-4B Q4 10.2 → 10.6; Q8 and prompt reading almost unchanged |
| 2026-12-27 | The last table, the one that picks the word (151 936 rows), was read more slowly than the other matrices on the phone's graphics chip. The reason was the layout of the weights in memory: neighbouring pieces that one group of the chip reads lay about 2.4 MB apart, so every read landed on a new page of memory. Now a large matrix is split into 16 MB pieces, which shortens that distance. The result is bit for bit the same as before | Phone, Qwen3-1.7B: last table 146 → 98 ms; writing speed Q4 1.78 → 1.98, Q8 1.63 → 1.78 tokens/s |
| 2026-12-27 | On the phone's graphics chip the 4-bit (Q4) model ran slower than the 8-bit (Q8) one, although its weights are half the size. Measuring showed that 80% of the time goes into multiplying the 4-bit matrices by a vector. First we tried making the arithmetic lighter: multiplying fractions instead of integers, laying the weights out differently in memory, even skipping the instruction that turns an integer into a fraction. None of it helped. Then, as a check, we measured a version that does not unpack the numbers at all (its answer is wrong): it was slow too. So the bottleneck was not the arithmetic but the instructions that read memory: each piece of the vector was read again for every row of the matrix. Now it is read once and used for four rows at a time. The result is bit for bit the same as before | Phone, Qwen3-1.7B, writing speed: Q4 1.10 → 1.75 tokens/s; Q8 unchanged at 1.56. Q4 is now faster than Q8. A quarter of a Q4 token now goes to the last table, the one that picks the word: that is the next thing to improve |
| 2026-12-27 | The last week's Vulkan changes were checked for the first time on the phone's graphics chip (Adreno 512): all 80 tests passed. But a real model showed a new bug: when the question (prompt) was 25 tokens or longer, the program hung forever without an answer. We tracked it down: the graphics chip signals "done", but part of the work turns out not to have been done. The driver apparently stops a list of jobs that runs too long (over ≈ 2 seconds). Two fixes went in: while reading a long question, the list of jobs goes to the chip more often, in short pieces; and if the chip drops part of the work, the program gives a clear error instead of waiting forever (checked: the case that used to hang forever now gives an error after 41 seconds) | Phone, Qwen3-1.7B Q8, speed of reading the question: token by token 2.1 → several tokens together 2.7 tokens/s (1.3×; on the laptop's graphics this was ≈ 10×, but the phone's chip lacks the fast 8-bit multiply instruction). Writing speed unchanged (≈ 1.6 tokens/s) |
| 2026-12-26 | Mixture-of-experts models (Qwen3-MoE, Mixtral) now also run on the laptop's integrated graphics (Vulkan). The method is the CUDA one: the card computes the router's scores, the processor reads them and picks the experts for each token, then the card processes each expert's tokens together. Two small new kernels were written (gathering rows and adding them with their weights); the matrix products use the existing kernels | On Mesa's emulator that runs on the CPU (lavapipe) the card matches the processor within 0.000002. On the Intel UHD the first steps are equal bit for bit, but sometimes a number is quantised differently at a rounding boundary (the card's division is not exact) and a token goes to another expert: the later logits move by up to 0.07. We checked this is not a bug: two of three sequences stay within 0.000001 to the end. Reading a long prompt at once equals reading it token by token, bit for bit. Real MoE models do not fit the laptop: checked on tiny models only |
| 2026-12-26 | Mixture-of-experts (MoE) models joined the graph: Alibaba's Qwen3-MoE and Mistral AI's Mixtral. Instead of one large MLP per layer, such a model has many small "experts", and a "router" picks only a few of them for each token (for example 8 of 128). So the model is large, but each token uses only a small part of it. The choice follows Hugging Face exactly: probabilities, the k largest, the lower-numbered expert on a tie, outputs added in a fixed order. On the graphics card the processor reads the router's scores and makes the choice itself; then each expert processes all the tokens sent to it together. MoE does not run on the laptop's graphics (Vulkan) yet | On tiny random Qwen3-MoE and Mixtral models the independent reference matches transformers within 0.000002 and the graph matches the reference within 0.00005. On a Colab T4 the graphics card gives the processor's results (difference 0.0000003), and reading a long prompt at once equals reading it token by token, bit for bit. The real Qwen3-30B-A3B (≈ 17 GB as Q4) does not fit the T4's 15 GB, and the larger L4 card was not available: not yet checked on a real model |
| 2026-12-26 | A new model family: Microsoft's Phi-3 (3.8 billion parameters, MIT licence). Its structure is close to Llama, but some matrices are stored fused together; we split them when loading, so the existing graph engine runs it unchanged. The tokenizer needed a new rule: Phi-3's control tokens such as "<|user|>" and "<|end|>" "swallow" the newline that follows them, and unless we repeat that exactly as Hugging Face does, the model would see different text. Checks: on a tiny model against transformers, on the real model against an independent reference (difference 0.00004); the tokenizer equals Hugging Face's. The model ran on a T4 graphics card on Colab | Colab T4: Q4 (2.5 GB) writes **73** tokens per second, Q8 (4.3 GB) **50**; "What is the capital of France?" → "The capital of France is Paris." Of 141 Kazakh questions only **10** are right (sums 9/19): it writes Kazakh but does not know the facts. For comparison: Mistral 25, Gemma 3 4B 87, Qwen3.5-4B-Kazakh 127 |
| 2026-12-26 | The processor's share in feeding the graphics card got smaller. Measuring showed that for each token the processor spends about 2 ms writing the list of 676 jobs, while the card sits idle. Writing the list faster did not help: most of that time is spent inside the graphics driver. So now the processor hands the start of the list to the card at once and writes the rest while the card works on it. While the card is working, the processor may not touch the card's memory: it gets a clear error, and a test checks this. The result is bit for bit the same as before | Intel UHD, Qwen3-1.7B Q8, writing speed per second: 18.7 → **19.2** tokens (+2.5%), at 1024 tokens 16.3 → **16.8**; the default engine 19.0 → **19.5**. Qwen3.5-4B unchanged. Old and new version measured interleaved, twice |
| 2026-12-26 | An experiment: I gave the graphics card the q, k and v matrices (and gate, up) as one job, expecting the narrow k and v matrices to keep the card fully busy. The result was the same, even slightly slower. The reason: after the previous fix these three jobs already run side by side. The code was removed. The gain came from the test: its models were so narrow that two of a row's four parts stayed empty, so it missed an error in the order of a sum. The test model is wider now and catches such an error | Intel UHD, Qwen3-1.7B Q8, writing speed: before 18.8 → fused 18.5 tokens/s (both variants measured, within noise). No change adopted |
| 2026-12-26 | A tool now measures where the laptop graphics card's time goes while it writes a reply: after every job the card writes a timestamp from its own clock. The result: 92% of the time goes to reading and multiplying the weights; a token has 676 jobs, and the smallest costs about 3 microseconds. Before, the card waited before every job for the previous one to finish completely, even when they did not depend on each other (for example, the q, k and v matrices read the same input and each write their own place). Now a wait is put only where there is a real dependency: we tell this from the marks that say which data each kernel only reads and which it only writes. Also, normalising a single row used only 32 of the card's "workers"; now it uses 256 (45 → 9 microseconds). Removing the waits does not change the result. Normalising now adds the numbers in a different order, so the result differs from before only at the level of the last rounding: the tests against the processor pass with the old precision | Intel UHD, Qwen3-1.7B Q8, writing speed per second: short conversation 16.1 → **18.7** tokens (+16%), at 2048 tokens 12.9 → **14.3**; the default engine 16.5 → **19.1**. Reading the question 188 → 200. Qwen3.5-4B: 10.0 → 10.3. Training speed unchanged. Old and new version measured interleaved, twice |
| 2026-12-26 | The model's "memory" (the KV cache) can now be kept at half the size (an option, off by default). The keys and values of every earlier word are written with 16 bits (bf16) instead of 32 and widened back exactly when read. The result matches the same mode on the processor. It is not bit for bit the same as before: some replies come out differently, but the quality does not change. At first the speed did not rise. Switching the kernels off one at a time showed that reading keys got faster but reading values got slower, because every value had to be read on its own. Now one read serves two values. On the command line: `--engine graph --kv-cache bf16` (generate, chat, eval, bench). `generate`, `chat` and `eval` got this flag on the processor too | Intel UHD, Qwen3-1.7B Q8: cache per position 229 → **115 KB** (470 → 235 MB at 2048 tokens), writing speed at 2048 tokens 12.9 → **13.4** tokens/s (+4%). 41 Kazakh questions: 18 → 19 correct, 14 replies worded differently. f32 and bf16 measured interleaved, twice |
| 2026-12-26 | Reading the question on the laptop's graphics card got faster again. When the model's weights are multiplied by several tokens, each of the card's 64 "workers" in a group used to read the tokens' values from memory itself. Now the whole group loads them once, together, into the card's fast internal memory (shared memory), and the workers take them from there. Along the way an important fact turned up: when this internal memory exceeds about 8 KB per group, fewer groups fit on the card at once and the speed drops sharply. So the tokens and the final sums take turns in one array (they are never needed at the same time). The result is bit for bit the same. The original test turned out not to cover this change fully: its models are so narrow that the data fits in one piece. So a wider test model was added, and it caught a deliberately planted error at once | Intel UHD, reading a 128-token question per second: Qwen3-1.7B Q8 155 → **189**, Q4 183 → **245**, Qwen3.5-4B-Kazakh Q4 61 → **84** (1.37×). The reply to a ≈ 1000-token question did not change. Old and new version measured interleaved, twice |
| 2026-12-26 | Writing the reply itself got faster in long conversations. For every new word the model looks at all the words before it (attention), so it slowed down as the conversation grew: at 2048 tokens the speed fell by almost half. I used the two tricks that helped with the prompt here too: the partial sums run in groups of four numbers (vec4), and two heads that share one "key-value head" read the earlier word's data from memory once. I found which part was slow by switching each kernel off in turn and timing. Now we have reached the limit: every new word needs the model's whole "memory" (the KV cache, ≈ 470 MB at 2048 tokens) read once, and the laptop's memory speed allows only that much. The result is bit for bit the same: the test passes, failed when I deliberately broke a sum's order, and the reply after a 1045-token question did not change | Intel UHD, Qwen3-1.7B Q8, writing speed per second: at 512 tokens of context 13.3 → **15.7**, 1024 tokens 11.0 → **14.8**, 2048 tokens 8.2 → **13.3** tokens (1.6×); unchanged in a short conversation (16.7). Qwen3.5-4B-Kazakh Q4: 1024 tokens 8.7 → **9.6**. Old and new version measured interleaved, twice |
| 2026-12-26 | Reading long questions got faster. The model compares every new word with all the words before it (attention), so this part costs more the longer the question: with a 1024-token question it took about half the time. Before, the graphics card read an earlier word's data from memory again for every comparison; now each piece read is used for several new words at once. The biggest gain came from elsewhere: the kernel kept its partial sums in a list, and the Intel card's compiler could not fit that list into registers, so it moved it to slow memory. Keeping the sums in groups of four numbers (vec4) alone raised the speed from 94 to 116 tokens/s. Every number is added in the old order, so the result is bit for bit the same: the test passes and failed when I deliberately broke the order of a sum | Intel UHD, Qwen3-1.7B Q8, question reading per second: 512 tokens 89 → **147**, 1024 tokens 60 → **134**, 2048 tokens 35 → **113** (3.2×). Qwen3.5-4B-Kazakh Q4: 1024 tokens 46 → **60** (only 8 of its layers are attention; the other 24 work differently). The reply to a ≈ 400-token question did not change |
| 2026-12-26 | The laptop's graphics card now uses its 8-bit multiply instruction when it reads the question (int8 dot product: one instruction multiplies four pairs of 8-bit numbers and adds them up). That needed an extra Vulkan feature (an extension) to be switched on; the card reports it as "accelerated". Before, every 8-bit number was first turned into a fractional number and then multiplied. In 4-bit weights each value is stored as 0..15 and its real value is 8 less, so I multiply by the 0..15 value and at the end subtract 8 × (the sum of the x values). The result is the same whole number, so the answers are bit for bit unchanged: the test passes in both modes and failed when I deliberately broke the correction. I measured 2, 4, 8 and 16 tokens per kernel: now 8 is fastest. The phone's Adreno card lacks this extension and keeps the old path | Intel UHD, reading a 128-token question per second: Qwen3-1.7B Q8 51 → **133** tokens (2.6×), Q4 55 → **152** (2.8×), Qwen3.5-4B-Kazakh Q4 22 → **60** (2.7×). With 512 tokens, 1.7B Q8 43 → 88. Writing speed unchanged. The 1.7B reply text is the same with and without the instruction. Old and new path measured interleaved, twice |
| 2026-12-26 | The laptop's built-in graphics card (Vulkan) now reads the question (the prompt) in pieces of 32 tokens instead of one by one. Before, all the model's weights were read from memory again for every token; now a weight read once is used for several tokens at a time. Each token's arithmetic runs in the old order, so the result is bit for bit the same as token by token: checked on five model families and four storage formats, and when I deliberately changed the order of one sum in the kernel the test failed at once. The first version gave no speed-up (14 tokens per second): the kernel read the tokens' values from memory again for every row. I rebuilt it so that every number read is used for 4 rows and every unpacked weight for 4 tokens. I measured 2, 4, 8 and 16 tokens per kernel: 4 was fastest (with 16 the card ran out of registers and slowed to 8 tokens/s). Going further needs the card's 8-bit multiply instruction, which means turning on an extra Vulkan feature; that is not done yet | Intel UHD, prompt reading per second: Qwen3-1.7B (Q8) 18.5 → **51** tokens (2.7×; a 512-token prompt 16.6 → 42.9), Qwen3.5-4B-Kazakh (Q4) 11.8 → **21.6** tokens (1.85×). Writing speed unchanged (1.7B ≈ 16, 4B ≈ 9.8 tokens/s). Old and new version measured interleaved, twice |
| 2026-12-26 | The graph engine on the graphics card (E6) was checked on the phone's Adreno 512. One test failed at first: on a Llama Q4 model the card and the processor drifted ≈ 1% apart from step 9 on. On inspection this is not a bug: in a 4-bit model each layer's input is rounded to 8 bits, and since Adreno's division is slightly inexact, one number on a rounding boundary moves to its neighbour. That number is written into the model's "memory" (the KV cache) and shifts every later step by ≈ 1%. The test allowed at most a tenth of the steps to drift, but one flip spreads to all the steps after it. The test now checks each model on three different texts and requires at least one to stay exact from start to end: a real bug would break all three | All graphics-card tests pass on the phone (73). bf16 and f32 files drifted in none of 30 runs; in 4-bit files a flip comes at a random step (it happened once on the processor-based Vulkan too). The real Qwen3-1.7B (Q8) writes the same text through the graph and the old decoder on the phone's card, at the same speed: ≈ 1.65 tokens per second (≈ 5–6 on the phone's processor). The 4-bit (Q4) file is even slower on the card, 1.13 tokens/s: that kernel still needs work for Adreno. Qwen3.5-4B does not fit the phone card's memory |
| 2026-12-26 | The "engine that fits any model" now runs on the laptop's built-in graphics card too (E6, Vulkan). Before, only Qwen3 and Llama in their 8-bit (Q8) form ran on the card. Now the graph of operations that rust-llm builds is executed on the card, so Qwen3.5 (the strongest Kazakh model), Mistral, Gemma 3 and 4-bit (Q4), bf16 and f32 files run too. That took 11 new kernels for the card. On today's Qwen3/Llama models the graph gives the old decoder's results bit for bit; the others match the graph on the processor to rounding (checked on the Intel card and on Mesa's processor-based Vulkan) | Qwen3.5-4B-Kazakh (Q4) writes **9.7** tokens per second on the card, 4.4 on the processor (2.2 times faster), using 2.7 GB of memory. It answered 126 of the 141 Kazakh questions correctly (126 on the processor too) in 14 minutes. On Qwen3-1.7B the graph is only 2–3% slower than the old decoder (16.5 → 16.1 tokens/s). The question (prompt) is still read token by token; not tested on the phone |
| 2026-12-25 | The GPU now reads a prompt in chunks of 128 tokens instead of one token at a time. Before, every token re-read all the model's weights from memory; now each weight read serves 16 tokens. Every token's arithmetic keeps its old order, so the results are equal bit for bit, checked on every model type. Along the way five ways of doing the products (including the T4's int8 tensor cores) were measured: the best stayed, the others were no faster | T4, Qwen3-1.7B: a 128-token prompt is read at **1243** tokens per second instead of 106 (11.7×), a 2048-token one at 603 instead of 78; Gemma 3 4B at 726 tokens/s. The 141 questions get the same answers letter for letter, 112 s → 86 s (short questions: writing the answer dominates). Writing speed is unchanged |
| 2026-12-25 | A second new family joined the graph: Google's Gemma 3. It differs from Llama in several places: it multiplies the embedding by the square root of the model width, has four normalisations per layer (after attention, and before and after the MLP), and uses GELU instead of SiLU. Most interesting: five layers out of six look only at the last 512 tokens (1024 in the 4B) and count positions with a different "frequency" (RoPE base), while every sixth layer sees the whole text. So the graph learned to give each layer its own RoPE table. Gemma's tokenizer has 6406 "vocabulary" tokens such as HTML tags; we now encode them exactly as HF does. Its chat template has a separate licence, so it is not in the repository: the program recognises it by its hash | On a tiny random Gemma 3 the graph agreed with an independent f64 reference within 0.00005, and the reference itself was checked against transformers (removing the window or the second RoPE base moves it by 1.2–4.1). On the real gemma-3-1b-it, over a 703-token conversation, the gap is 0.00007 (logits reach 46) and the next 6 tokens are equal. On the laptop's processor the 1B model answered "The capital of France is Paris." and "Астана." (9–13 tokens per second). On Colab's T4, of 141 Kazakh questions: 1B 25, 4B Q4 **87**, 4B Q8 79 (Qwen3-1.7B 51, Qwen3.5-4B-Kazakh 127). 4B Q4 writes ≈ 59 tokens per second. Gemma 4B knows some Kazakh but calls the capital by its old name, "Nur-Sultan". Next: Phi-3 |
| 2026-12-25 | The fourth stage of the graph engine began (E4): new model families. The first is Mistral. It is very close to Llama, with one difference: in some versions each token "looks" only at the last few thousand tokens (a sliding window). The graph's attention operation got this window, on the processor and on the card. Mistral's tokenizer also turned out different: the word-boundary mark `▁` goes only at the start of the whole text. I wrote that and Mistral's chat format (`[INST] … [/INST]`). Mistral now runs on the graph even without `--engine graph` | On a tiny random Mistral the graph agreed with an independent f64 reference within 0.00005, and the reference itself was checked against transformers (with the window switched off the gap grows to 5.7). The real TinyMistral-248M (window of 32 tokens): gap 0.000006, the next 6 tokens exactly equal. The tokenizer and the chat format equal HF's own library. On Colab's T4, Mistral-7B-Instruct-v0.3 answered "The capital of France is Paris." correctly. Speed: Q4 ≈ 44 tokens per second, Q8 ≈ 28. In Kazakh it answered only 25 of 141 questions (Qwen3-1.7B 51, Qwen3.5-4B-Kazakh 127): Mistral was not trained on Kazakh. Next: Gemma 3 |
| 2026-12-25 | The third stage of the graph engine (E3): our best Kazakh model, Qwen3.5-4B-Kazakh, is now in the graph, so it runs on the processor and on an NVIDIA card. This model is built differently: most of its layers are "DeltaNet" (they update their own memory after every token), the rest "gated" attention. Five new operations went into the graph and their kernels onto the card. The card now also handles uncompressed (f32, bf16) weights | On the processor the graph equals the old Qwen3.5 code bit for bit. On Colab's T4 card Qwen3.5-4B-Kazakh answered 127 of 141 questions right: exactly the 127 of the laptop's processor. It writes ≈ 57 tokens per second, against 4.8 on the laptop's processor (≈ 12 times faster). This model did not fit the phone's memory; now it can be used on a graphics card |
| 2026-12-25 | The second stage of the graph engine (E2): a model graph now runs on an NVIDIA card too (`rustllm-gpu --engine graph`). Before, Qwen3 on the card was separately written code; now the card executes the same graph as the processor, every operation one kernel of the card. So adding a new model family no longer means rewriting the whole model for the card: only kernels for new operations are needed | On Colab's T4 the graph gave results equal bit for bit to the old card code (Q8 and Q4, Qwen3 and Llama, with a limited vocabulary). Qwen3-1.7B gave character-for-character the same answers to 41 questions both ways (19 right), at the same speed: ≈ 92 tokens per second. Next stage: the Qwen3.5 graph (E3) |
| 2026-12-25 | The first stage (E1) of an "engine for any model". Until now every model type was written by hand separately for every device (processor, NVIDIA, Vulkan). Now a model is built once as a "graph of operations": "embedding → normalisation → multiplication → rotation (RoPE) → attention → …", and the graph can run on any device. In this stage the graph runs on the processor and builds Qwen3 and Llama models. It is started with `rustllm --engine graph`. The plan is in SPEC §5i: NVIDIA (E2), Qwen3.5 (E3), new model families (E4) | The results through the graph equal the old path bit for bit: in all four weight types, on the phone and on Colab's x86 processor. Qwen3-1.7B gave character-for-character the same answers to 41 questions through the graph and the old way (19 right). For now it is slightly slower: writing the answer by 3%, a 256-token prompt by 11% (every operation gets fresh memory) — to be fixed later |
| 2026-12-25 | Prompt processing of the Qwen3.5 model (our best Kazakh model) was sped up. More than half of this model's layers are "DeltaNet" layers: they update their own memory after every token, and this update used to run in one thread. That memory consists of 32 independent parts, which are now updated side by side on several processor cores. The result is the same bit for bit. The model does not fit the phone's memory, so it was measured on a Colab processor machine (8 cores) | First I measured on the phone: this update took 17% of the prompt time. On Colab a 64-token prompt got ≈ 10% faster, while for a 256-token prompt and for writing the answer the change stayed within measurement noise. A deeper change that moves the computation into a different form was not made: it changes the result's bits and could give at most 17% on a processor |
| 2026-12-25 | A version of rustllm for NVIDIA graphics cards was made: `rustllm-gpu` (rust-cuda v0.23.0). The model file is loaded onto the card tensor by tensor and every token is computed there, while the tokenizer, chat, evaluation, Wikipedia search and the calculator are the old rustllm's own. The products on the card are written to give exactly the CPU's bits. Then today's search was checked with the model on 41 questions on Colab's T4 card | In the tests the card's results differed from the CPU's by at most 0.00003%. Qwen3-1.7B (Q8) writes ≈ 92 tokens per second on the T4 (≈ 5 on the phone). 41 questions: without search 19 right, with search but no title bonus 22, with the title bonus **26**. One run took 7 minutes (≈ 100 minutes on the phone). Saving the model from Colab to the ps.kz storage was too slow (12–41 KB per second, 2.3 GB ≈ 16 hours), so it was stopped: rebuilding the model on the VM takes only 3 minutes |
| 2026-12-25 | The search now favours the article a question names. For example, "What is the capital of France?" (in Kazakh «Францияның астанасы…») names the article «Франция»: the question's word «Францияның» begins with the article's title. Such an article's passages get extra points. For this, the search index now records each article's title and where its passages are. The first version compared only the first 5 letters of words, and then «қалай» ("how") "named" the article «Қалайы» (tin) and «астанасы» ("its capital") the article «Астана». So title words are compared whole. The size of the bonus was chosen on the second set of 48 questions; the test set was only used to check | Passage with the answer among the top three: on the test set 78 → 81 of 141 questions, on the second set 21 → 27 of 48. France, Italy, Germany, Balkhash and the word «Ана» are found now. What remains: «астанасы» still names the article «Астана» (the Egypt question got worse), and generic titles such as «Қала» (city) and «Валюта» (currency) get in the way. Not yet checked with a model |
| 2026-12-25 | The facts in the tables beside Wikipedia articles (infoboxes) were added to the text: one line such as "Capital: Paris. Language: French. …" at the start of the article. 54 thousand of the 129 thousand articles have such a table. Picture, map and coordinate fields were left out. The old corpus is unchanged: the new version went to a separate folder. A search index was built from it, and the check was whether the answer is in the three passages found for a question | No gain: on the 141-question test set the answer was found for 78 questions before and 74 now; on the second set of 48 questions 21 → 23. The fact is now in the corpus, but the search does not put it on top. For "What is the capital of France?" the words "which", "city" and "capital" occur in thousands of articles, and "Franc" also matches "French". Next idea: favour the passages of the article whose name the question mentions |
| 2026-12-25 | The model got a calculator (tool calling). Qwen3 models are trained to call tools themselves: a description of the tool goes in front of the question, the model writes a call in a special marked form ("calculator, expression: 1234 * 5678"), the program evaluates the expression and sends the result back, and the model continues its answer. The calculator is written in Rust and computes exactly with fractions (0.1 + 0.2 is exactly 0.3, 1/3 stays a fraction). For testing, 32 Kazakh arithmetic questions were written (multiplication, division, percentages, fractions, powers, roots, word problems) | Qwen3-1.7B on the phone, without thinking: without the calculator 13 of 32 right. With the calculator and a Kazakh instruction "use the calculator", 17 right: the model called the tool for only 7 of the 32 questions. With the same instruction in English it called it for 31 questions and got **26 right**. The remaining errors: the model writes the wrong expression ("divide 98 304 by 96" → 98304 − 96) or copies the result into the answer wrongly. So the English instruction became the default with the calculator. One measurement |
| 2026-12-25 | Colab Pro was bought: besides the T4 there is now the L4 GPU (bf16 and FP8 run there). Colab time is paid (CU), so `scripts/t4.sh` now saves it. (1) The build output (`target/release`) is kept in ps.kz's cloud storage. A new machine downloads it and rebuilds only the files that changed. (2) The folder of a training run in the background is written to that storage every 15 minutes and at the end. If the machine is lost, a new one continues the run from that copy. The storage keys stay on the phone: the machine gets only a time-limited link for one file (a presigned URL). Even if it leaked, it would not work for any other file | Checked on a Colab CPU machine. Building the whole project took 2 min 20 s; on a new machine from the cache 0.06 s (cache 17 MB, download 3–4 s). When one file changed, only that part was rebuilt (29 s). A small training run was copied every minute (3 MB, 3 s). After its folder on the machine was deleted, the run came back from storage and continued from step 16000 with the same loss. The link did not work for another file, after it expired, or for another action (writing through a read link) |
| 2026-12-24 | The training corpora were checked for the test texts of Belebele and SIB-200, two known tests used to score models (reading comprehension and topic detection). A model that saw a test text in training gets a falsely good score. The check used `rustgpt clean`: it looked for documents that share a run of 13 (then 8) words with a test text | Not a single match in the chat corpus (59 816 conversations), kk-25m's base corpus (50 772 documents) or the v3 Wikipedia corpus (88 545 articles). To see that the check itself works, one test passage was planted in a corpus on purpose: it was found |
| 2026-12-24 | The benefit of replay was measured. The 23M base model (kk-25m) was taught to chat four times: twice without replay, twice with a quarter of each batch being ordinary text (each version with 2 different random starts). For this, chat training (`sft`) was added to the GPU training program (`rustgpt-gpu`): tokens that are not part of a reply do not count in the loss. The four runs took 1 hour 52 minutes on Colab's free T4 GPU (on the laptop's iGPU a single run takes ≈ 2.2 hours). The models were checked on texts they had never seen | Replay almost removed the forgetting. Error on new Wikipedia articles (nats/char): base 1.245, without replay 1.534, with replay 1.266; on web text 1.131 → 1.320 and 1.136. So without replay the error rose by 0.29, with replay by only 0.02. The price is small: the error on chat replies rose from 0.973 to 0.995, and the "own question vs other question" gap fell from 0.41 to 0.37 nats/token. The two random starts gave almost the same numbers (differences below 0.005), so this is not noise |
| 2026-12-24 | Retrieval (RAG) was written: the model gets text passages found in Wikipedia together with the question (`rustllm index`, `search`, `chat --docs`). The 129 thousand articles of the Kazakh Wikipedia were cut into 539 thousand short passages, and an index records which passages each word occurs in (557 MB, one minute on the phone). For a question, passages are scored with the BM25 formula: a short passage that contains the question's rare words often scores high. The best 3 passages go in front of the question. To ignore Kazakh endings, only the first 5 letters of each word are compared | On the phone Qwen3-1.7B answered 15 of 41 questions right, and 20 with the passages (Abai's Path, the tenge, Baiterek, the Pacific Ocean were fixed). But it knew the capital of France before, and now trusted a wrong passage and said "Strasbourg". Because the prompt got longer, the evaluation took 100 minutes instead of 8. The search found a passage with the answer for only about half of 189 questions. The cause is the corpus: facts such as a country's capital sit in the table beside the article (the infobox), and that table was removed when the text was extracted. Giving the article title more weight or changing the word length did not help |
| 2026-12-24 | A data-cleaning command, `rustgpt clean`, was written. It does three things. (1) It finds texts that are nearly the same: each text gets a short "fingerprint" (128 numbers), and the share of equal numbers in two fingerprints comes out equal to the share of 5-word phrases the texts have in common (the MinHash method). Instead of comparing millions of pairs one by one, only texts whose fingerprints match in one part are checked. (2) It removes training texts that share a 13-word run with benchmark or test texts: a model that "saw" a test question in training gets a falsely good score. (3) It sets aside a fixed chat test set: texts are assigned by their words, so a rerun or another machine gives exactly the same set; a conversation whose question resembles a training question goes back to training | On the phone, 61 691 conversations were checked in 40 seconds. Comparing whole conversations found only 2 near copies (multiplication tables), but the questions alone contain 304 similar and 59 exactly repeated questions, such as "What is cyberbullying…" and "Brother, what is cyberbullying…". Chat models now train on 59 816 conversations, and 1873 stay for testing only (22 went back to training because of a similar question). Web texts have no near copies (they were cleaned before) |
| 2026-12-24 | "Replay" was added so a model does not forget its base knowledge during SFT (`rustgpt sft --replay`): a quarter of the chat-training batches (the share can be changed) comes from ordinary text the model read before. Earlier, chat training raised kk-25m's Wikipedia error from 1.143 to 1.381. The code was written on the phone, its tests ran on a Colab CPU machine | Tests pass: the share in the batches, the validation part stays pure chat, an interrupted run continues bit for bit. The effect on quality is not measured yet: that needs kk-25m trained twice, with and without replay (≈ 2 h each) |
| 2026-12-24 | `scripts/t4.sh` now also works from the phone. No T4 was given (Colab "503": no free GPU), so a Colab machine without a GPU (x86 CPU, 2 threads) was used. The checks the phone could not finish ran there: the whole project's tests and the x86 AVX2 path (rust-llm v0.21.0 decode, rust-gpt v0.21.0 sampler changes). A build cache was tried but dropped because the phone's link is slow (≈ 0.3–0.4 MB/s): send the code, test, fetch only the files needed | 763 tests passed, 0 failed, clippy and doc clean. Building the test programs takes 34 min on the Colab CPU. A small model trains at ≈ 18 thousand tokens per second on the Colab CPU |
| 2026-12-23 | The new model trained on the T4 (clean Wikipedia) was compared with the earlier kk-25m (old wiki + web mix). Three test texts that neither model ever saw were set aside for this: every document sharing a run of 13 words with either training text was removed. How long the same training would take on Fedora was measured too | Error, nats/char (lower is better), kk-25m / new model: articles held out from the new Wikipedia 1.087 / **1.018** (6% better), web texts **1.131** / 1.308 (the new model never saw web text), a small set of old-wiki articles 1.245 / 1.254 (equal). The new model is better on Wikipedia although it saw 25% less text. The same 6000 steps on Fedora: ≈ 2.5 h on the integrated GPU, ≈ 13.4 h on the CPU (≈ 32 min on the T4) |
| 2026-12-23 | The first real training run on the free Colab T4: a 23M-parameter model (kk-25m's shape) trained 6000 steps on the new, readable Kazakh Wikipedia (88 545 articles, 71M characters). Midway Colab shut the machine down by itself. The model continued on a fresh machine from the last saved state that had reached the laptop (step 2000). Another t4.sh bug was fixed on the way: Colab sometimes frees the previous connection late, so the script now waits and retries | ≈ 32 min of GPU time, 13–15 thousand tokens per second, 2.4 of 15 GB of card memory. Loss on the held-out part 4.62 → 3.30 (≈ 1.00 per character). The run continued on the new machine gave exactly the losses of the original machine. The model writes grammatical Kazakh and invents facts ("Almaty is a book published in 2011 …") |
| 2026-12-23 | `scripts/t4.sh`, the script that drives Colab's free T4 card from the laptop, was checked end to end for real: open the card, send the code, build, tests, training in the background, stopping, resuming, generation, copying the results back and closing. Three bugs in the script were found and fixed. (1) Colab allows one connection at a time, but fetching results opened two at once, so nothing ever reached the laptop; now every connection waits its turn. (2) The stop signal (the STOP file) went into the wrong folder, so training did not stop. (3) Editing the script while it ran broke the running copy | On the T4: building takes 2 min, the tests ≈ 6 min: 81 passed, 0 failed, 29 skipped (they need newer units the T4 lacks). A small model trains at ≈ 83 thousand tokens per second. With the machine's run folder hidden (as if the machine were lost), a stopped run was restored from the laptop's copy and continued from the same step |
| 2026-12-23 | The part that picks the next token (the sampler) got faster (rust-gpt v0.21.0). With a short prompt almost all of the model's 151 936 candidates have to be considered, though only 1–70 are actually kept. Putting them all in order (sorting) took 23–29 ms per token. Now each candidate's score and number are packed into one integer and plain integers are sorted | The choice is bit for bit the same as before (tested). Phone, Qwen3-1.7B's real outputs: sorting 23 → 6–8 ms, the whole sampler 34–37 → 19–21 ms per token. Another method (radix sort) was no faster on the phone, so it was not used. Now computing exponentials takes the most time (8–10 ms) |
| 2026-12-23 | The phone's writing path was cleaned up (SPEC §5h P2-1, rust-llm v0.21.0). For every token the model used to convert each layer's input to 8 bits five times (three times for the q, k, v matrices, twice for gate and up); now it does it once. q, k, v are computed in one round, and so are gate and up, so the threads get 4 rounds of work per layer instead of 7. Temporary buffers are no longer allocated for every token: they are kept in the cache and reused | The result is bit for bit the same (a new test; old and new programs wrote the same answer to one question). Phone, Qwen3-1.7B, old and new programs taking turns, 2 rounds, writing speed (tokens/s): 4 threads 5.72/5.58 → 5.69/5.60, 1 thread 2.47/2.44 → 2.45/2.44. The difference is within noise, so no gain: on the phone the time goes into reading the weights from memory. Seen while measuring: choosing the next token (the sampler) takes ≈ 34 ms per token, ≈ 20% of a token's time, so that is where to look next |
| 2026-12-23 | The Colab T4 check was improved. On the T4 the FP8 tests (FP8 exists only on sm_89+ cards) failed with a panic and stopped the remaining test files. Now they are skipped with the reason printed, the script keeps running the other test files when one fails, and at the end it prints a passed/failed/skipped table per file. A new step: training is stopped with a STOP file after 50 steps and continued with `--resume`; the result must equal an uninterrupted run bit for bit. When Google Drive is mounted the log is written there too | On a real T4 after the fix: 0 failures in every test file, training tests 14/14, a run continued after STOP is bit-identical. The earlier "14/14 passed" of the bf16 tests turned out to be silent skips; now each test decides by the kernels it needs: two run on the T4 (bf16 RMSNorm, dropout, cross-entropy and rounding), the rest need sm_80+ kernels (bf16 mma, cp.async) |
| 2026-12-23 | The GPU training program (`rustgpt-gpu`) was prepared for Google Colab's old, free Tesla T4 card (rust-cuda v0.21.0). The T4 lacks the fast arithmetic units of newer cards (bf16, `cp.async`), so on it the program does not even build the parts written for them and trains on the plain 32-bit (f32) path. At start it prints one line saying which path it chose. A script, `scripts/colab_t4.sh`, checks everything on Colab | Checked on the phone with NVIDIA's compiler (NVRTC 13.0, Colab's version) for the T4: the two parts the T4 builds compile without errors; the three parts for the fast units really do not compile for it, so skipping them is required. Later a short 200-step run passed on a real T4 (Colab): f32, ≈ 86 thousand tokens per second; asked for bf16, the program refused with a clear error |
| 2026-12-23 | Reading prompts got faster on the phone (SPEC §5h P1-1 finished): a kernel for the phone's processor (NEON) reads each part of the weights from memory once and uses it for several tokens. On the phone, Q8 and Q4 models now read prompts of any length this way, 8 tokens at a time | Phone, Qwen3-1.7B, 4 threads, prompt reading speed (tokens/s): 2 tokens 0.42 → 9.25, 8 tokens 1.64 → 13.45, 32 tokens 5.02 → 12.54, 128 tokens 7.70 → 11.98, 512 tokens 6.10 → 8.28. Writing speed did not change (≈ 5.5). The result is bit for bit the same as feeding the tokens one at a time (test). Speculative decoding (`--draft 4`) helped little on the phone: rewriting a text 1.06–1.27 times faster, 41 questions 1.11 times (418.5 → 376.6 s), same answers; `--draft 8` was slower in two of three runs |
| 2026-12-22 | Speculative decoding (SPEC §5h P1-2): the `--draft N` flag (`generate`, `chat`, `eval`). When the last 2–3 tokens occurred earlier in the text, the tokens that followed them are checked as a guess in one call; only the tokens the model chooses itself stay | Laptop (2 cores), Qwen3-1.7B Q8: rewriting a text (Kazakh) at 16.2 tokens/s instead of 8.5 (`--draft 4`), 17.5 (`--draft 8`), English 9.0 → 14.6; 41 questions in 171 s instead of 208. Every answer is bit for bit the old one (19/41). Not for Qwen3.5 (its DeltaNet memory cannot be stepped back). With Qwen3-0.6B making the guess (`--draft-model`) the text is the same, but not faster on the laptop: rewriting 8.1 → 8.1, 41 questions 208 → 247 s |
| 2026-12-22 | Reading short prompts got faster (SPEC §5h P1-1): for up to 12 tokens on a Q8 model, up to 24 on Q4, the weights are no longer converted to f32; each row of weights is read from memory once and used for all the tokens (an AVX2 kernel for the laptop's processor) | Laptop (2 cores), Qwen3-1.7B, prompt reading speed (tokens/s): Q8 2 tokens 4.4 → 17.1, 8 tokens 17.4 → 30.8, 12 tokens 25.1 → 31.7; Q4 2 tokens 3.5 → 20.2, 12 tokens 20.1 → 30.7. The result is bit for bit the same as feeding the tokens one at a time (test). |
| 2026-12-22 | A full audit of the project; the improvement plan is in SPEC §5h. First steps: `rustllm bench`, a tool that measures speed; splitting the model's "attention" across several cores, one head per core; choosing the next token (sampling) without sorting the whole vocabulary; on the phone's graphics chip, skipping the vocabulary scores for every prompt token but the last; reserving room in the KV cache, and an experiment that stores it at half precision (bf16) | Phone, Qwen3-1.7B: one token after a 512-token text in 238 ms instead of 378 (4 cores); choosing it in 4.5 ms instead of 45.9; a 32-token prompt on the graphics chip in 15.28 s instead of 19.96. In all three the result is bit for bit the old one (tests). The bf16 cache saved 50 MB of memory (544 tokens); its effect on quality is tiny: on 3 web texts the error is 1.2259 instead of 1.2257 nats/char (the default stays f32). The measurements showed that the phone reads even a short prompt more slowly than it writes tokens: that is the next target |
| 2026-12-22 | Equal weight per token now also in training on the phone's/laptop's graphics chip (`rustgpt-vk`). The "10 broken steps in a row" counter is now reset only by a normal (not NaN) step: a step with no tokens to learn from is skipped but also resets it. A skipped step still moves the learning-rate schedule and the step number, on purpose: training keeps its planned length, and resuming does not repeat the skipped batches. `rustgpt-gpu` (NVIDIA) still averages the parts the old way | On the graphics chip two parts of 100 + 10 tokens give the same AdamW step as one batch (equal loss, gradient norm 0.8493568 and 0.8493568). With equal token counts the result is bit for bit the old one (test). 5 NaN → empty step → 5 NaN no longer stops training (before, it stopped at the 10th). Tests passed on the phone's Adreno graphics chip |
| 2026-12-22 | When the gradient is accumulated in parts (grad-accum), every token now has the same weight: a part weighs as many as the tokens it trains on. The NaN/infinity guard was added to the GPU training programs too (`rustgpt-vk`, `rustgpt-gpu`) | Two parts of 100 and 10 tokens now give the gradient of one batch (norm 0.423, before 1.089). With equal token counts in the parts the result is bit for bit the old one (new test). The NaN test passed on the phone's graphics chip |
| 2026-12-22 | The formula that measures the error (cross-entropy) became robust to large numbers; training no longer lets NaN/infinite values (a "broken" result of a calculation) into the weights: such a step is skipped, and 10 in a row stop training | Adding 10 000 to every logit used to give an f32 error of 0.00045, now below 0.000001. A new test found a flaw: when the gradient is accumulated in 2 parts (grad-accum) and the parts have different masks, tokens are weighted unequally (100 and 10 tokens: gradient norm 1.089, vs 0.423 in one batch). Fixed the same day (row above) |
| 2026-12-20 | A safeguard was added to the code that computes gradients: if an operation does not return exactly one gradient (the numbers that say which way to change a weight) per input, training stops with an error | Before, a missing or extra gradient was silently ignored; 3 new tests now check this. Computed results did not change |
| 2026-12-20 | The extended small corpus was taught to the 23M-parameter model that has read a lot of Kazakh (24 minutes) | 60/136 correct on the test of new topics, against 49/136 for the tiny model trained from scratch; 224/248 on the older test (without sums), against 231/248. It forgot part of its base knowledge |
| 2026-12-20 | The largest model trained on the laptop (46M parameters, L8) is finished: trained in sittings since 6 December, the last part on the integrated graphics | Error on unseen text: 1.084 nats/char on Wikipedia, 1.105 on web text; the 23M-parameter model gets 1.163 and 1.133 on the same texts. Its facts are still wrong |
| 2026-12-20 | Writing with bf16 weights is now faster on the laptop's processor too (with AVX2 instructions) | The 46M-parameter model writes a token in 6.5 ms instead of 9.3, the 23M one in 3.6 instead of 5.0; the text does not change |
| 2026-12-20 | The program now reads the Llama 2 tokenizer (SentencePiece). With it we measured a ready-made English model, Karpathy's stories15M (15M parameters, trained on TinyStories), on our story text | stories15M 0.281 nats/char, our stories model 0.608: theirs is 2.2 times more accurate. Its stories stay coherent from start to end |
| 2026-12-20 | The same tiny model (6.9M parameters) was trained on two small English corpora: children's stories (TinyStories) and Wikipedia in simple English, 40M characters each | 21 minutes each. Error on unseen text: 0.608 nats/char on stories, 1.221 on Wikipedia. The stories model writes correct sentences but muddles the plot |
| 2026-12-20 | Kazakh Wikipedia was processed again: in the old file some articles had lost their first paragraph; now every text starts with its title | 88.5 thousand clean articles of 129 thousand (69.6M characters); few are in plain language: 653 articles pass the strict filter |
| 2026-12-19 | Every "why/how" and small-talk answer of the small corpus got 10–15 differently worded questions instead of 3 (96 answers, 489K characters); the tiny model was trained from scratch in 4 minutes | Reworded "why/how" questions 6/18 → 15/18, small talk 4/10 → 9/10 (same number of steps). On the test of the new topics 49/136 |
| 2026-12-19 | The same small corpus was taught to the 23M-parameter model that had already read a lot of Kazakh (8 minutes) | Not what we expected: 193/286 of the reworded questions right, against 218/286 for the tiny model trained from scratch; "why/how" 6/18 for both. But this model has not fully learnt the corpus yet (224/286) |
| 2026-12-19 | A small hand-written corpus in plain language (211K characters, 1130 questions with answers) and a 286-question test; a tiny model was trained on it from scratch in 2 minutes | It answers 261/286 of the questions it has read exactly. Asked in other words, 218/286: definitions, plurals and opposites 144/145, but "why/how" 6/18, greetings 2/10 and new sums 5/38 |
| 2026-12-19 | The 23M-parameter model was taught to chat (SFT) | 2 hours 9 minutes; error on replies 1.104 → 1.031 nats/char, it uses the question a little more than the Nano chat model, but its answers are still wrong |
| 2026-12-19 | A larger base model (23M parameters, 3.3 times Nano) trained on the laptop's built-in graphics on a 123M-character mix | ≈ 3.3 hours; error on wiki 1.251 → 1.143, on web 1.289 → 1.131 nats/char; its facts are still wrong |
| 2026-12-19 | During generation, attention's memory (the KV cache) can be stored as bf16: half the memory | Nano got only a little faster (≈ 3.5%): the limit there was arithmetic, not memory; quality unchanged: wiki 1.5520, web 1.5614 nats/char |
| 2026-12-19 | During generation, attention is split over the phone's 4 cores: each head on its own core, with the same bits as before | Nano writes a token in 2.0 ms instead of 2.3 on average (2.8 → 2.2 ms at the end of the context) |
| 2026-12-19 | Generation weights on the phone are now stored as bf16 (2 bytes per number instead of 4) | Nano writes a token in 3.0 ms instead of 5.0 (1.7×); prediction quality is unchanged: wiki 1.5520, web 1.5614 nats/char |
| 2026-12-19 | The final product of a generation step was sped up on the phone: weights are read from memory in order and the work is split over 4 cores, with the same bits as before | Nano writes a token in 4.4 ms instead of 5.6–7.2 ms (with a 16384 vocabulary 11.7–14.3 → 6.1 ms); speed is now limited by memory bandwidth |
| 2026-12-19 | Vocabulary size (4096, 8192, 16384 tokens) and generation speed measured on the phone | A larger vocabulary splits text into 13–21% fewer tokens, but on the phone Nano writes 27–57% slower (386 → 282 → 167 characters/s): most of the time goes to the final product, which runs on one thread and slowly |
| 2026-12-18 | Chat training (SFT) now runs on the laptop's built-in graphics | 10 000 steps in 41 minutes; a bug in the training windows was found and fixed: the model uses the question 2.5 times more |
| 2026-12-18 | Training Nano for longer on the laptop's built-in graphics: 5600 steps instead of 800, 40M characters of mixed text | 21 minutes; error on wiki 1.552 → 1.251, on web 1.561 → 1.289 nats/char |
| 2026-12-18 | This explainer was expanded: every topic with the Nano model's real numbers | Nano's real predictions, its parameter breakdown, the training log; the insides of every crate in sections of their own |
| 2026-12-18 | Base model compared on wiki, web and a mix of the two | The mix is best on the average of both tests |
| 2026-12-17 | Faster training on the phone, chat (SFT) | ≈ 300 → ≈ 480 tokens/s on the phone; the Nano model learned the chat format |
| 2026-12-16 | Running a ready-made model on the laptop's built-in graphics (Vulkan) | Qwen3-1.7B: 15.6 tokens/s (10.3 on the processor) |
| 2026-12-15 | Training on the laptop's built-in graphics; an arithmetic test | 5–7× faster than the processor; the model learned a+b, 99.4% correct |
| 2026-12-10 | The Muon optimiser, FP8, mixture of experts (MoE) | MoE learned better than a dense model at the same number of steps |
| 2026-12-09 | Training on an NVIDIA GPU (CUDA) | A 46M-parameter Kazakh model trained in 58 minutes; speed close to PyTorch |
| 2026-12-06 | Running Qwen3.5-4B-Kazakh | 130 of 141 Kazakh questions right |
| 2026-12-04 | Running a ready-made model on the phone, compression (Q8/Q4) | Qwen3-1.7B on the phone ≈ 4–5.5 tokens/s |
| 2026-12-03 | Direction chosen: run open models in pure Rust (rust-llm) | Qwen3-0.6B matches the reference to ≈ 0.00001 |
| early December | Matrices (rust-math), gradients (rust-grad), GPT (rust-gpt) | All 20 SPEC stages done: the model trains and writes text |

## Latest experiment: which text to train on? {#experiment}

The model trained on a mix of Wikipedia and web text generalised best. Three identical Nano models (6.9M parameters) were each trained for about 70 minutes on the phone. The only difference is the training text:

- **Wiki model**: 20M characters of Kazakh Wikipedia;
- **Web model**: Kazakh text collected from the internet (FineWeb-2), 20M characters;
- **Mix model**: equal shares of both, 19M characters in total.

Then each model predicted two texts it had never seen. The measure is **nats/char**, the average error per character. It does not depend on the tokenizer, so different models can be compared directly.

@@chart:compare@@

The pure models lead on their own text but fall behind on the other one. The web model is especially weak on Wikipedia: web text is noisier (ads, machine translation). The mix model did better on web text than even the pure web model: Wikipedia's clean language helps there too.

The difference shows in the models' predictions too, as in the "Алматы — Қазақстанның ең үлкен" example. The wiki model's first guess is « хатшысы» ("secretary", from lists of officials in Wikipedia), while the mix model ranks geographic words such as « оңтүстік» ("south") and « Қазақстан» high.

Each model was trained only once, but the differences are larger than the random variation measured before (0.01–0.02).

**Follow-up: training for longer.** We trained the same model on the laptop's built-in graphics for 5600 steps on a 40M-character mix (about one full pass over the text). It took 21 minutes. The error fell from 1.552 to 1.251 on wiki and from 1.561 to 1.289 on web, about 18% lower. Both the number of steps and the amount of text grew, so this test does not show how much each contributed. The model now builds connected sentences but still invents facts: it continued "Қазақстан Республикасының астанасы —" ("The capital of the Republic of Kazakhstan is") with "the Graora river".

**A larger model.** Next we trained a model with 23M parameters (Nano has 6.9M) for 8000 steps on a 123M-character mix: about one full pass over the text, ≈ 3.3 hours. The error fell from 1.251 to 1.143 on wiki (9%) and from 1.289 to 1.131 on web (12%). The model, the text and the piece it sees at once (512 tokens instead of 256) all grew, so the share of each is unknown. It still invents facts: it continued "Қазақстан Республикасының астанасы —" ("The capital of the Republic of Kazakhstan is") with "a representative of the world's largest international summit".

**The largest model (L8).** It has 46M parameters and 12 layers. It was trained on Wikipedia only (96.5M characters): 10,800 steps, about four passes over the whole text. The laptop is switched off every day, so training was spread over several days. To compare the three models fairly, we removed from the test texts the articles L8 had read: 103 of 268 turned out to be such. Error on the remaining text (nats/char):

| Model | Parameters | Wikipedia | Web |
| --- | --- | --- | --- |
| L8 | 46M | 1.084 | 1.105 |
| The previous larger model | 23M | 1.163 | 1.133 |
| Nano | 6.9M | 1.243 | 1.292 |

L8 is the most accurate on both texts. But its training text, tokenizer and number of passes differ too, so how much of the gain comes from size is unknown. Its vocabulary lacks some rare characters (such as "—"), and they were left out of the measurement, which may help L8 slightly. Its facts are still wrong: it continued "The capital of the Republic of Kazakhstan" with just "is", and never named the city.

**The larger model's chat.** We taught this model to chat on 61,691 conversations (5000 steps, 2 hours 9 minutes). To check whether it uses the question, we let it predict 400 replies it had never seen, first after their own question and then after a different one. A large gap means the model really looks at the question. The gap is 0.116 nats/char for the Nano chat model and 0.136 for the larger one: a small gain. Its replies are fluent but still wrong: asked "Қазақстанның астанасы қай қала?" ("Which city is the capital of Kazakhstan?"), it lists countries and cities. Chat training also made it forget part of what the base model knew: the error rose from 1.143 to 1.381 on wiki and from 1.131 to 1.319 on web.

**English test: how simple the text is.** We trained Nano with exactly the same settings (5600 steps, 21 minutes) on two English corpora of 40M characters each. The first is TinyStories, short children's stories written by an AI: it has only about 13 thousand different words. The second is Wikipedia in simple English: 176 thousand different words. Error on unseen text (nats/char):

| Model | On stories | On simple Wikipedia |
| --- | --- | --- |
| Stories model | 0.608 | 2.545 |
| Wikipedia model | 1.351 | 1.221 |

The stories model predicts its own kind of text twice as well, but does badly on the other kind. It continued "Once upon a time, there was a little dog" with "named Spot. Spot loved to play with his ball every day". The sentences are correct, but the plot gets muddled: a moment later a tree has "a hurt wing". The Wikipedia model invents facts, like the Kazakh one: "Water is the largest inland South America". So a model this small masters only narrow, simple text. The Kazakh and English errors cannot be compared directly: both the language and the texts differ. Each model was trained only once.

**Against a ready-made English model.** To tell whether our result is good or bad, an English model must be compared with an English model. We took Karpathy's stories15M: it was also trained on TinyStories and has 15M parameters, 2.2 times ours. There was one obstacle. This model cuts text into pieces in a way our program did not know: a tokenizer called SentencePiece. In it the space between words becomes the mark `▁`, and a letter missing from the vocabulary falls apart into bytes. We wrote this method in Rust and checked it against an independent version written in Python: the tokens were equal on all 30 texts. Then we measured both models on one text that we built: 507 stories, 399 thousand characters. The error is counted per character, so models with different tokenizers can be compared this way.

| Model | Parameters | Error on the story text (nats/char) |
| --- | --- | --- |
| stories15M (Karpathy) | 15M | 0.281 |
| Our stories model | 6.9M | 0.608 |

In our measurement stories15M gave an error of 1.060 nats per token. Karpathy reports 1.072 for this model on his page. The two numbers are close, which shows the measurement is right. Its text really is good. It continued "Once upon a time, there was a little dog" with "named Spot. Spot loved to play outside in the sun. One day, Spot saw a big, red ball in the yard…" and carried the plot to its end without muddling it. Our model is 2.2 times worse. Possible reasons: it is smaller, and we trained it for 21 minutes on only a small part of the stories (40M characters), while stories15M was trained longer. How much text it was trained on is not published, though. One caution: we cannot be fully sure that stories15M never saw our test stories in training.

**The small corpus and the larger model.** We taught the extended small corpus to the 23M-parameter model that has read a lot of Kazakh (900 steps, 24 minutes). On the test of new topics it answered 60 of 136 questions exactly; the tiny model trained from scratch had answered 49. On the older test it was slightly lower instead: 224/248, against 231/248 for the tiny model. So reading a lot beforehand helped only a little on new topics. When it is wrong, the model gives another answer it has memorised: asked "Why do the seasons change?", it answered about a cat. It also forgot part of its base knowledge: its error on Wikipedia rose from 1.163 to 1.503. The test was run only once.

**Teaching without forgetting (replay).** We filled a quarter of every chat-training batch with ordinary text the model had read before. To test it, we taught the 23M model four times: twice without replay, twice with it, 5000 steps each (28 minutes each on the Colab T4). Error on unseen text (nats/char, mean of the two runs):

| Model | New Wikipedia articles | Wikipedia, ends of articles | Web | Chat replies |
| --- | --- | --- | --- | --- |
| Base (kk-25m) | 1.245 | 1.087 | 1.131 | — |
| Chat, no replay | 1.534 | 1.301 | 1.320 | 0.973 |
| Chat, replay 0.25 | 1.266 | 1.103 | 1.136 | 0.995 |

Without replay the model forgets a large part of its base knowledge; with replay it hardly forgets anything. Chat replies got only slightly worse, and the "own question vs other question" gap fell from 0.41 to 0.37 nats/token. The two runs gave almost the same numbers.

**The next step** is not chosen yet. Replay solved the forgetting. More variety in the answers is still open.

## Glossary {#glossary}

| Term | Meaning |
| --- | --- |
| AdamW, Muon | Optimisers: rules that decide how to move the weights according to the gradient |
| Attention | Each token gathering the information it needs from earlier tokens (through Q, K, V vectors) |
| Backpropagation | Computing the gradient backwards from the loss through every link of the model |
| Base model | A model that has learned only to continue text, not yet to answer questions |
| Batch | The text pieces processed together in one step; 8 × 256 tokens in Nano |
| bf16, f32 | Ways of storing a fractional number in 2 or 4 bytes; bf16 is faster but less precise |
| Embedding | The table that gives each token a vector: the model's input |
| Epoch | One full pass over the whole training text |
| GPU (graphics card) | A chip that does thousands of simple computations in parallel; multiplies matrices much faster than a processor |
| Gradient | Numbers that show which way to change each weight to lower the error |
| KV cache | Keeping earlier tokens' K and V vectors during generation instead of recomputing them |
| Learning rate | The size of one training step; in Nano it falls from 0.003 to 0.0003 |
| Logit | The model's "raw" score for each token; softmax turns it into a percentage |
| LoRA | Adapting a large model by adding a few extra weights instead of retraining it fully |
| Loss (error) | The negative logarithm of the probability given to the right token (−ln p); lower is better |
| MLP | The part of a layer that processes each token on its own; the main "store" of facts |
| MoE | Mixture of experts: each token is processed by only two of several parts of the model |
| nats/char | Average error per character; lets models with different tokenizers be compared |
| Parameter (weight) | A number the model adjusts during training; the model's "knowledge" |
| Perplexity (PPL) | Roughly how many options the model is "torn" between at each step: e^loss |
| Q8, Q4 (compression) | Storing weights in 8 or 4 bits: the file shrinks, precision drops a little |
| Residual (main channel) | The structure in which a layer adds a correction to the vector instead of replacing it |
| RMSNorm | An operation that brings a vector's size to a standard level |
| RoPE | Marking a token's position by rotating its Q and K vectors |
| SFT | Further training a base model on "question and answer" conversations to make a chat model |
| Seed | The starting point of the random numbers; the same seed gives the same result |
| SIMD | A processor handling several numbers with one instruction (NEON, AVX2) |
| Softmax | An operation that turns a list of numbers into percentages adding up to 100% |
| Temperature | A number that sharpens (T < 1) or flattens (T > 1) the scores when choosing |
| Token | A piece of text the model reads: a word, part of a word or a punctuation mark |
| Transformer | The structure of modern language models: attention + MLP layers |
| Val (validation set) | Text the model never sees in training, kept only for evaluation |
