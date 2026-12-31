//! The `rustllm` command line: pure argument parsing ([`parse`]) and execution ([`run`]).

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use crate::calibrate::{quantize, ActivationStats};
use crate::checkpoint::Checkpoint;
use crate::convert::{self, Options, Target};
use crate::eval::{parse_items, Tally};
use crate::mix::{mix, Selection};
use crate::rglm::{is_rglm, Rglm};
use crate::finetune::data::parse_examples;
use crate::finetune::trainer::{state_path, Event, SavedRun, TrainOptions, Trainer};
use crate::finetune::{Base, LoraSpec};
use crate::generation::GenerationConfig;
use crate::qwen3::{KvPrecision, LoraTarget, Qwen3};
use crate::session::{Backend, ChatOptions, ChatSession, Cpu, Finish};
use crate::session::CpuEngine;
use crate::speculative::{decode, DecodeSetup, DraftStats, Drafter, ModelDraft, PromptLookup};
use crate::tokenizer::chat::{ChatTemplate, Message, Role};
use crate::tokenizer::{AddedTokens, Tokenizer};
use crate::tools::Tool;
use crate::vocab::{choose, Limit, TokenCounts};
use rust_gpt::sampling::Sampler;
use rust_gpt::tokenizer::Utf8Stream;
use rust_math::Rng;
use crate::{Error, Result};

/// Usage text.
pub const USAGE: &str = "rustllm — open-weight language models in pure Rust

USAGE:
  rustllm convert --input PATH --output FILE.rglm [--dtype keep|f32|bf16|q8|q4|mixed] [--q4 SELECTION]
                  [--skip PREFIX]...
  rustllm mix --base A.rglm --with B.rglm --take SELECTION --output FILE.rglm
  rustllm calibrate --model FILE.rglm --file TEXT --output STATS.rglm [--context N] [--max-tokens N]
                    [--threads N]
  rustllm quantize --model FILE.rglm --q4 SELECTION [--stats STATS.rglm] --output FILE.rglm
  rustllm vocab --model FILE.rglm --file TEXT [--file TEXT]... (--size N | --coverage F) --output VOCAB.json
  rustllm inspect PATH [--tensors]
  rustllm tokenize --tokenizer PATH (--text TEXT | --file FILE) [--chat] [--plain] [--ids]
  rustllm generate --model FILE.rglm --prompt TEXT [--chat] [--think] [--tokens N]
                   [--temperature F] [--top-k N] [--top-p F] [--seed N] [--threads N] [--draft N]
                   [--draft-model FILE.rglm] [--kv-cache f32|bf16]
  rustllm chat --model FILE.rglm [--system TEXT] [--think] [--template qwen3|farabi|llama3|qwen3.5|mistral|gemma3]
               [--tokens N] [--context N] [--temperature F] [--top-k N] [--top-p F]
               [--repeat-penalty F] [--repeat-window N] [--presence-penalty F] [--seed N] [--threads N]
               [--draft N] [--draft-model FILE.rglm] [--docs FILE.bm25 [--docs-top N] [--title-boost F] [--docs-min F]] [--tools calc]
               [--kv-cache f32|bf16]
  rustllm perplexity --model FILE.rglm --file TEXT [--context N] [--max-tokens N] [--documents] [--threads N]
                     [--kv-cache f32|bf16]
  rustllm eval --model FILE.rglm --file QUESTIONS.jsonl [--system TEXT] [--template qwen3|farabi|llama3|qwen3.5|mistral|gemma3]
               [--tokens N] [--repeat-penalty F] [--presence-penalty F] [--temperature F]
               [--top-k N] [--top-p F] [--seed N] [--threads N] [--verbose] [--draft N]
               [--draft-model FILE.rglm] [--docs FILE.bm25 [--docs-top N] [--title-boost F] [--docs-min F]] [--tools calc]
               [--kv-cache f32|bf16]
  rustllm finetune --model FILE.rglm --data FILE.json --out ADAPTER [--steps N] [--batch N]
                   [--rank N] [--alpha F] [--targets LIST] [--lr F] [--warmup N] [--valid N]
                   [--max-len N] [--micro-tokens N] [--eval-interval N] [--save-interval N]
                   [--template qwen3|farabi|llama3|qwen3.5] [--seed N] [--threads N]
  rustllm asr --model DIR FILE...            (speech to text: runs rustasr, see rustllm asr --help)
  rustllm finetune --resume ADAPTER --model FILE.rglm --data FILE.json [--threads N] …
  rustllm bench --model FILE.rglm [--prompts LIST] [--contexts LIST] [--tokens N] [--repeat N]
                [--threads LIST] [--text FILE] [--temperature F] [--top-k N] [--top-p F] [--vocab FILE]
                [--kv-cache f32|bf16]
  rustllm index --data FILE.jsonl|FILE.txt --output FILE.bm25 [--prefix N] [--passage-chars N]
                [--title-weight N] [--key NAME] [--title-key NAME]
  rustllm search --docs FILE.bm25 (--query TEXT | --file QUESTIONS.jsonl) [--top N] [--title-boost F] [--docs-min F]
  rustllm help

Any command that runs a model takes --engine graph: the model then runs as a graph of operations
(SPEC §5i; Qwen3 and Llama, the same logits bit for bit, no --adapter).

Any rustllm command takes --load mmap|read (default read; rustllm-gpu and rustllm-vk do not take it): mmap maps .rglm files into memory instead of
copying their tensors (SPEC §5h P2-5). The weights then live in the page cache, which the system
can free and reread under memory pressure instead of swapping. The same results bit for bit.
Do not change or replace a model file while a command that mapped it runs.

convert  reads a Hugging Face checkpoint (a .safetensors file, or a directory with
         model.safetensors or model.safetensors.index.json) and writes one .rglm file.
         config.json, tokenizer.json, tokenizer_config.json, generation_config.json and
         chat_template.jinja from the same directory are stored inside it.
         --dtype keep (default): F32 and BF16 as they are, F16/F64 as F32;
                 q8: 8-bit matrices (blocks of 32 with a scale), the rest F32;
                 q4: 4-bit matrices, but 8-bit embedding/output tables
                 mixed: the layer matrices of --q4 SELECTION in 4 bits, other matrices in 8
         --skip PREFIX: leave out tensors whose name starts with PREFIX (repeatable)
mix      writes A with the tensors of SELECTION taken from B, as they are stored: mixing the
         q8 and q4 conversions of a model gives the same file as --dtype mixed, without
         the original checkpoint.
calibrate reads a text with the model and saves, for the input of every layer matrix, the
         mean square of each column (how much the weights there matter). The text is
         cut into windows of --context tokens (default 512); --max-tokens limits it.
quantize re-quantises the layer matrices of SELECTION to 4 bits from the values stored in
         the model (Q8 or better), with each block's scale fitted to --stats (plain
         rounding without). The rest is copied. The format is the ordinary Q4.
vocab    counts the tokens of the texts and keeps the most frequent ones, up to --size N
         tokens or until they cover the fraction --coverage F of the texts. Single-byte
         and control tokens are always kept, so any text can still be written and replies
         still end; added words (Qwen3.5-Kazakh's) are chosen by frequency.
SELECTION is a comma-separated list of q, k, v, o, gate, up, down, the DeltaNet kinds qkv, z,
         b, a, out (Qwen3.5), or all, each optionally with layers :N or :FIRST-LAST (from 0),
         e.g. gate,up or all:2-25,down
inspect  summarises a checkpoint or an .rglm file; --tensors lists every tensor.
tokenize encodes text with a tokenizer.json, a model directory, or an .rglm file.
         --chat wraps the text as a user message in the model's chat format (no thinking)
         --plain treats <|im_start|> and other added tokens in the text as plain text
         --ids prints every id (by default only for up to 100 tokens)
perplexity measures how well a model predicts a text: the text is cut into windows of
         --context tokens (default 256), each predicted from its own start; reports
         the mean negative log-likelihood (nats) and exp of it. --max-tokens limits
         the tokens scored (default all). --documents scores each document (separated
         by a blank line) on its own after the BOS token (else \"\\n\"), in pieces of
         --context/2 tokens after the previous tokens, and also reports nats/char, as
         rustgpt eval --text does (comparable across tokenizers).
eval     asks every question of a JSONL file (one new conversation each, greedy unless
         --temperature is given, no thinking) and counts the correct replies: a reply must contain one of the
         item's \"answers\" (at the start of a word, any case) and none of its \"reject\"
         words. Also counts the replies in Kazakh (see examples/kk_eval.jsonl).
         --system TEXT (default: a short Kazakh instruction; \"\" for none)
         --tokens N: most tokens per reply (default 64); --verbose prints whole replies
         --temperature F (default 0, greedy), --top-k N, --top-p F, --seed N: sampling
generate runs a Qwen3 model and prints the text as it is produced.
         --chat wraps the prompt as a user message; --think lets the model reason first
         --tokens N (default 200); --temperature 0 (default) is greedy;
         --top-k/--top-p filter the distribution; --seed N (default 0)
         --threads N: matrix threads (default 2; 0 = all cores if that helps)
chat     holds a conversation: reads messages from standard input, one per line (a line
         ending in \\ continues on the next). /clear starts over, /help lists the
         commands, /exit or the end of the input leaves.
         --system TEXT: instructions for the model; --think lets it reason first
         --tokens N: most tokens per reply (default 512)
         --context N: most tokens kept (default 2048); the oldest exchanges are dropped
         sampling: from the model's generation_config.json, or else temperature 0.7,
         top-k 20, top-p 0.8; --temperature 0 is greedy, --top-k 0 removes the limit
         --repeat-penalty F over the last --repeat-window N (default 256) reply tokens
         --presence-penalty F: subtracted from the logit of every token already in the
         reply (default 1, 0 = none; Qwen3.5-Kazakh's authors use 1.5 with temperature 1)
         --template: needed only if the model's own chat template is not recognised
--draft N (generate, chat, eval): speculative decoding. When the last 3 or 2 tokens occurred
         earlier in the context, the up to N (1-11) tokens that followed are checked in one
         call, and the ones the model would have chosen itself are kept. On Q8/Q4 weights
         the text is exactly the text without --draft (same seed); faster where replies
         repeat the context. Not for Qwen3.5 (DeltaNet layers).
--draft-model FILE.rglm: the drafts are the greedy choices of a smaller model with the same
         tokenizer (e.g. Qwen3-0.6B for Qwen3-1.7B), run on the CPU; --draft N (default 4)
         tokens per step. The text stays the same.
finetune trains a LoRA adapter; the model itself stays as it is. --data is JSON or JSONL with
         instruction/input/output, messages, or text records. The run is saved to
         ADAPTER.state every --save-interval steps (default 25): after an interruption,
         --resume continues it exactly (with the same --model, --data, --max-len and
         --template; everything else is read from the state).
         --steps N (default 500) of --batch N examples (default 8); --lr F (default 2e-4)
         --rank N (default 8), --alpha F (default 16)
         --targets: matrices to adapt, of q,k,v,o,gate,up,down (default q,v)
         --max-len N: longest example in tokens (default 256)
         --micro-tokens N: most tokens computed together (default 256; bounds the memory)
         --valid N: examples held out for validation (default 64)
bench    measures speed and memory: prefill rows run --prompts LIST
         tokens (default 128,512) through a fresh cache and time the call (the time to first
         token); decode rows fill the cache with --contexts LIST tokens (default 0,1024),
         then time --tokens N greedy steps (default 32) and the sampler on each step's logits
         (default temperature 0.7, top-p 0.8, the recommended chat setting). Every setting
         runs once per round, --repeat N rounds (default 3), each thread count of --threads
         LIST (default 1,4) in turn. Prompt tokens come from --text FILE (default: a built-in
         Kazakh text, repeated). Prints one tab-separated row per measurement with the peak
         memory, temperature and CPU clocks, then the medians.
--kv-cache bf16 (generate, chat, eval, bench, perplexity): keys and values are stored as bf16,
         rounded once: half the cache memory, slightly different results (f32 is the default). The
         default engine runs it on the CPU; on a GPU only rustllm-vk --engine graph has it.
index    builds a BM25 index for --docs: every document is cut at sentence ends into passages
         of at most --passage-chars characters (default 500), each with the document's title;
         a term is a lower-cased word cut to its first --prefix N characters (default 5, a
         crude stemmer for Kazakh suffixes; 0 = whole words); --title-weight N (default 1): title
         terms count N times. --data: JSONL with --key (default
         text) and --title-key (default title), or .txt documents at blank lines (title = the
         first line)
search   prints the best passages for --query TEXT, or, for every question of --file (as eval
         reads it), whether one of its answers is in the --top N passages (default 3)
--docs FILE.bm25 (chat, eval): before each message the --docs-top N (default 3) best passages
         of the index are put in front of it, with a short Kazakh note that they may help;
         their titles go to standard error (chat) or the log (eval). eval also counts the
         questions whose answer is in the passages. A version 2 index gives the passages of an
         article the question names (each title word begins a question word: «Францияның» →
         «Франция») --title-boost F (default 2) × the idf sum of its title words; 0 = plain BM25.
         --docs-min F (0 to 1, default 0): leave out passages holding less than this share of the
         question's words, each weighted by how rare it is (search prints the share)
--tools calc (chat, eval): the model may call a calculator (Qwen3 and farabi templates). Its
         definition goes into the system turn; a reply that calls it gets the exact result
         (fractions stay exact, irrational results are marked with ≈) and the model goes on,
         at most 4 rounds. chat shows each result as → and the result, eval lists the calls.
         Without --system (eval: without its own instruction) the system message tells the
         model in English to use the calculator and to answer in Kazakh: with it Qwen3-1.7B
         called the tool for 31 of 32 questions of examples/kk_calc_eval.jsonl (26 right,
         13 without tools), with a Kazakh instruction for only 7.
generate, chat, perplexity and eval use an adapter with --adapter FILE, and produce only the
tokens of a vocab file with --vocab FILE (fewer bytes read per token). perplexity then
does not score tokens outside it, and says how many there were.
";

/// Text files of a model directory that `convert` stores in the `.rglm` file.
pub const MODEL_FILES: [&str; 5] =
    ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"];

/// A parsed command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Measure speed and memory.
    Bench(BenchArgs),
    /// Convert a checkpoint to `.rglm`.
    Convert {
        /// Checkpoint file or directory.
        input: PathBuf,
        /// Output `.rglm` file.
        output: PathBuf,
        /// Stored element type.
        target: Target,
        /// Name prefixes to leave out.
        skip: Vec<String>,
        /// With `--dtype mixed`: the matrices to store in 4 bits.
        q4: Selection,
    },
    /// Collect activation statistics.
    Calibrate {
        /// The `.rglm` model.
        model: PathBuf,
        /// The text.
        file: PathBuf,
        /// The statistics file to write.
        output: PathBuf,
        /// Tokens per window.
        context: usize,
        /// Most tokens to read.
        max_tokens: Option<usize>,
        /// Matrix threads.
        threads: usize,
    },
    /// Re-quantise matrices to Q4.
    Quantize {
        /// The `.rglm` model.
        model: PathBuf,
        /// The matrices to re-quantise.
        q4: Selection,
        /// Statistics from `calibrate`.
        stats: Option<PathBuf>,
        /// Output `.rglm` file.
        output: PathBuf,
    },
    /// Choose an output vocabulary from texts.
    Vocab {
        /// The `.rglm` model (its tokenizer).
        model: PathBuf,
        /// The texts.
        files: Vec<PathBuf>,
        /// When to stop.
        limit: Limit,
        /// The JSON file to write.
        output: PathBuf,
    },
    /// Combine two conversions of one model.
    Mix {
        /// Where most tensors come from.
        base: PathBuf,
        /// Where the selected tensors come from.
        with: PathBuf,
        /// The tensors taken from `with`.
        take: Selection,
        /// Output `.rglm` file.
        output: PathBuf,
    },
    /// Summarise a checkpoint or `.rglm` file.
    Inspect {
        /// What to inspect.
        path: PathBuf,
        /// List every tensor.
        tensors: bool,
    },
    /// Encode text and report the tokens.
    Tokenize {
        /// `tokenizer.json`, a model directory, or an `.rglm` file.
        tokenizer: PathBuf,
        /// The text, or a file to read it from.
        input: Input,
        /// Wrap the text as a user message in the chat format.
        chat: bool,
        /// Encode added tokens in the text as plain text.
        plain: bool,
        /// Print every id.
        ids: bool,
    },
    /// Generate text with a model.
    Generate(GenerateArgs),
    /// Hold a conversation.
    Chat(ChatArgs),
    /// Measure a model's perplexity on a text file.
    Perplexity {
        /// The `.rglm` model.
        model: PathBuf,
        /// The text.
        file: PathBuf,
        /// Tokens per window.
        context: usize,
        /// Most tokens to score.
        max_tokens: Option<usize>,
        /// Matrix threads.
        threads: usize,
        /// LoRA adapter to apply.
        adapter: Option<PathBuf>,
        /// Output vocabulary file.
        vocab: Option<PathBuf>,
        /// Score documents (separated by blank lines) one by one and report nats/char.
        documents: bool,
        /// How the KV cache stores keys and values.
        kv: KvPrecision,
    },
    /// Train a LoRA adapter.
    Finetune(FinetuneArgs),
    /// Score a model on a question set.
    Eval(EvalArgs),
    /// Build a BM25 index of documents.
    Index {
        /// Documents: JSONL or blank-line separated text.
        data: PathBuf,
        /// The index file to write.
        output: PathBuf,
        /// Term prefix length (0 = whole words).
        prefix: usize,
        /// Most characters per passage.
        passage_chars: usize,
        /// How many times title terms count.
        title_weight: usize,
        /// JSONL field of the text.
        key: String,
        /// JSONL field of the title.
        title_key: String,
    },
    /// Query a BM25 index.
    Search {
        /// The index.
        docs: PathBuf,
        /// One query, or …
        query: Option<String>,
        /// … every question of an eval file.
        file: Option<PathBuf>,
        /// Passages per query.
        top: usize,
        /// The title boost, if not the default ([`crate::retrieve::Index::set_title_boost`]).
        title_boost: Option<f64>,
        /// The lowest match, if not the default ([`crate::retrieve::Index::set_min_match`]).
        docs_min: Option<f64>,
    },
    /// Print usage.
    Help,
}

/// Options of `finetune`.
#[derive(Debug, Clone, PartialEq)]
pub struct FinetuneArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// Training examples.
    pub data: PathBuf,
    /// The adapter to write.
    pub out: PathBuf,
    /// Continue the run that writes `out`.
    pub resume: bool,
    /// Shape of the adapter (ignored on resume).
    pub spec: LoraSpec,
    /// Settings of the run (ignored on resume).
    pub options: TrainOptions,
    /// Longest example in tokens.
    pub max_len: usize,
    /// Chat template, if not the model's own.
    pub template: Option<ChatTemplate>,
    /// Matrix threads.
    pub threads: usize,
}

/// The default `--system` of `eval`.
pub const EVAL_SYSTEM: &str = "Сен қазақ тілінде қысқа жауап беретін көмекшісің.";

/// Options of `eval`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// The questions (JSONL, see [`crate::eval::parse_items`]).
    pub file: PathBuf,
    /// Instructions for the model; empty for none.
    pub system: String,
    /// Chat template, if not the model's own.
    pub template: Option<ChatTemplate>,
    /// Most tokens per reply.
    pub tokens: usize,
    /// Repetition penalty (1 = none).
    pub repeat_penalty: f64,
    /// Presence penalty (0 = none).
    pub presence_penalty: f64,
    /// Sampling settings (greedy by default).
    pub sampler: Sampler,
    /// Random seed for sampling.
    pub seed: u64,
    /// Matrix threads.
    pub threads: usize,
    /// LoRA adapter to apply.
    pub adapter: Option<PathBuf>,
    /// Output vocabulary file.
    pub vocab: Option<PathBuf>,
    /// Print whole replies, not just their start.
    pub verbose: bool,
    /// Most draft tokens of speculative decoding (0 = off; see [`crate::speculative`]).
    pub draft: usize,
    /// A smaller model with the same tokenizer that makes the drafts (else the context).
    pub draft_model: Option<PathBuf>,
    /// A BM25 index whose best passages go in front of each question.
    pub docs: Option<PathBuf>,
    /// Passages per question.
    pub docs_top: usize,
    /// Tools the model may call ([`crate::tools`]).
    pub tools: Vec<Tool>,
    /// The index's title boost, if not the default ([`crate::retrieve::Index::set_title_boost`]).
    pub title_boost: Option<f64>,
    /// The lowest match of a passage, if not the default ([`crate::retrieve::Index::set_min_match`]).
    pub docs_min: Option<f64>,
    /// How the KV cache stores keys and values (`--kv-cache`).
    pub kv: KvPrecision,
}

impl EvalArgs {
    /// The defaults, for a model and a question file.
    pub fn new(model: impl Into<PathBuf>, file: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            file: file.into(),
            system: EVAL_SYSTEM.into(),
            template: None,
            tokens: 64,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            sampler: Sampler::greedy(),
            seed: 0,
            threads: rust_math::parallel::DEFAULT_THREADS,
            adapter: None,
            vocab: None,
            verbose: false,
            draft: 0,
            draft_model: None,
            docs: None,
            docs_top: 3,
            tools: Vec::new(),
            title_boost: None,
            docs_min: None,
            kv: KvPrecision::F32,
        }
    }
}

/// Options of `bench`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// The measurements.
    pub plan: crate::bench::BenchPlan,
    /// Text for the prompt tokens (else [`BENCH_TEXT`], repeated).
    pub text: Option<PathBuf>,
    /// Output vocabulary file.
    pub vocab: Option<PathBuf>,
    /// How the KV cache stores keys and values.
    pub kv: KvPrecision,
}

/// `--kv-cache f32|bf16`.
fn kv_precision(s: &str) -> Result<KvPrecision> {
    match s {
        "f32" => Ok(KvPrecision::F32),
        "bf16" => Ok(KvPrecision::Bf16),
        other => Err(Error::Config(format!("--kv-cache is f32 or bf16, not {other:?}"))),
    }
}

/// The default prompt text of `bench`: plain Kazakh prose, repeated as needed.
pub const BENCH_TEXT: &str = "Қазақстан — Орталық Азиядағы мемлекет. Елдің астанасы — Астана, ең ірі қаласы — Алматы. \
Жері кең, далалары мен таулары көп, өзендері мен көлдері де аз емес. Халқы әртүрлі ұлттардан тұрады, \
мемлекеттік тілі — қазақ тілі. Қазақ тілі түркі тілдерінің қыпшақ тобына жатады. Ел экономикасында \
мұнай, газ, металдар және ауыл шаруашылығы маңызды орын алады. Мектептерде балалар ана тілін, \
математиканы, тарихты және жаратылыстану пәндерін оқиды. ";

/// Options of `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// The prompt.
    pub prompt: String,
    /// Wrap the prompt as a user message.
    pub chat: bool,
    /// Let the model reason first (chat only).
    pub think: bool,
    /// Most tokens to produce.
    pub tokens: usize,
    /// Sampling settings.
    pub sampler: Sampler,
    /// Random seed.
    pub seed: u64,
    /// Matrix threads (see [`rust_math::parallel::set_num_threads`]).
    pub threads: usize,
    /// LoRA adapter to apply.
    pub adapter: Option<PathBuf>,
    /// Output vocabulary file.
    pub vocab: Option<PathBuf>,
    /// Most draft tokens of speculative decoding (0 = off; see [`crate::speculative`]).
    pub draft: usize,
    /// A smaller model with the same tokenizer that makes the drafts (else the context).
    pub draft_model: Option<PathBuf>,
    /// How the KV cache stores keys and values (`--kv-cache`).
    pub kv: KvPrecision,
}

/// Options of `chat`. `None` takes the model's `generation_config.json`, or else a default.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// Instructions for the model.
    pub system: Option<String>,
    /// Let the model reason first.
    pub think: bool,
    /// Chat template, if not the model's own.
    pub template: Option<ChatTemplate>,
    /// Most tokens per reply.
    pub tokens: usize,
    /// Most tokens kept in the context.
    pub context: usize,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Most likely tokens kept (0 = all).
    pub top_k: Option<usize>,
    /// Nucleus mass.
    pub top_p: Option<f64>,
    /// Repetition penalty.
    pub repeat_penalty: Option<f64>,
    /// Reply tokens the penalty looks at.
    pub repeat_window: usize,
    /// Presence penalty over the whole reply (0 = none; default 1).
    pub presence_penalty: f64,
    /// Random seed.
    pub seed: u64,
    /// Matrix threads.
    pub threads: usize,
    /// LoRA adapter to apply.
    pub adapter: Option<PathBuf>,
    /// Output vocabulary file.
    pub vocab: Option<PathBuf>,
    /// Most draft tokens of speculative decoding (0 = off; see [`crate::speculative`]).
    pub draft: usize,
    /// A smaller model with the same tokenizer that makes the drafts (else the context).
    pub draft_model: Option<PathBuf>,
    /// A BM25 index whose best passages go in front of each message.
    pub docs: Option<PathBuf>,
    /// Passages per message.
    pub docs_top: usize,
    /// Tools the model may call ([`crate::tools`]).
    pub tools: Vec<Tool>,
    /// The index's title boost, if not the default ([`crate::retrieve::Index::set_title_boost`]).
    pub title_boost: Option<f64>,
    /// The lowest match of a passage, if not the default ([`crate::retrieve::Index::set_min_match`]).
    pub docs_min: Option<f64>,
    /// How the KV cache stores keys and values (`--kv-cache`).
    pub kv: KvPrecision,
}

impl ChatArgs {
    /// The defaults, for a model file.
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            system: None,
            think: false,
            template: None,
            tokens: 512,
            context: 2048,
            temperature: None,
            top_k: None,
            top_p: None,
            repeat_penalty: None,
            repeat_window: 256,
            presence_penalty: 1.0,
            seed: 0,
            threads: rust_math::parallel::DEFAULT_THREADS,
            adapter: None,
            vocab: None,
            draft: 0,
            draft_model: None,
            docs: None,
            docs_top: 3,
            tools: Vec::new(),
            title_boost: None,
            docs_min: None,
            kv: KvPrecision::F32,
        }
    }

    /// The sampler and repetition penalty: these options, else the model's, else defaults.
    pub fn sampling(&self, model: &GenerationConfig) -> (Sampler, f32) {
        let sampler = Sampler {
            temperature: self.temperature.or(model.temperature).unwrap_or(0.7),
            top_k: self.top_k.or(model.top_k).or(Some(20)).filter(|&k| k > 0),
            top_p: Some(self.top_p.or(model.top_p).unwrap_or(0.8)),
        };
        (sampler, self.repeat_penalty.or(model.repetition_penalty).unwrap_or(1.0) as f32)
    }
}

/// Where `tokenize` reads its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// Given on the command line.
    Text(String),
    /// Read from a file.
    File(PathBuf),
}

/// `--docs-top` needs `--docs` and must be at least 1.
fn check_docs(docs: bool, top: usize, args: &[String]) -> Result<()> {
    for flag in ["--docs-top", "--title-boost", "--docs-min"] {
        if !docs && args.iter().any(|a| a == flag) {
            return Err(Error::Config(format!("{flag} needs --docs FILE.bm25")));
        }
    }
    if top == 0 {
        return Err(Error::Config("--docs-top must be at least 1".into()));
    }
    Ok(())
}

/// Parses the arguments after the program name.
///
/// # Errors
/// [`Error::Config`] for an unknown command or flag, a missing value or required flag,
/// or an invalid `--dtype`.
pub fn parse(args: &[String]) -> Result<Command> {
    let Some((cmd, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "convert" => {
            let (mut input, mut output, mut target, mut skip, mut q4) = (None, None, Target::Keep, Vec::new(), Selection::default());
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--input" => input = Some(PathBuf::from(value()?)),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    "--dtype" => {
                        target = match value()?.as_str() {
                            "keep" => Target::Keep,
                            "f32" => Target::F32,
                            "bf16" => Target::BF16,
                            "q8" => Target::Q8,
                            "q4" => Target::Q4,
                            "mixed" => Target::Mixed,
                            other => return Err(Error::Config(format!("--dtype must be keep, f32, bf16, q8, q4 or mixed, not {other:?}"))),
                        }
                    }
                    "--q4" => q4 = Selection::parse(&value()?)?,
                    "--skip" => skip.push(value()?),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for convert"))),
                }
            }
            let input = input.ok_or_else(|| Error::Config("convert needs --input".into()))?;
            let output = output.ok_or_else(|| Error::Config("convert needs --output".into()))?;
            if (target == Target::Mixed) == q4.is_empty() {
                return Err(Error::Config("--dtype mixed needs --q4, and --q4 needs --dtype mixed".into()));
            }
            Ok(Command::Convert { input, output, target, skip, q4 })
        }
        "calibrate" => {
            let (mut model, mut file, mut output, mut context, mut max_tokens, mut threads) = (None, None, None, 512, None, rust_math::parallel::DEFAULT_THREADS);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--file" => file = Some(PathBuf::from(value()?)),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    "--context" => context = count(value()?)?,
                    "--max-tokens" => max_tokens = Some(count(value()?)?),
                    "--threads" => threads = count(value()?)?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for calibrate"))),
                }
            }
            if context == 0 || max_tokens == Some(0) {
                return Err(Error::Config("--context and --max-tokens must be at least 1".into()));
            }
            let need = |flag: &str| Error::Config(format!("calibrate needs {flag}"));
            Ok(Command::Calibrate {
                model: model.ok_or_else(|| need("--model"))?,
                file: file.ok_or_else(|| need("--file"))?,
                output: output.ok_or_else(|| need("--output"))?,
                context,
                max_tokens,
                threads,
            })
        }
        "quantize" => {
            let (mut model, mut q4, mut stats, mut output) = (None, None, None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--q4" => q4 = Some(Selection::parse(&value()?)?),
                    "--stats" => stats = Some(PathBuf::from(value()?)),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for quantize"))),
                }
            }
            let need = |flag: &str| Error::Config(format!("quantize needs {flag}"));
            Ok(Command::Quantize {
                model: model.ok_or_else(|| need("--model"))?,
                q4: q4.ok_or_else(|| need("--q4"))?,
                stats,
                output: output.ok_or_else(|| need("--output"))?,
            })
        }
        "vocab" => {
            let (mut model, mut files, mut limit, mut output) = (None, Vec::new(), None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--file" => files.push(PathBuf::from(value()?)),
                    "--size" => {
                        let v = value()?;
                        limit = Some(Limit::Size(v.parse().map_err(|_| Error::Config(format!("--size needs a whole number, not {v:?}")))?));
                    }
                    "--coverage" => {
                        let v = value()?;
                        let f: f64 = v.parse().map_err(|_| Error::Config(format!("--coverage needs a number, not {v:?}")))?;
                        if !(f > 0.0 && f <= 1.0) {
                            return Err(Error::Config(format!("--coverage must be in (0, 1], not {f}")));
                        }
                        limit = Some(Limit::Coverage(f));
                    }
                    "--output" => output = Some(PathBuf::from(value()?)),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for vocab"))),
                }
            }
            let need = |flag: &str| Error::Config(format!("vocab needs {flag}"));
            if files.is_empty() {
                return Err(need("--file"));
            }
            Ok(Command::Vocab {
                model: model.ok_or_else(|| need("--model"))?,
                files,
                limit: limit.ok_or_else(|| need("--size or --coverage"))?,
                output: output.ok_or_else(|| need("--output"))?,
            })
        }
        "mix" => {
            let (mut base, mut with, mut take, mut output) = (None, None, None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--base" => base = Some(PathBuf::from(value()?)),
                    "--with" => with = Some(PathBuf::from(value()?)),
                    "--take" => take = Some(Selection::parse(&value()?)?),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for mix"))),
                }
            }
            let need = |flag: &str| Error::Config(format!("mix needs {flag}"));
            Ok(Command::Mix {
                base: base.ok_or_else(|| need("--base"))?,
                with: with.ok_or_else(|| need("--with"))?,
                take: take.ok_or_else(|| need("--take"))?,
                output: output.ok_or_else(|| need("--output"))?,
            })
        }
        "inspect" => {
            let (mut path, mut tensors) = (None, false);
            for arg in rest {
                match arg.as_str() {
                    "--tensors" => tensors = true,
                    flag if flag.starts_with("--") => return Err(Error::Config(format!("unknown flag {flag:?} for inspect"))),
                    p if path.is_none() => path = Some(PathBuf::from(p)),
                    extra => return Err(Error::Config(format!("unexpected argument {extra:?}"))),
                }
            }
            let path = path.ok_or_else(|| Error::Config("inspect needs a PATH".into()))?;
            Ok(Command::Inspect { path, tensors })
        }
        "tokenize" => {
            let (mut tokenizer, mut input, mut chat, mut plain, mut ids) = (None, None, false, false, false);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
                    "--text" => input = Some(Input::Text(value()?)),
                    "--file" => input = Some(Input::File(PathBuf::from(value()?))),
                    "--chat" => chat = true,
                    "--plain" => plain = true,
                    "--ids" => ids = true,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for tokenize"))),
                }
            }
            let tokenizer = tokenizer.ok_or_else(|| Error::Config("tokenize needs --tokenizer".into()))?;
            let input = input.ok_or_else(|| Error::Config("tokenize needs --text or --file".into()))?;
            Ok(Command::Tokenize { tokenizer, input, chat, plain, ids })
        }
        "generate" => {
            let mut a = GenerateArgs {
                model: PathBuf::new(),
                prompt: String::new(),
                chat: false,
                think: false,
                tokens: 200,
                sampler: Sampler::greedy(),
                seed: 0,
                threads: rust_math::parallel::DEFAULT_THREADS,
                adapter: None,
                vocab: None,
                draft: 0,
                draft_model: None,
                kv: KvPrecision::F32,
            };
            let (mut model, mut prompt) = (None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--prompt" => prompt = Some(value()?),
                    "--chat" => a.chat = true,
                    "--think" => a.think = true,
                    "--tokens" => a.tokens = count(value()?)?,
                    "--temperature" => a.sampler.temperature = number(value()?)?,
                    "--top-k" => a.sampler.top_k = Some(count(value()?)?),
                    "--top-p" => a.sampler.top_p = Some(number(value()?)?),
                    "--threads" => a.threads = count(value()?)?,
                    "--adapter" => a.adapter = Some(PathBuf::from(value()?)),
                    "--vocab" => a.vocab = Some(PathBuf::from(value()?)),
                    "--draft" => a.draft = count(value()?)?,
                    "--draft-model" => a.draft_model = Some(PathBuf::from(value()?)),
                    "--kv-cache" => a.kv = kv_precision(&value()?)?,
                    "--seed" => a.seed = value()?.parse().map_err(|_| Error::Config(format!("{flag} needs a whole number")))?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for generate"))),
                }
            }
            a.model = model.ok_or_else(|| Error::Config("generate needs --model".into()))?;
            a.prompt = prompt.ok_or_else(|| Error::Config("generate needs --prompt".into()))?;
            if a.think && !a.chat {
                return Err(Error::Config("--think needs --chat".into()));
            }
            a.sampler.validate().map_err(|e| Error::Config(e.to_string()))?;
            check_draft(&mut a.draft, a.draft_model.is_some())?;
            Ok(Command::Generate(a))
        }
        "index" => {
            let (mut data, mut output) = (None, None);
            let (mut prefix, mut passage_chars, mut title_weight) = (crate::retrieve::PREFIX, crate::retrieve::PASSAGE_CHARS, crate::retrieve::TITLE_WEIGHT);
            let (mut key, mut title_key) = ("text".to_string(), "title".to_string());
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--data" => data = Some(PathBuf::from(value()?)),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    "--prefix" => prefix = count(value()?)?,
                    "--passage-chars" => passage_chars = count(value()?)?,
                    "--title-weight" => title_weight = count(value()?)?,
                    "--key" => key = value()?,
                    "--title-key" => title_key = value()?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for index"))),
                }
            }
            let data = data.ok_or_else(|| Error::Config("index needs --data".into()))?;
            if !matches!(data.extension().and_then(|e| e.to_str()), Some("jsonl" | "txt")) {
                return Err(Error::Config("index: --data must be a .jsonl or .txt file".into()));
            }
            if passage_chars == 0 {
                return Err(Error::Config("--passage-chars must be at least 1".into()));
            }
            if !(1..=1000).contains(&title_weight) {
                return Err(Error::Config("--title-weight must be 1 to 1000".into()));
            }
            let output = output.ok_or_else(|| Error::Config("index needs --output".into()))?;
            Ok(Command::Index { data, output, prefix, passage_chars, title_weight, key, title_key })
        }
        "search" => {
            let (mut docs, mut query, mut file, mut top, mut title_boost, mut docs_min) = (None, None, None, 3, None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--docs" => docs = Some(PathBuf::from(value()?)),
                    "--query" => query = Some(value()?),
                    "--file" => file = Some(PathBuf::from(value()?)),
                    "--top" => top = value()?.parse().map_err(|_| Error::Config("--top needs a whole number".into()))?,
                    "--title-boost" => title_boost = Some(parse_title_boost(&value()?)?),
                    "--docs-min" => docs_min = Some(parse_docs_min(&value()?)?),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for search"))),
                }
            }
            let docs = docs.ok_or_else(|| Error::Config("search needs --docs".into()))?;
            if query.is_some() == file.is_some() {
                return Err(Error::Config("search needs one of --query or --file".into()));
            }
            if top == 0 {
                return Err(Error::Config("--top must be at least 1".into()));
            }
            Ok(Command::Search { docs, query, file, top, title_boost, docs_min })
        }
        "chat" => {
            let mut a = ChatArgs::new("");
            let mut model = None;
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--system" => a.system = Some(value()?),
                    "--think" => a.think = true,
                    "--template" => a.template = Some(ChatTemplate::from_name(&value()?)?),
                    "--tokens" => a.tokens = count(value()?)?,
                    "--context" => a.context = count(value()?)?,
                    "--temperature" => a.temperature = Some(number(value()?)?),
                    "--top-k" => a.top_k = Some(count(value()?)?),
                    "--top-p" => a.top_p = Some(number(value()?)?),
                    "--repeat-penalty" => a.repeat_penalty = Some(number(value()?)?),
                    "--repeat-window" => a.repeat_window = count(value()?)?,
                    "--presence-penalty" => a.presence_penalty = number(value()?)?,
                    "--threads" => a.threads = count(value()?)?,
                    "--adapter" => a.adapter = Some(PathBuf::from(value()?)),
                    "--vocab" => a.vocab = Some(PathBuf::from(value()?)),
                    "--draft" => a.draft = count(value()?)?,
                    "--draft-model" => a.draft_model = Some(PathBuf::from(value()?)),
                    "--kv-cache" => a.kv = kv_precision(&value()?)?,
                    "--docs" => a.docs = Some(PathBuf::from(value()?)),
                    "--docs-top" => a.docs_top = count(value()?)?,
                    "--tools" => a.tools = parse_tools(&value()?)?,
                    "--title-boost" => a.title_boost = Some(parse_title_boost(&value()?)?),
                    "--docs-min" => a.docs_min = Some(parse_docs_min(&value()?)?),
                    "--seed" => a.seed = value()?.parse().map_err(|_| Error::Config(format!("{flag} needs a whole number")))?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for chat"))),
                }
            }
            a.model = model.ok_or_else(|| Error::Config("chat needs --model".into()))?;
            // the rest is checked before the (slow) loading of the model
            let (sampler, penalty) = a.sampling(&GenerationConfig::default());
            sampler.validate().map_err(|e| Error::Config(e.to_string()))?;
            if !(penalty.is_finite() && penalty > 0.0) {
                return Err(Error::Config(format!("--repeat-penalty must be positive, not {penalty}")));
            }
            if !a.presence_penalty.is_finite() {
                return Err(Error::Config(format!("--presence-penalty must be finite, not {}", a.presence_penalty)));
            }
            if a.tokens == 0 || a.context <= a.tokens {
                return Err(Error::Config("--tokens must be at least 1 and less than --context".into()));
            }
            check_draft(&mut a.draft, a.draft_model.is_some())?;
            check_docs(a.docs.is_some(), a.docs_top, rest)?;
            Ok(Command::Chat(a))
        }
        "bench" => {
            let mut plan = crate::bench::BenchPlan {
                prompts: vec![128, 512],
                contexts: vec![0, 1024],
                tokens: 32,
                repeat: 3,
                threads: vec![1, 4],
                sampler: Sampler::top_p(0.8, 0.7),
            };
            let (mut model, mut text, mut vocab, mut kv) = (None, None, None, KvPrecision::F32);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                let list = |s: String| -> Result<Vec<usize>> {
                    if s.is_empty() {
                        return Ok(Vec::new());
                    }
                    s.split(',').map(|v| v.trim().parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs comma-separated whole numbers, not {s:?}")))).collect()
                };
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--prompts" => plan.prompts = list(value()?)?,
                    "--contexts" => plan.contexts = list(value()?)?,
                    "--tokens" => plan.tokens = count(value()?)?,
                    "--repeat" => plan.repeat = count(value()?)?,
                    "--threads" => plan.threads = list(value()?)?,
                    "--text" => text = Some(PathBuf::from(value()?)),
                    "--temperature" => plan.sampler.temperature = number(value()?)?,
                    "--top-k" => plan.sampler.top_k = Some(count(value()?)?).filter(|&k| k > 0),
                    "--top-p" => plan.sampler.top_p = Some(number(value()?)?),
                    "--vocab" => vocab = Some(PathBuf::from(value()?)),
                    "--kv-cache" => kv = kv_precision(&value()?)?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for bench"))),
                }
            }
            plan.validate()?;
            let model = model.ok_or_else(|| Error::Config("bench needs --model".into()))?;
            Ok(Command::Bench(BenchArgs { model, plan, text, vocab, kv }))
        }
        "perplexity" => {
            let (mut model, mut file, mut context, mut max_tokens, mut threads, mut adapter, mut vocab) = (None, None, 256, None, 1, None, None);
            let (mut documents, mut kv) = (false, KvPrecision::F32);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--file" => file = Some(PathBuf::from(value()?)),
                    "--context" => context = count(value()?)?,
                    "--max-tokens" => max_tokens = Some(count(value()?)?),
                    "--threads" => threads = count(value()?)?,
                    "--adapter" => adapter = Some(PathBuf::from(value()?)),
                    "--vocab" => vocab = Some(PathBuf::from(value()?)),
                    "--documents" => documents = true,
                    "--kv-cache" => kv = kv_precision(&value()?)?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for perplexity"))),
                }
            }
            if context < 2 {
                return Err(Error::Config("--context must be at least 2".into()));
            }
            let model = model.ok_or_else(|| Error::Config("perplexity needs --model".into()))?;
            let file = file.ok_or_else(|| Error::Config("perplexity needs --file".into()))?;
            if documents && max_tokens.is_some() {
                return Err(Error::Config("--documents scores whole documents: leave out --max-tokens".into()));
            }
            Ok(Command::Perplexity { model, file, context, max_tokens, threads, adapter, vocab, documents, kv })
        }
        "eval" => {
            let mut a = EvalArgs::new("", "");
            let (mut model, mut file) = (None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--file" => file = Some(PathBuf::from(value()?)),
                    "--system" => a.system = value()?,
                    "--template" => a.template = Some(ChatTemplate::from_name(&value()?)?),
                    "--tokens" => a.tokens = count(value()?)?,
                    "--repeat-penalty" => a.repeat_penalty = number(value()?)?,
                    "--presence-penalty" => a.presence_penalty = number(value()?)?,
                    "--temperature" => a.sampler.temperature = number(value()?)?,
                    "--top-k" => a.sampler.top_k = Some(count(value()?)?).filter(|&k| k > 0),
                    "--top-p" => a.sampler.top_p = Some(number(value()?)?),
                    "--seed" => a.seed = value()?.parse().map_err(|_| Error::Config(format!("{flag} needs a whole number")))?,
                    "--threads" => a.threads = count(value()?)?,
                    "--adapter" => a.adapter = Some(PathBuf::from(value()?)),
                    "--vocab" => a.vocab = Some(PathBuf::from(value()?)),
                    "--verbose" => a.verbose = true,
                    "--draft" => a.draft = count(value()?)?,
                    "--draft-model" => a.draft_model = Some(PathBuf::from(value()?)),
                    "--kv-cache" => a.kv = kv_precision(&value()?)?,
                    "--docs" => a.docs = Some(PathBuf::from(value()?)),
                    "--docs-top" => a.docs_top = count(value()?)?,
                    "--tools" => a.tools = parse_tools(&value()?)?,
                    "--title-boost" => a.title_boost = Some(parse_title_boost(&value()?)?),
                    "--docs-min" => a.docs_min = Some(parse_docs_min(&value()?)?),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for eval"))),
                }
            }
            a.model = model.ok_or_else(|| Error::Config("eval needs --model".into()))?;
            a.file = file.ok_or_else(|| Error::Config("eval needs --file".into()))?;
            if a.tokens == 0 {
                return Err(Error::Config("--tokens must be at least 1".into()));
            }
            if !(a.repeat_penalty.is_finite() && a.repeat_penalty > 0.0) {
                return Err(Error::Config(format!("--repeat-penalty must be positive, not {}", a.repeat_penalty)));
            }
            if !a.presence_penalty.is_finite() {
                return Err(Error::Config(format!("--presence-penalty must be finite, not {}", a.presence_penalty)));
            }
            a.sampler.validate().map_err(|e| Error::Config(e.to_string()))?;
            check_draft(&mut a.draft, a.draft_model.is_some())?;
            check_docs(a.docs.is_some(), a.docs_top, rest)?;
            Ok(Command::Eval(a))
        }
        "finetune" => {
            let (mut model, mut data, mut out, mut resume, mut template) = (None, None, None, None, None);
            let (mut rank, mut alpha, mut targets) = (8, 16.0, vec![LoraTarget::Q, LoraTarget::V]);
            let (mut max_len, mut threads) = (256, rust_math::parallel::DEFAULT_THREADS);
            let mut o = TrainOptions {
                steps: 500,
                batch: 8,
                micro_tokens: 256,
                lr: 2e-4,
                warmup: 10,
                weight_decay: 0.01,
                clip: 1.0,
                seed: 0,
                valid: 64,
                eval_interval: 50,
                save_interval: 25,
            };
            let mut fixed = Vec::new();
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--data" => data = Some(PathBuf::from(value()?)),
                    "--resume" => resume = Some(PathBuf::from(value()?)),
                    "--template" => template = Some(ChatTemplate::from_name(&value()?)?),
                    "--max-len" => max_len = count(value()?)?,
                    "--threads" => threads = count(value()?)?,
                    _ => {
                        fixed.push(flag.clone());
                        match flag.as_str() {
                            "--out" => out = Some(PathBuf::from(value()?)),
                            "--rank" => rank = count(value()?)?,
                            "--alpha" => alpha = number(value()?)?,
                            "--targets" => targets = LoraSpec::parse_targets(&value()?)?,
                            "--steps" => o.steps = count(value()?)?,
                            "--batch" => o.batch = count(value()?)?,
                            "--micro-tokens" => o.micro_tokens = count(value()?)?,
                            "--lr" => o.lr = number(value()?)?,
                            "--warmup" => o.warmup = count(value()?)?,
                            "--valid" => o.valid = count(value()?)?,
                            "--eval-interval" => o.eval_interval = count(value()?)?,
                            "--save-interval" => o.save_interval = count(value()?)?,
                            "--seed" => o.seed = value()?.parse().map_err(|_| Error::Config(format!("{flag} needs a whole number")))?,
                            other => return Err(Error::Config(format!("unknown flag {other:?} for finetune"))),
                        }
                    }
                }
            }
            if let (Some(_), Some(flag)) = (&resume, fixed.first()) {
                return Err(Error::Config(format!("{flag} cannot be given with --resume")));
            }
            let spec = LoraSpec::new(rank, alpha, &targets)?;
            o.validate()?;
            let model = model.ok_or_else(|| Error::Config("finetune needs --model".into()))?;
            let data = data.ok_or_else(|| Error::Config("finetune needs --data".into()))?;
            let is_resume = resume.is_some();
            let out = resume.or(out).ok_or_else(|| Error::Config("finetune needs --out or --resume".into()))?;
            Ok(Command::Finetune(FinetuneArgs { model, data, out, resume: is_resume, spec, options: o, max_len, template, threads }))
        }
        other => Err(Error::Config(format!("unknown command {other:?}; see `rustllm help`"))),
    }
}

/// The CPU engine `rustllm` runs a model on: the default `Qwen3` forward pass, or the graph
/// engine ([`crate::graph`], SPEC §5i).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineChoice {
    /// [`Cpu`].
    #[default]
    Default,
    /// [`crate::graph::GraphCpu`].
    Graph,
}

/// Takes `--engine default|graph` out of the arguments (anywhere), for the program's `main`.
///
/// # Errors
/// [`Error::Config`] for another value, a missing value, or the flag given twice.
pub fn split_engine(args: &[String]) -> Result<(Vec<String>, EngineChoice)> {
    let (rest, choice) = split_flag(args, "--engine", &[("default", EngineChoice::Default), ("graph", EngineChoice::Graph)])?;
    Ok((rest, choice.unwrap_or_default()))
}

/// Takes `flag VALUE` out of the arguments (anywhere): the other arguments in order, and the
/// value of `choices` that `VALUE` names (`None` when the flag is absent). Shared by the
/// process-wide flags ([`split_engine`], [`split_load`]).
///
/// # Errors
/// [`Error::Config`] for a missing or unknown value, or the flag given twice.
fn split_flag<T: Copy>(args: &[String], flag: &str, choices: &[(&str, T)]) -> Result<(Vec<String>, Option<T>)> {
    let names = choices.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(" or ");
    let (mut rest, mut choice) = (Vec::with_capacity(args.len()), None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a != flag {
            rest.push(a.clone());
            continue;
        }
        let v = it.next().ok_or_else(|| Error::Config(format!("{flag} needs a value: {names}")))?;
        let Some(&(_, c)) = choices.iter().find(|(n, _)| n == v) else {
            return Err(Error::Config(format!("{flag} must be {names}, not {v:?}")));
        };
        if choice.replace(c).is_some() {
            return Err(Error::Config(format!("{flag} given twice")));
        }
    }
    Ok((rest, choice))
}

/// Takes `--load mmap|read` out of the arguments (anywhere), for the program's `main`:
/// `true` for `mmap` (pass it to [`crate::rglm::set_mapping`]).
///
/// # Errors
/// [`Error::Config`] for a missing or unknown value, or the flag given twice.
pub fn split_load(args: &[String]) -> Result<(Vec<String>, bool)> {
    let (rest, choice) = split_flag(args, "--load", &[("mmap", true), ("read", false)])?;
    Ok((rest, choice.unwrap_or(false)))
}

/// [`run`] on the chosen engine.
///
/// # Errors
/// As [`run_with`].
pub fn run_on(cmd: Command, out: &mut dyn Write, engine: EngineChoice) -> Result<()> {
    match engine {
        EngineChoice::Default => run(cmd, out),
        EngineChoice::Graph => run_with(cmd, out, &crate::graph::GraphCpu),
    }
}

/// Runs `cmd`, writing its output to `out`.
///
/// # Errors
/// Errors from opening, validating or converting files; [`Error::Io`] if writing to
/// `out` fails.
pub fn run(cmd: Command, out: &mut dyn Write) -> Result<()> {
    run_with(cmd, out, &Cpu)
}

/// [`run`] with `generate` and `chat` on `backend` (every other command runs on the CPU).
///
/// # Errors
/// As [`run`], and the backend's errors.
pub fn run_with(cmd: Command, out: &mut dyn Write, backend: &dyn Backend) -> Result<()> {
    match cmd {
        Command::Help => write!(out, "{USAGE}")?,
        Command::Calibrate { model, file, output, context, max_tokens, threads } => {
            rust_math::parallel::set_num_threads(threads);
            let rglm = Rglm::open(&model)?;
            let tok = Tokenizer::from_model_path(&model)?;
            let m = Qwen3::load(&rglm)?;
            let mut ids = tok.encode(&std::fs::read_to_string(&file)?, AddedTokens::AsText);
            if let Some(n) = max_tokens {
                ids.truncate(n);
            }
            if ids.is_empty() {
                return Err(Error::Config("the text is empty".into()));
            }
            let mut stats = ActivationStats::new(m.config());
            let start = std::time::Instant::now();
            // as the model runs in use: after the BOS token if the tokenizer has one (Llama)
            let bos = tok.bos_token();
            let text_per_window = if bos.is_some() { context.saturating_sub(1).max(1) } else { context };
            let mut done = 0;
            for chunk in ids.chunks(text_per_window) {
                let window: Vec<u32> = bos.into_iter().chain(chunk.iter().copied()).collect();
                m.forward_stats(&window, &mut m.new_cache(), &mut stats)?;
                done += chunk.len();
                writeln!(out, "{done} of {} tokens", ids.len())?;
                out.flush()?;
            }
            stats.save(&output, rglm.meta("config.json").unwrap_or_default())?;
            writeln!(out, "wrote {}: {} tokens in {:.1?}", output.display(), stats.tokens(), start.elapsed())?;
        }
        Command::Quantize { model, q4, stats, output } => {
            let rglm = Rglm::open(&model)?;
            let text = rglm.meta("config.json").ok_or_else(|| Error::Config(format!("{} does not contain config.json", model.display())))?;
            let config = crate::qwen3::Qwen3Config::from_json(text)?;
            let stats = stats.map(|p| ActivationStats::load(&p, &config)).transpose()?;
            let r = quantize(&rglm, &config, stats.as_ref(), &q4, &output)?;
            let how = if stats.is_some() { "calibrated" } else { "plain" };
            writeln!(out, "wrote {}: {} tensors, {} re-quantised to Q4 ({how}), {}", output.display(), r.tensors, r.taken, human_bytes(r.bytes))?;
        }
        Command::Vocab { model, files, limit, output } => {
            let tok = Tokenizer::from_model_path(&model)?;
            let mut counts = TokenCounts::new(tok.len());
            for f in &files {
                counts.add_text(&tok, &std::fs::read_to_string(f)?);
            }
            let v = choose(&tok, &counts, limit)?;
            let tmp = crate::convert::temp_path(&output);
            std::fs::write(&tmp, v.to_json()).and_then(|()| std::fs::rename(&tmp, &output)).inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
            writeln!(
                out,
                "wrote {}: {} of {} tokens, covering {:.3}% of {} corpus tokens",
                output.display(),
                v.ids.len(),
                tok.len(),
                100.0 * v.coverage,
                v.tokens
            )?;
        }
        Command::Mix { base, with, take, output } => {
            let r = mix(&Rglm::open(&base)?, &Rglm::open(&with)?, &take, &output)?;
            writeln!(out, "wrote {}: {} tensors, {} taken from {}, {}", output.display(), r.tensors, r.taken, with.display(), human_bytes(r.bytes))?;
        }
        Command::Convert { input, output, target, skip, q4 } => {
            let checkpoint = Checkpoint::open(&input)?;
            let mut metadata = Vec::new();
            if let Some(dir) = checkpoint.directory() {
                for name in MODEL_FILES {
                    let file = dir.join(name);
                    if file.is_file() {
                        metadata.push((name.to_string(), std::fs::read_to_string(file)?));
                    }
                }
            }
            let options = Options { target, skip_prefixes: skip, metadata, q4 };
            let r = convert::convert(&checkpoint, &output, &options)?;
            writeln!(
                out,
                "wrote {}: {} tensors ({} skipped), {} parameters, {}",
                output.display(),
                r.tensors,
                r.skipped,
                r.elements,
                human_bytes(r.bytes)
            )?;
        }
        Command::Inspect { path, tensors } => inspect(&path, tensors, out)?,
        Command::Generate(a) => generate(&a, out, backend)?,
        Command::Bench(a) => bench(&a, out, backend)?,
        Command::Chat(a) => chat_with(&a, &mut std::io::stdin().lock(), out, backend)?,
        Command::Finetune(a) => finetune(&a, out)?,
        Command::Eval(a) => eval_with(&a, out, backend)?,
        Command::Index { data, output, prefix, passage_chars, title_weight, key, title_key } => index(&data, &output, prefix, passage_chars, title_weight, &key, &title_key, out)?,
        Command::Search { docs, query, file, top, title_boost, docs_min } => search(&docs, query.as_deref(), file.as_deref(), top, title_boost, docs_min, out)?,
        Command::Perplexity { model, file, context, max_tokens, threads, adapter, vocab, documents, kv } => {
            rust_math::parallel::set_num_threads(threads);
            let tok = Tokenizer::from_model_path(&model)?;
            let mut m = load_model(&Rglm::open(&model)?, adapter.as_deref(), vocab.as_deref())?;
            m.set_kv_precision(kv);
            if documents {
                return document_perplexity(&tok, &m, &std::fs::read_to_string(file)?, context, out);
            }
            let mut ids = tok.encode(&std::fs::read_to_string(file)?, AddedTokens::AsText);
            // With a BOS token (Llama) every window starts with it and all its text tokens
            // are scored; without, the first token of each window is not scored.
            let bos = tok.bos_token();
            let text_per_window = if bos.is_some() { context - 1 } else { context };
            if let Some(n) = max_tokens {
                ids.truncate(if bos.is_some() { n } else { n + n.div_ceil(context - 1) });
            }
            let vocab = m.config().vocab_size;
            let (mut nll, mut scored, mut outside) = (0.0f64, 0usize, 0usize);
            let start = std::time::Instant::now();
            let windows = ids.chunks(text_per_window).map(|chunk| bos.into_iter().chain(chunk.iter().copied()).collect::<Vec<u32>>());
            for window in windows.filter(|w| w.len() >= 2) {
                let window = window.as_slice();
                let logits = m.forward_all(window, &mut m.new_cache())?;
                for (i, &target) in window.iter().enumerate().skip(1) {
                    let row = &logits[(i - 1) * vocab..i * vocab];
                    if row[target as usize] == f32::NEG_INFINITY {
                        outside += 1; // not in the output vocabulary: cannot be produced
                        continue;
                    }
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = max + row.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
                    nll += lse - row[target as usize] as f64;
                    scored += 1;
                }
            }
            if scored == 0 {
                return Err(Error::Config("the text is too short to score".into()));
            }
            let mean = nll / scored as f64;
            let skipped = if outside > 0 { format!(" ({outside} outside the output vocabulary, not scored)") } else { String::new() };
            writeln!(
                out,
                "{scored} tokens scored{skipped} in {:.1?}: mean NLL {mean:.4} nats, perplexity {:.3}",
                start.elapsed(),
                mean.exp()
            )?;
        }
        Command::Tokenize { tokenizer, input, chat, plain, ids } => {
            let start = std::time::Instant::now();
            let tok = Tokenizer::from_model_path(&tokenizer)?;
            let loaded = start.elapsed();
            let text = match input {
                Input::Text(t) => t,
                Input::File(f) => std::fs::read_to_string(f)?,
            };
            let template = if chat { Some(detect_template(&tokenizer)?) } else { None };
            let start = std::time::Instant::now();
            let (text, encoded) = match template {
                // only the template's own control tokens become control tokens
                Some(t) => {
                    let messages = [Message::new(Role::User, text)];
                    (t.render(&messages, true, false), t.encode(&tok, &messages, true, false))
                }
                None => {
                    let mode = if plain { AddedTokens::AsText } else { AddedTokens::Recognise };
                    let encoded = tok.encode(&text, mode);
                    (text, encoded)
                }
            };
            let took = start.elapsed();
            let chars = text.chars().count();
            writeln!(
                out,
                "{} tokens for {chars} characters ({:.2} characters per token); vocabulary {}; loaded in {:.2?}, encoded in {:.2?}",
                encoded.len(),
                chars as f64 / encoded.len().max(1) as f64,
                tok.len(),
                loaded,
                took
            )?;
            if ids || encoded.len() <= 100 {
                writeln!(out, "ids: {encoded:?}")?;
                let pieces: Vec<String> = encoded.iter().map(|&id| String::from_utf8_lossy(tok.token_bytes(id).unwrap_or_default()).into_owned()).collect();
                writeln!(out, "pieces: {pieces:?}")?;
            }
            let round_trip = tok.decode(&encoded, false)? == crate::unicode::nfc(&text);
            writeln!(out, "decode(encode(text)) == NFC(text): {round_trip}")?;
        }
    }
    Ok(())
}

/// The chat template of the model at `path`: a model directory, an `.rglm` file, or (for a
/// bare `tokenizer.json`) Qwen3.
fn detect_template(path: &Path) -> Result<ChatTemplate> {
    if path.is_dir() {
        let read = |name: &str| std::fs::read_to_string(path.join(name)).ok();
        let (jinja, config) = (read("chat_template.jinja"), read("tokenizer_config.json"));
        return ChatTemplate::detect(|name| match name {
            "chat_template.jinja" => jinja.as_deref(),
            "tokenizer_config.json" => config.as_deref(),
            _ => None,
        });
    }
    if crate::rglm::is_rglm(path) {
        let file = Rglm::open(path)?;
        return ChatTemplate::detect(|name| file.meta(name));
    }
    Ok(ChatTemplate::default())
}

fn bench(a: &BenchArgs, out: &mut dyn Write, backend: &dyn Backend) -> Result<()> {
    use crate::bench;
    let start = std::time::Instant::now();
    let file = Rglm::open(&a.model)?;
    let tok = Tokenizer::from_model_path(&a.model)?;
    let mut model = backend.load(&file, None, a.vocab.as_deref())?;
    model.set_kv_precision(a.kv)?;
    let c = model.config();
    tok.check_embeddings(c.vocab_size)?;
    let loaded = start.elapsed();
    let text = match &a.text {
        Some(path) => std::fs::read_to_string(path)?,
        None => BENCH_TEXT.to_string(),
    };
    let need = a.plan.prompt_tokens_needed();
    let mut ids = tok.encode_document(&text);
    if ids.is_empty() {
        return Err(Error::Config("the prompt text is empty".into()));
    }
    if a.text.is_none() {
        let once = tok.encode(&text, AddedTokens::AsText);
        while ids.len() < need {
            ids.extend_from_slice(&once);
        }
    }
    let kv = bench::kv_bytes_per_position(c) / if a.kv == KvPrecision::Bf16 { 2 } else { 1 };
    writeln!(out, "# {}; {} at load, threads per row {:?}; loaded in {loaded:.1?}; rss {}; simd {}", a.model.display(), backend.describe(), a.plan.threads, bench::current_rss().map_or("-".into(), |b| format!("{:.0} MB", b as f64 / 1e6)), rust_math::simd::backend())?;
    let contexts: Vec<String> = a.plan.contexts.iter().map(|&n| format!("{n}: {:.1} MB", (n.max(1) + a.plan.tokens) as f64 * kv as f64 / 1e6)).collect();
    writeln!(out, "# {:?} KV cache {:.1} KB per position; decode rows hold {}", a.kv, kv as f64 / 1e3, if contexts.is_empty() { "-".into() } else { contexts.join(", ") })?;
    writeln!(out, "# sampler {:?}; {} rounds; peak memory reset per row: {}", a.plan.sampler, a.plan.repeat, bench::reset_peak_rss())?;
    writeln!(out, "{}", bench::HEADER)?;
    let rows = a.plan.run(model.as_ref(), &ids, tok.len().min(c.vocab_size), &mut |r| {
        writeln!(out, "{}", bench::format_row(r))?;
        out.flush()?;
        Ok(())
    })?;
    write!(out, "{}", bench::summary(&rows))?;
    Ok(())
}

fn generate(a: &GenerateArgs, out: &mut dyn Write, backend: &dyn Backend) -> Result<()> {
    rust_math::parallel::set_num_threads(a.threads);
    let start = std::time::Instant::now();
    let file = Rglm::open(&a.model)?;
    let tok = Tokenizer::from_model_path(&a.model)?;
    // a GPU backend copies the weights to the device here
    let mut model = backend.load(&file, a.adapter.as_deref(), a.vocab.as_deref())?;
    model.set_kv_precision(a.kv)?;
    tok.check_embeddings(model.config().vocab_size)?;
    let loaded = start.elapsed();
    let ids = if a.chat {
        // Only the template's own control tokens are recognised, none in the user's text.
        ChatTemplate::detect(|name| file.meta(name))?.encode(&tok, &[Message::new(Role::User, a.prompt.as_str())], true, a.think)
    } else {
        tok.encode_document(&a.prompt)
    };
    if ids.is_empty() {
        return Err(Error::Config("the prompt is empty".into()));
    }
    if a.draft > 0 && model.config().delta_net.is_some() {
        return Err(Error::Config("speculative decoding does not support models with DeltaNet layers (Qwen3.5)".into()));
    }
    let stops = generation_config(&file)?.stop_tokens(&tok);
    let start = std::time::Instant::now();
    let draft_model = a.draft_model.as_deref().map(|p| load_draft(p, &file, a.vocab.as_deref())).transpose()?;
    let mut engine = model.engine(ids.len() + a.tokens)?;
    let loaded = loaded + start.elapsed();
    let start = std::time::Instant::now();
    let logits = engine.forward(&ids)?;
    let prefill = start.elapsed();
    let mut rng = Rng::new(a.seed);
    let mut stream = Utf8Stream::new();
    let start = std::time::Instant::now();
    let setup = DecodeSetup { vocab: tok.len(), max_tokens: a.tokens, stops: &stops };
    let mut lookup = PromptLookup::new(a.draft);
    let mut from_model = match &draft_model {
        Some(m) => Some(ModelDraft::new(Box::new(CpuEngine::with_context(m, ids.len() + a.tokens)), a.draft, tok.len())?),
        None => None,
    };
    let drafter: Option<&mut dyn Drafter> = match &mut from_model {
        Some(m) => Some(m),
        None if a.draft > 0 => Some(&mut lookup),
        None => None,
    };
    let mut choose = |logits: &mut [f32], _: &[u32]| -> Result<u32> { Ok(a.sampler.sample(logits, &mut rng).map_err(|e| Error::Config(e.to_string()))? as u32) };
    let mut on_token = |next: u32| -> Result<()> {
        write!(out, "{}", stream.push(tok.token_bytes(next).unwrap_or_default()))?;
        out.flush()?;
        Ok(())
    };
    let mut cached = ids.clone();
    let (produced, _, drafts) = if a.tokens == 0 {
        (Vec::new(), Finish::Length, DraftStats::default())
    } else {
        decode(engine.as_mut(), &mut cached, logits, &setup, drafter, &mut choose, &mut on_token)?
    };
    let produced = produced.len();
    writeln!(out, "{}", stream.finish())?;
    let took = start.elapsed().as_secs_f64();
    eprintln!(
        "[{}; loaded in {loaded:.1?}; prompt {} tokens in {prefill:.2?}; {produced} tokens in {took:.2}s, {:.2} tokens/s{}]",
        backend.describe(),
        ids.len(),
        produced as f64 / took.max(1e-9),
        if drafts.drafted > 0 {
            format!("; {} of {} draft tokens kept in {} calls, drafting {:.2?}", drafts.accepted, drafts.drafted, drafts.calls, drafts.drafting)
        } else {
            String::new()
        }
    );
    Ok(())
}

/// `perplexity --documents`: each document (text between blank lines) after the BOS token
/// (else `"\n"`), in pieces of `context / 2` tokens, each piece after up to `context` tokens
/// in all, as `rust_gpt::eval::evaluate_text` scores (`rustgpt eval --text`).
fn document_perplexity(tok: &Tokenizer, m: &Qwen3, text: &str, context: usize, out: &mut dyn Write) -> Result<()> {
    let opening: Vec<u32> = match tok.bos_token() {
        Some(id) => vec![id],
        None => tok.encode("\n", AddedTokens::AsText),
    };
    let vocab = m.config().vocab_size;
    let (mut nll, mut scored, mut outside, mut chars, mut docs) = (0.0f64, 0usize, 0usize, 0usize, 0usize);
    let start_time = std::time::Instant::now();
    let text = text.replace("\r\n", "\n");
    for doc in text.split("\n\n").map(|d| d.trim_matches('\n')).filter(|d| !d.is_empty()) {
        let ids = tok.encode(doc, AddedTokens::AsText);
        docs += 1;
        chars += doc.chars().count();
        let step = (context / 2).max(1);
        let mut start = 0;
        while start < ids.len() {
            let end = (start + step).min(ids.len());
            let before: &[u32] = if start == 0 { &opening } else { &ids[start.saturating_sub(context - (end - start))..start] };
            let input: Vec<u32> = before.iter().chain(&ids[start..end]).copied().collect();
            let logits = m.forward_all(&input, &mut m.new_cache())?;
            for i in before.len()..input.len() {
                let row = &logits[(i - 1) * vocab..i * vocab];
                let target = input[i] as usize;
                if row[target] == f32::NEG_INFINITY {
                    outside += 1;
                    continue;
                }
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = max + row.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
                nll += lse - row[target] as f64;
                scored += 1;
            }
            start = end;
        }
    }
    if scored == 0 {
        return Err(Error::Config("the text has no tokens to score".into()));
    }
    let skipped = if outside > 0 { format!(" ({outside} outside the output vocabulary, not scored: nats/char is too low)") } else { String::new() };
    writeln!(
        out,
        "{docs} documents, {chars} chars, {scored} tokens scored{skipped} in {:.1?}: {:.4} nats/token (perplexity {:.3}), {:.4} nats/char ({:.4} bits/char), {:.3} chars/token",
        start_time.elapsed(),
        nll / scored as f64,
        (nll / scored as f64).exp(),
        nll / chars as f64,
        nll / chars as f64 / std::f64::consts::LN_2,
        chars as f64 / scored as f64
    )?;
    Ok(())
}

/// Loads a model, with an adapter and an output vocabulary if they are given.
fn load_model(file: &Rglm, adapter: Option<&Path>, vocab: Option<&Path>) -> Result<Qwen3> {
    crate::session::load_qwen3(file, adapter, vocab)
}

fn finetune(a: &FinetuneArgs, out: &mut dyn Write) -> Result<()> {
    rust_math::parallel::set_num_threads(a.threads);
    let state = state_path(&a.out);
    let saved = if a.resume {
        Some(SavedRun::open(&state)?)
    } else if state.exists() || a.out.exists() {
        return Err(Error::Config(format!("{} or its .state already exists; use --resume, or remove them", a.out.display())));
    } else {
        None
    };
    let file = Rglm::open(&a.model)?;
    let template = match a.template {
        Some(t) => t,
        None => ChatTemplate::detect(|name| file.meta(name))?,
    };
    let tok = Tokenizer::from_model_path(&a.model)?;
    let data = parse_examples(&std::fs::read_to_string(&a.data)?, &tok, template, a.max_len)?;
    writeln!(out, "{} examples ({} too long, {} empty)", data.examples.len(), data.too_long, data.empty)?;
    let model = Qwen3::load(&file)?;
    if model.config().delta_net.is_some() {
        return Err(Error::Config("fine-tuning supports Qwen3 and Llama only".into()));
    }
    let base = Base::new(model);
    let mut trainer = match &saved {
        Some(s) => Trainer::resume(&file, base, data.examples, s)?,
        None => Trainer::new(&file, base, data.examples, a.spec.clone(), a.options.clone())?,
    };
    let (train, valid) = trainer.sizes();
    let parameters = trainer.adapter().num_parameters();
    writeln!(out, "{train} for training, {valid} for validation; {parameters} trainable parameters; at step {}", trainer.step())?;
    trainer.run(&a.out, &mut |event| {
        match event {
            Event::Step { step, loss, grad_norm, tokens, took } => writeln!(
                out,
                "step {step}: loss {loss:.4}, gradient norm {grad_norm:.3}, {tokens} tokens in {:.1}s",
                took.as_secs_f64()
            )?,
            Event::Validation { step, loss } => writeln!(out, "step {step}: validation loss {loss:.4} (perplexity {:.2})", loss.exp())?,
            Event::Saved { step } => writeln!(out, "step {step}: saved")?,
        }
        out.flush()?;
        Ok(())
    })?;
    writeln!(out, "wrote {}", a.out.display())?;
    Ok(())
}

/// Room for the system message and a question, beside the reply.
const EVAL_PROMPT_ROOM: usize = 512;
/// Extra prompt room per retrieved passage (`eval --docs`).
const DOCS_ROOM: usize = 512;
/// Prompt tokens set aside in `eval` for the tool definitions.
const TOOLS_ROOM: usize = 256;
/// Prompt tokens set aside in `eval` for one tool result.
const TOOL_RESULT_ROOM: usize = 64;

/// Runs `index`: reads the documents and writes the BM25 index.
///
/// # Errors
/// [`Error::Format`] (starting with the path) for an invalid JSONL line or a missing field;
/// [`Error::Io`]; the errors of [`crate::retrieve::build`].
#[allow(clippy::too_many_arguments)]
pub fn index(data: &Path, output: &Path, prefix: usize, passage_chars: usize, title_weight: usize, key: &str, title_key: &str, out: &mut dyn Write) -> Result<()> {
    use rust_gpt::dataset::json;
    let start = std::time::Instant::now();
    let documents: Vec<(String, String)> = if data.extension().and_then(|e| e.to_str()) == Some("jsonl") {
        let reader = std::io::BufReader::new(std::fs::File::open(data)?);
        let mut docs = Vec::new();
        for (n, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let bad = |what: String| Error::Format(format!("{}: line {}: {what}", data.display(), n + 1));
            let value = json::parse(&line).map_err(&bad)?;
            let text = value.get(key).and_then(|v| v.as_str()).ok_or_else(|| bad(format!("no string field {key:?}")))?;
            let title = value.get(title_key).and_then(|v| v.as_str()).unwrap_or("");
            docs.push((title.to_string(), text.to_string()));
        }
        docs
    } else {
        std::fs::read_to_string(data)?
            .replace("\r\n", "\n")
            .split("\n\n")
            .map(|d| d.trim_matches('\n'))
            .filter(|d| !d.is_empty())
            .map(|d| {
                let (title, text) = d.split_once('\n').unwrap_or((d, ""));
                (title.to_string(), text.to_string())
            })
            .collect()
    };
    let stats = crate::retrieve::build(documents, output, prefix, passage_chars, title_weight)?;
    writeln!(
        out,
        "wrote {}: {} documents → {} passages, {} terms (prefix {prefix}, title weight {title_weight}), {} in {:.1?}",
        output.display(),
        stats.documents,
        stats.passages,
        stats.terms,
        human_bytes(stats.bytes),
        start.elapsed()
    )?;
    Ok(())
}

/// Runs `search`: the best passages for one query, or the answer hit rate over a question file.
///
/// # Errors
/// [`Error::Format`] for a bad index or question file; [`Error::Io`].
pub fn search(docs: &Path, query: Option<&str>, file: Option<&Path>, top: usize, title_boost: Option<f64>, docs_min: Option<f64>, out: &mut dyn Write) -> Result<()> {
    let index = open_docs(Some(docs), title_boost, docs_min)?.expect("a path was given");
    if let Some(q) = query {
        for (i, h) in index.search(q, top)?.iter().enumerate() {
            writeln!(out, "[{}] {:.2} ({:.2}) {}: {}", i + 1, h.score, h.matched, h.title, h.text)?;
        }
        return Ok(());
    }
    let path = file.expect("parse gives --query or --file");
    let items = parse_items(&std::fs::read_to_string(path)?).map_err(|e| match e {
        Error::Format(m) => Error::Format(format!("{}: {m}", path.display())),
        other => other,
    })?;
    let start = std::time::Instant::now();
    let mut categories: Vec<(String, usize, usize)> = Vec::new();
    for item in &items {
        let hits = index.search(&item.question, top)?;
        let joined: String = hits.iter().map(|h| format!("{}\n{}\n", h.title, h.text)).collect();
        let hit = item.answers.iter().any(|w| crate::eval::contains_word(&joined, w));
        let titles: Vec<String> = hits.iter().map(|h| format!("{} {:.2}", h.title, h.matched)).collect();
        writeln!(out, "{} {} | {}", if hit { "+" } else { "-" }, item.question, titles.join(" | "))?;
        match categories.iter_mut().find(|c| c.0 == item.category) {
            Some(c) => {
                c.1 += usize::from(hit);
                c.2 += 1;
            }
            None => categories.push((item.category.clone(), usize::from(hit), 1)),
        }
    }
    for (c, hit, n) in &categories {
        writeln!(out, "{c}: {hit}/{n}")?;
    }
    let total: usize = categories.iter().map(|c| c.1).sum();
    writeln!(
        out,
        "answer in the top {top} passages: {total} of {} questions ({} passages, prefix {}, title weight {}, title boost {}, lowest match {}; {:.1?})",
        items.len(),
        index.passages(),
        index.prefix(),
        index.title_weight(),
        index.title_boost(),
        index.min_match(),
        start.elapsed()
    )?;
    Ok(())
}

/// Runs `eval`: one line per question, then the summary.
///
/// # Errors
/// [`Error::Format`] (starting with the file's path) for a bad question file; errors from
/// opening the model and from the options; [`Error::Config`] if a question does not fit;
/// [`Error::Io`] from `out`.
pub fn eval(a: &EvalArgs, out: &mut dyn Write) -> Result<()> {
    eval_with(a, out, &Cpu)
}

/// [`eval`] with the model on `backend` (a draft model stays on the CPU).
///
/// # Errors
/// As [`eval`], and the backend's errors.
pub fn eval_with(a: &EvalArgs, out: &mut dyn Write, backend: &dyn Backend) -> Result<()> {
    let items = parse_items(&std::fs::read_to_string(&a.file)?).map_err(|e| match e {
        Error::Format(m) => Error::Format(format!("{}: {m}", a.file.display())),
        other => other,
    })?;
    rust_math::parallel::set_num_threads(a.threads);
    let start = std::time::Instant::now();
    let file = Rglm::open(&a.model)?;
    let template = match a.template {
        Some(t) => t,
        None => ChatTemplate::detect(|name| file.meta(name))?,
    };
    let tok = Tokenizer::from_model_path(&a.model)?;
    let docs = open_docs(a.docs.as_deref(), a.title_boost, a.docs_min)?;
    let mut model = backend.load(&file, a.adapter.as_deref(), a.vocab.as_deref())?;
    model.set_kv_precision(a.kv)?;
    let room = EVAL_PROMPT_ROOM + if docs.is_some() { DOCS_ROOM * a.docs_top } else { 0 };
    // every tool round adds a reply and a short result to the prompt
    let rounds = if a.tools.is_empty() { 0 } else { crate::session::MAX_TOOL_ROUNDS };
    let room = room + rounds * (a.tokens + TOOL_RESULT_ROOM) + if a.tools.is_empty() { 0 } else { TOOLS_ROOM };
    let context = (a.tokens + room).min(model.config().max_position_embeddings);
    let options = ChatOptions {
        template,
        // with tools and the default instruction, the instruction to use them
        system: Some(if !a.tools.is_empty() && a.system == EVAL_SYSTEM { crate::tools::SYSTEM.to_string() } else { a.system.clone() }).filter(|s| !s.is_empty()),
        think: false,
        max_reply: a.tokens,
        context,
        sampler: a.sampler,
        repetition_penalty: a.repeat_penalty as f32,
        penalty_window: a.tokens,
        presence_penalty: a.presence_penalty as f32,
        stops: generation_config(&file)?.stop_tokens(&tok),
        seed: a.seed,
        draft: a.draft,
        tools: a.tools.clone(),
    };
    let draft_model = a.draft_model.as_deref().map(|p| load_draft(p, &file, a.vocab.as_deref())).transpose()?;
    let mut session = ChatSession::with_engine(model.config(), &tok, options, model.engine(context)?)?;
    if let Some(m) = &draft_model {
        session.set_draft_engine(Box::new(CpuEngine::with_context(m, context)))?;
    }
    let s = &a.sampler;
    writeln!(
        out,
        "{} questions; loaded in {:.1?}; {}; {template:?} template; temperature {}, top-k {}, top-p {}, presence penalty {}, seed {}",
        items.len(),
        start.elapsed(),
        backend.describe(),
        s.temperature,
        s.top_k.unwrap_or(0),
        s.top_p.unwrap_or(1.0),
        a.presence_penalty,
        a.seed
    )?;
    let start = std::time::Instant::now();
    let mut tally = Tally::default();
    let (mut drafts, mut produced) = (DraftStats::default(), 0);
    let mut found = 0;
    let mut calls = 0;
    for (n, item) in items.iter().enumerate() {
        session.clear();
        let mut message = item.question.clone();
        let mut titles = String::new();
        if let Some(index) = &docs {
            let hits = index.search(&item.question, a.docs_top)?;
            let joined: String = hits.iter().map(|h| format!("{}\n{}\n", h.title, h.text)).collect();
            let hit = item.answers.iter().any(|w| crate::eval::contains_word(&joined, w));
            found += usize::from(hit);
            titles = format!("    docs{}: {}\n", if hit { " (answer in them)" } else { "" }, hits.iter().map(|h| h.title.as_str()).collect::<Vec<_>>().join(" | "));
            message = crate::retrieve::with_passages(&item.question, &hits);
        }
        let reply = session.reply(&message, &mut |_| Ok(()))?;
        drafts.drafted += reply.drafts.drafted;
        drafts.accepted += reply.drafts.accepted;
        drafts.calls += reply.drafts.calls;
        drafts.drafting += reply.drafts.drafting;
        produced += reply.tokens;
        calls += reply.tool_calls.len();
        let verdict = item.judge(&reply.text);
        tally.add(item, &verdict);
        let language = if verdict.kazakh == Some(false) { " [not Kazakh]" } else { "" };
        writeln!(out, "[{}/{}] {verdict}{language} | {} | {}", n + 1, items.len(), item.category, item.question)?;
        write!(out, "{titles}")?;
        for u in &reply.tool_calls {
            writeln!(out, "    {} {} → {}", u.call.name, u.call.arguments, u.result)?;
        }
        let text = reply.text.trim();
        if a.verbose {
            writeln!(out, "    {}", text.replace('\n', "\n    "))?;
        } else {
            let line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let short: String = line.chars().take(100).collect();
            writeln!(out, "    {short}{}", if short.len() < line.len() { "…" } else { "" })?;
        }
        out.flush()?;
    }
    write!(out, "{tally}")?;
    if docs.is_some() {
        writeln!(out, "answer in the {} passages: {found} of {} questions", a.docs_top, items.len())?;
    }
    if !a.tools.is_empty() {
        writeln!(out, "tool calls: {calls}")?;
    }
    if a.draft > 0 {
        writeln!(
            out,
            "drafts: {} of {} tokens kept; {produced} tokens in {} model calls; drafting {:.1?}",
            drafts.accepted, drafts.drafted, drafts.calls, drafts.drafting
        )?;
    }
    writeln!(out, "took {:.1?}", start.elapsed())?;
    Ok(())
}

fn generation_config(file: &Rglm) -> Result<GenerationConfig> {
    file.meta("generation_config.json").map_or_else(|| Ok(GenerationConfig::default()), GenerationConfig::from_json)
}

/// Commands of the chat loop.
const CHAT_HELP: &str = "/clear  start a new conversation
/help   this list
/exit   leave (so does the end of the input)
A line ending in \\ continues on the next line.
";

/// Runs `chat`: reads messages from `input` and writes the replies to `out`. Status lines
/// go to standard error. A message that cannot be answered (too long) is reported and the
/// conversation goes on.
///
/// # Errors
/// Errors from opening the model and from the options; [`Error::Io`] from `input` or `out`.
pub fn chat(a: &ChatArgs, input: &mut dyn BufRead, out: &mut dyn Write) -> Result<()> {
    chat_with(a, input, out, &Cpu)
}

/// [`chat`] on `backend`.
///
/// # Errors
/// As [`chat`], and the backend's errors.
pub fn chat_with(a: &ChatArgs, input: &mut dyn BufRead, out: &mut dyn Write, backend: &dyn Backend) -> Result<()> {
    rust_math::parallel::set_num_threads(a.threads);
    let start = std::time::Instant::now();
    let file = Rglm::open(&a.model)?;
    let template = match a.template {
        Some(t) => t,
        None => ChatTemplate::detect(|name| file.meta(name))?,
    };
    let config = generation_config(&file)?;
    let tok = Tokenizer::from_model_path(&a.model)?;
    let docs = open_docs(a.docs.as_deref(), a.title_boost, a.docs_min)?;
    let mut model = backend.load(&file, a.adapter.as_deref(), a.vocab.as_deref())?;
    model.set_kv_precision(a.kv)?;
    let (sampler, repetition_penalty) = a.sampling(&config);
    let options = ChatOptions {
        template,
        system: a.system.clone().or_else(|| (!a.tools.is_empty()).then(|| crate::tools::SYSTEM.to_string())),
        think: a.think,
        max_reply: a.tokens,
        context: a.context,
        sampler,
        repetition_penalty,
        penalty_window: a.repeat_window,
        presence_penalty: a.presence_penalty as f32,
        stops: config.stop_tokens(&tok),
        seed: a.seed,
        draft: a.draft,
        tools: a.tools.clone(),
    };
    let engine = model.engine(a.context)?;
    let draft_model = a.draft_model.as_deref().map(|p| load_draft(p, &file, a.vocab.as_deref())).transpose()?;
    let mut session = ChatSession::with_engine(model.config(), &tok, options, engine)?;
    if let Some(m) = &draft_model {
        session.set_draft_engine(Box::new(CpuEngine::with_context(m, a.context)))?;
    }
    eprintln!(
        "[loaded in {:.1?}; {}; {template:?} template; temperature {}, top-k {}, top-p {}, repeat penalty {repetition_penalty}, presence penalty {}; /help]",
        start.elapsed(),
        backend.describe(),
        sampler.temperature,
        sampler.top_k.unwrap_or(0),
        sampler.top_p.unwrap_or(1.0),
        a.presence_penalty
    );
    loop {
        write!(out, "> ")?;
        out.flush()?;
        let Some(message) = read_message(input)? else {
            writeln!(out)?;
            return Ok(());
        };
        match message.trim() {
            "" => continue,
            "/exit" => return Ok(()),
            "/help" => {
                write!(out, "{CHAT_HELP}")?;
                continue;
            }
            "/clear" => {
                session.clear();
                writeln!(out, "(new conversation)")?;
                continue;
            }
            _ => {}
        }
        let mut message = message.trim().to_string();
        if let Some(index) = &docs {
            let hits = index.search(&message, a.docs_top)?;
            eprintln!("[docs: {}]", hits.iter().map(|h| h.title.as_str()).collect::<Vec<_>>().join(" | "));
            message = crate::retrieve::with_passages(&message, &hits);
        }
        let reply = session.reply(&message, &mut |piece| {
            write!(out, "{piece}")?;
            out.flush()?;
            Ok(())
        });
        match reply {
            Ok(r) => {
                writeln!(out, "\n")?;
                let dropped = if r.dropped_messages > 0 { format!("; {} old messages dropped", r.dropped_messages) } else { String::new() };
                let drafts = if r.drafts.drafted > 0 { format!("; {} of {} draft tokens kept", r.drafts.accepted, r.drafts.drafted) } else { String::new() };
                eprintln!(
                    "[prompt {} tokens ({} cached) in {:.2?}; {} tokens, {:.2} tokens/s{}{drafts}{dropped}]",
                    r.prompt_tokens,
                    r.reused_tokens,
                    r.prefill,
                    r.tokens,
                    r.tokens as f64 / r.decode.as_secs_f64().max(1e-9),
                    if r.finish == Finish::Length { "; cut at --tokens" } else { "" }
                );
            }
            Err(Error::Config(e)) => writeln!(out, "error: {e}")?,
            Err(e) => return Err(e),
        }
    }
}

/// The `--docs` index with `--title-boost` and `--docs-min`, if given.
fn open_docs(path: Option<&Path>, boost: Option<f64>, min: Option<f64>) -> Result<Option<crate::retrieve::Index>> {
    let Some(path) = path else { return Ok(None) };
    let mut index = crate::retrieve::Index::open(path)?;
    if let Some(b) = boost {
        index.set_title_boost(b)?;
    }
    if let Some(m) = min {
        index.set_min_match(m)?;
    }
    Ok(Some(index))
}

/// `--docs-min F`: a number from 0 to 1.
fn parse_docs_min(v: &str) -> Result<f64> {
    let m: f64 = v.parse().map_err(|_| Error::Config(format!("--docs-min needs a number, not {v:?}")))?;
    if !(0.0..=1.0).contains(&m) {
        return Err(Error::Config(format!("--docs-min must be from 0 to 1, not {v}")));
    }
    Ok(m)
}

/// `--title-boost F`: a finite number ≥ 0.
fn parse_title_boost(v: &str) -> Result<f64> {
    let b: f64 = v.parse().map_err(|_| Error::Config(format!("--title-boost needs a number, not {v:?}")))?;
    if !(b.is_finite() && b >= 0.0) {
        return Err(Error::Config(format!("--title-boost must be ≥ 0, not {v}")));
    }
    Ok(b)
}

/// `--tools LIST`: comma-separated tool names.
fn parse_tools(list: &str) -> Result<Vec<Tool>> {
    let mut tools = Vec::new();
    for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let tool = Tool::from_name(name)?;
        if !tools.contains(&tool) {
            tools.push(tool);
        }
    }
    if tools.is_empty() {
        return Err(Error::Config("--tools needs at least one tool name (calc)".into()));
    }
    Ok(tools)
}

/// `--draft N`: 0 (off) or a valid draft length; a draft model alone drafts
/// [`DEFAULT_MODEL_DRAFT`] tokens.
fn check_draft(draft: &mut usize, model: bool) -> Result<()> {
    if *draft == 0 && model {
        *draft = DEFAULT_MODEL_DRAFT;
    }
    if *draft > 0 {
        crate::speculative::PromptLookup::new(*draft).validate()?;
    }
    Ok(())
}

/// Draft tokens per step with `--draft-model` and no `--draft`.
pub const DEFAULT_MODEL_DRAFT: usize = 4;

/// The draft model of `--draft-model` (on the CPU, with the checked model's output
/// vocabulary); its tokenizer must be the checked model's.
fn load_draft(path: &Path, checked: &Rglm, vocab: Option<&Path>) -> Result<Qwen3> {
    let file = Rglm::open(path)?;
    if file.meta("tokenizer.json") != checked.meta("tokenizer.json") {
        return Err(Error::Config(format!("{}: the draft model's tokenizer is not the model's", path.display())));
    }
    load_model(&file, None, vocab)
}

/// One message: a line, joined with the next while it ends in a backslash. `None` at the
/// end of the input. Invalid UTF-8 becomes U+FFFD.
fn read_message(input: &mut dyn BufRead) -> Result<Option<String>> {
    let mut message = String::new();
    let mut any = false;
    loop {
        let mut line = Vec::new();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(any.then_some(message));
        }
        any = true;
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end_matches(['\n', '\r']);
        match line.strip_suffix('\\') {
            Some(part) => {
                message.push_str(part);
                message.push('\n');
            }
            None => {
                message.push_str(line);
                return Ok(Some(message));
            }
        }
    }
}

fn inspect(path: &Path, list: bool, out: &mut dyn Write) -> Result<()> {
    // (name, dtype, shape, bytes)
    let mut rows: Vec<(String, &'static str, Vec<usize>, u64)> = Vec::new();
    if is_rglm(path) {
        let file = Rglm::open(path)?;
        writeln!(out, "{}: .rglm v{}", path.display(), crate::rglm::VERSION)?;
        for (k, v) in file.metadata() {
            writeln!(out, "metadata {k}: {}", human_bytes(v.len() as u64))?;
        }
        rows.extend(file.tensors().iter().map(|t| (t.name.clone(), t.dtype.name(), t.shape.clone(), t.len)));
    } else {
        let checkpoint = Checkpoint::open(path)?;
        writeln!(out, "{}: safetensors, {} file(s)", path.display(), checkpoint.files().len())?;
        rows.extend(checkpoint.tensors().map(|(_, t)| (t.name.clone(), t.dtype.name(), t.shape.clone(), t.len)));
    }
    let elements: u64 = rows.iter().map(|r| r.2.iter().product::<usize>() as u64).sum();
    let bytes: u64 = rows.iter().map(|r| r.3).sum();
    let mut by_type: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        *by_type.entry(r.1).or_default() += 1;
    }
    let types: Vec<String> = by_type.iter().map(|(t, n)| format!("{n} {t}")).collect();
    writeln!(out, "tensors: {} ({}), parameters: {elements}, data: {}", rows.len(), types.join(", "), human_bytes(bytes))?;
    if list {
        for (name, dtype, shape, _) in &rows {
            writeln!(out, "  {name}  {dtype} {shape:?}")?;
        }
    }
    Ok(())
}

/// `1234567` → `"1.2 MB"`.
fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1000.0 && unit + 1 < UNITS.len() {
        v /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[unit]) }
}
