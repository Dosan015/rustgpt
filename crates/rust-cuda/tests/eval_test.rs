//! `rustgpt eval` on the GPU (`rust_cuda::eval::GpuScorer`, `rustgpt-gpu eval`) against the
//! CPU scorer. Without CUDA the tests print "skipped" and pass, unless `RUST_CUDA_REQUIRED=1`.

use rust_cuda::eval::GpuScorer;
use rust_cuda::{cli, Device, Error, GpuModel};
use rust_gpt::eval::{evaluate_text, GptScorer, Scorer};
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition};
use rust_gpt::tokenizer::{AnyTokenizer, CharTokenizer, Tokenizer};
use rust_math::Rng;

fn device() -> Option<Device> {
    match Device::new(0) {
        Ok(d) => Some(d),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_CUDA_REQUIRED").as_deref() != Ok("1") => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

// block 96: lengths above 64 are padded to the block size, not to 128
fn config() -> GptConfig {
    GptConfig { vocab_size: 24, block_size: 96, n_layer: 2, n_head: 2, n_embd: 128, dropout: 0.1, norm: NormPosition::Pre, arch: Architecture::Llama, seed: 5, moe: None }
}

fn requests(rng: &mut Rng, n: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut ids = |len: usize| (0..len).map(|_| rng.next_u64() as usize % 24).collect::<Vec<_>>();
    // one call: lengths 2..=97 (context + continuation ≤ block + 1)
    (0..n).map(|i| {
        let total = [2, 9, 40, 65, 97][i % 5];
        let c = 1 + (total - 1) / 3;
        (ids(c), ids(total - c))
    }).collect()
}

fn max_err(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| {
        assert_eq!(x.len(), y.len());
        x.iter().zip(y).map(|(p, q)| (p - q).abs())
    }).fold(0.0, f64::max)
}

#[test]
fn gpu_log_probabilities_match_the_cpu_scorer() {
    let Some(dev) = device() else { return };
    let gpt = Gpt::<f32>::new(config()).unwrap();
    let mut rng = Rng::new(7);
    let mut cpu = GptScorer::new(&gpt);
    for bf16 in [false, true] {
        if bf16 && dev.info().compute_capability.0 < 8 {
            continue;
        }
        let mut model = GpuModel::new(&dev, &gpt).unwrap();
        model.set_bf16(bf16).unwrap();
        let mut gpu = GpuScorer::new(&mut model);
        assert_eq!(gpu.window(), 96);
        for n in [1, 4, 10] {
            let r = requests(&mut rng, n);
            let err = max_err(&gpu.logprobs(&r).unwrap(), &cpu.logprobs(&r).unwrap());
            // dropout is off: f32 follows the CPU to rounding
            let tolerance = if bf16 { 5e-2 } else { 1e-4 };
            assert!(err < tolerance, "bf16 {bf16}, {n} requests: {err}");
        }
    }
}

#[test]
fn command_line_eval_reports_the_cpu_result() {
    let Some(_dev) = device() else { return };
    let dir = std::env::temp_dir().join(format!("rustgpt-gpu-eval-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = "абв гдеж зийк лмноп рстуф хцчшщ ъыьэюя ";
    let tokenizer = AnyTokenizer::Char(CharTokenizer::from_text(&format!("{text}\n")));
    let gpt = Gpt::<f32>::new(GptConfig { vocab_size: tokenizer.vocab_size(), ..config() }).unwrap();
    rust_gpt::checkpoint::save(dir.join("m"), &gpt, &tokenizer).unwrap();
    let docs: Vec<String> = (0..3).map(|i| text.repeat(2 + i)).collect();
    let file = dir.join("t.txt");
    std::fs::write(&file, docs.join("\n\n")).unwrap();
    let args: Vec<String> = format!("eval --model {} --text {} --precision f32", dir.join("m").display(), file.display()).split(' ').map(String::from).collect();
    let mut out = Vec::new();
    cli::run(cli::parse(&args).unwrap(), &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains("precision: f32"), "{out}");
    let loaded = rust_gpt::dataset::load_documents(&file, "text").unwrap();
    let cpu = evaluate_text(&loaded, &tokenizer, &mut GptScorer::new(&gpt), |_, _| {}).unwrap();
    let nats: f64 = out.split(" nats/char").next().unwrap().rsplit(' ').next().unwrap().parse().unwrap();
    assert!((nats - cpu.nats_per_char()).abs() < 2e-4, "{out}\nCPU {}", cpu.nats_per_char());
    std::fs::remove_dir_all(&dir).unwrap();
}
