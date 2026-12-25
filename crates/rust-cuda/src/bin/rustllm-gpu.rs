//! `rustllm-gpu`: `rustllm generate | chat | eval | bench` on an NVIDIA GPU. See `rustllm-gpu help`.

use std::process::ExitCode;

use rust_cuda::llm;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = llm::parse(&args);
    if let Err(e) = &parsed {
        eprintln!("error: {e}\n\n{}", llm::USAGE);
        return ExitCode::FAILURE;
    }
    match parsed.and_then(|inv| llm::run(inv, &mut std::io::stdout().lock())) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
