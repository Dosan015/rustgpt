//! `rustgpt-gpu`: `rustgpt train` on an NVIDIA GPU. See `rustgpt-gpu help`.

use std::process::ExitCode;

use rust_cuda::{cli, Error};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = cli::parse(&args).and_then(|inv| cli::run(inv, &mut std::io::stdout().lock()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            if matches!(e, Error::Gpt(rust_gpt::Error::Config(_))) {
                eprintln!("\n{}", cli::USAGE);
            }
            ExitCode::FAILURE
        }
    }
}
