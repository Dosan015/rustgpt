//! `rustgpt-vk`: `rustgpt train` on a Vulkan GPU. See `rustgpt-vk help`.

use std::process::ExitCode;

use rust_vulkan::{cli, Error};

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
