//! `rustgpt` command line. See `rustgpt help`.

use std::process::ExitCode;

use rust_gpt::{cli, Error};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = cli::parse_invocation(&args).and_then(|inv| cli::run_invocation(inv, &mut std::io::stdout().lock()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            if matches!(e, Error::Config(_)) {
                eprintln!("\n{}", cli::USAGE);
            }
            ExitCode::FAILURE
        }
    }
}
