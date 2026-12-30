//! `rustllm`: see `rustllm help`.

/// `rustllm asr …` runs `rustasr …` from the same directory: the speech crate depends on this one, so this program
/// cannot contain it.
fn asr(args: &[String]) -> std::io::Result<std::process::ExitStatus> {
    let program = std::env::current_exe()?.with_file_name(format!("rustasr{}", std::env::consts::EXE_SUFFIX));
    std::process::Command::new(&program).args(args).status().map_err(|e| {
        let build = "build it with: cargo build --release -p rust-asr --bin rustasr";
        std::io::Error::new(e.kind(), format!("{}: {e} ({build})", program.display()))
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "asr") {
        match asr(&args[1..]) {
            Ok(status) => std::process::exit(status.code().unwrap_or(1)),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }
    let result = rust_llm::cli::split_load(&args).and_then(|(args, mmap)| {
        rust_llm::rglm::set_mapping(mmap);
        rust_llm::cli::split_engine(&args)
            .and_then(|(args, engine)| rust_llm::cli::parse(&args).and_then(|cmd| rust_llm::cli::run_on(cmd, &mut std::io::stdout().lock(), engine)))
    });
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
