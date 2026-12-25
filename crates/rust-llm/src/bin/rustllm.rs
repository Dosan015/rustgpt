//! `rustllm`: see `rustllm help`.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = rust_llm::cli::split_engine(&args)
        .and_then(|(args, engine)| rust_llm::cli::parse(&args).and_then(|cmd| rust_llm::cli::run_on(cmd, &mut std::io::stdout().lock(), engine)));
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
