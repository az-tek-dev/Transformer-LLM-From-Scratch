fn main() {
    if let Err(err) = transformer_llm::cli::run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
