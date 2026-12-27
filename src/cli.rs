use crate::config::{GenerateConfig, TokenizerKind, TrainConfig};
use crate::error::{msg, Result};
use crate::infer;
use crate::tokenizer::Tokenizer;
use crate::train;
use std::env;
use std::fs;

pub fn run() -> Result<()> {
    let mut args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return Ok(());
    }

    let command = args.remove(0);
    match command.as_str() {
        "train" => train::train(&parse_train(&args)?),
        "generate" => {
            let cfg = parse_generate(&args)?;
            let text = infer::generate(&cfg)?;
            println!("{text}");
            Ok(())
        }
        "tokenize" => cmd_tokenize(&args),
        "info" => cmd_info(&args),
        other => msg(format!("unknown command '{other}'. Use --help.")),
    }
}

fn parse_train(args: &[String]) -> Result<TrainConfig> {
    let mut cfg = TrainConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => cfg.data_path = take(args, &mut i)?,
            "--out" => cfg.out_path = take(args, &mut i)?,
            "--tokenizer" => cfg.tokenizer = TokenizerKind::parse(&take(args, &mut i)?)?,
            "--vocab-size" => cfg.vocab_size = parse_usize(&take(args, &mut i)?)?,
            "--epochs" => cfg.epochs = parse_usize(&take(args, &mut i)?)?,
            "--batch-size" => cfg.batch_size = parse_usize(&take(args, &mut i)?)?,
            "--seq-len" => cfg.seq_len = parse_usize(&take(args, &mut i)?)?,
            "--lr" => cfg.lr = parse_f32(&take(args, &mut i)?)?,
            "--seed" => cfg.seed = parse_u64(&take(args, &mut i)?)?,
            "--d-model" => cfg.model.d_model = parse_usize(&take(args, &mut i)?)?,
            "--n-heads" => cfg.model.n_heads = parse_usize(&take(args, &mut i)?)?,
            "--n-layers" => cfg.model.n_layers = parse_usize(&take(args, &mut i)?)?,
            "--d-ff" => cfg.model.d_ff = parse_usize(&take(args, &mut i)?)?,
            "--log-every" => cfg.log_every = parse_usize(&take(args, &mut i)?)?,
            other => return msg(format!("unknown train flag '{other}'")),
        }
        i += 1;
    }
    cfg.model.max_seq_len = cfg.model.max_seq_len.max(cfg.seq_len);
    Ok(cfg)
}

fn parse_generate(args: &[String]) -> Result<GenerateConfig> {
    let mut cfg = GenerateConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" => cfg.ckpt_path = take(args, &mut i)?,
            "--prompt" => cfg.prompt = take(args, &mut i)?,
            "--max-tokens" => cfg.max_tokens = parse_usize(&take(args, &mut i)?)?,
            "--temperature" => cfg.temperature = parse_f32(&take(args, &mut i)?)?,
            "--top-k" => cfg.top_k = parse_usize(&take(args, &mut i)?)?,
            "--seed" => cfg.seed = parse_u64(&take(args, &mut i)?)?,
            other => return msg(format!("unknown generate flag '{other}'")),
        }
        i += 1;
    }
    Ok(cfg)
}

fn cmd_tokenize(args: &[String]) -> Result<()> {
    let mut kind = TokenizerKind::Char;
    let mut vocab_size = 256usize;
    let mut data = "data/corpus.txt".to_string();
    let mut text: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => kind = TokenizerKind::parse(&take(args, &mut i)?)?,
            "--vocab-size" => vocab_size = parse_usize(&take(args, &mut i)?)?,
            "--data" => data = take(args, &mut i)?,
            "--text" => text = Some(take(args, &mut i)?),
            other => return msg(format!("unknown tokenize flag '{other}'")),
        }
        i += 1;
    }
    let corpus = fs::read_to_string(&data)?;
    let tokenizer = Tokenizer::train(kind, &corpus, vocab_size)?;
    let sample = text.unwrap_or_else(|| "The river".to_string());
    let ids = tokenizer.encode(&sample);
    println!("tokenizer : {}", kind.as_str());
    println!("vocab     : {}", tokenizer.vocab_size());
    println!("text      : {sample}");
    println!("ids       : {ids:?}");
    println!("decoded   : {}", tokenizer.decode(&ids));
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<()> {
    let mut ckpt = "checkpoints/model.ckpt".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" => ckpt = take(args, &mut i)?,
            other => return msg(format!("unknown info flag '{other}'")),
        }
        i += 1;
    }
    let (model, tokenizer) = crate::checkpoint::load(&ckpt)?;
    println!("checkpoint : {ckpt}");
    println!("tokenizer  : {}", tokenizer.kind.as_str());
    println!("vocab      : {}", tokenizer.vocab_size());
    println!("parameters : {}", model.parameter_count());
    println!(
        "model      : d_model={}, heads={}, layers={}, d_ff={}, max_seq={}",
        model.config.d_model,
        model.config.n_heads,
        model.config.n_layers,
        model.config.d_ff,
        model.config.max_seq_len
    );
    Ok(())
}

fn take(args: &[String], i: &mut usize) -> Result<String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| crate::error::Error::Message("missing flag value".into()))
}

fn parse_usize(value: &str) -> Result<usize> {
    value
        .parse()
        .map_err(|_| crate::error::Error::Message(format!("invalid integer '{value}'")))
}

fn parse_u64(value: &str) -> Result<u64> {
    value
        .parse()
        .map_err(|_| crate::error::Error::Message(format!("invalid integer '{value}'")))
}

fn parse_f32(value: &str) -> Result<f32> {
    value
        .parse()
        .map_err(|_| crate::error::Error::Message(format!("invalid float '{value}'")))
}

fn print_help() {
    println!(
        "\
transformer-llm — decoder-only Transformer from scratch

USAGE
  transformer-llm <command> [options]

COMMANDS
  train       Train on a text corpus
  generate    Sample text from a checkpoint
  tokenize    Fit a tokenizer and encode a string
  info        Print checkpoint metadata

TRAIN
  --data PATH          Training text (default: data/corpus.txt)
  --out PATH           Checkpoint path (default: checkpoints/model.ckpt)
  --tokenizer char|bpe Tokenizer type (default: char)
  --vocab-size N       BPE vocabulary target (default: 256)
  --epochs N           Training epochs (default: 30)
  --batch-size N       Batch size (default: 8)
  --seq-len N          Context length (default: 32)
  --lr F               Adam learning rate (default: 0.0003)
  --d-model N          Model width (default: 64)
  --n-heads N          Attention heads (default: 4)
  --n-layers N         Transformer blocks (default: 2)
  --d-ff N             Feed-forward width (default: 256)
  --seed N             RNG seed (default: 42)

GENERATE
  --ckpt PATH          Checkpoint path
  --prompt TEXT        Prompt text
  --max-tokens N       Tokens to sample (default: 80)
  --temperature F      Softmax temperature (default: 0.9)
  --top-k N            Top-k sampling (default: 20)
  --seed N             RNG seed (default: 7)
"
    );
}
