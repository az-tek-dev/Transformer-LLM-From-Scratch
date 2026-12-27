use crate::checkpoint;
use crate::config::GenerateConfig;
use crate::error::{msg, Result};
use crate::model::TransformerLm;
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

pub fn generate(cfg: &GenerateConfig) -> Result<String> {
    let (model, tokenizer) = checkpoint::load(&cfg.ckpt_path)?;
    generate_with(&model, &tokenizer, cfg)
}

pub fn generate_with(
    model: &TransformerLm,
    tokenizer: &Tokenizer,
    cfg: &GenerateConfig,
) -> Result<String> {
    if cfg.temperature <= 0.0 {
        return msg("temperature must be greater than 0");
    }
    let mut rng = Rng::new(cfg.seed);
    let mut ids = tokenizer.encode(&cfg.prompt);
    if ids.is_empty() {
        return msg("prompt produced no tokens");
    }

    for _ in 0..cfg.max_tokens {
        let logits = model.next_token_logits(&ids);
        let next = sample(&logits, cfg.temperature, cfg.top_k, &mut rng);
        ids.push(next);
    }
    Ok(tokenizer.decode(&ids))
}

fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> usize {
    let mut scored: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / temperature))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if top_k > 0 && top_k < scored.len() {
        scored.truncate(top_k);
    }

    let max = scored[0].1;
    let mut probs: Vec<f32> = scored.iter().map(|(_, v)| (v - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum.max(1e-12);
    }

    let mut dart = rng.next_f32();
    for (i, p) in probs.iter().enumerate() {
        dart -= *p;
        if dart <= 0.0 {
            return scored[i].0;
        }
    }
    scored[0].0
}
