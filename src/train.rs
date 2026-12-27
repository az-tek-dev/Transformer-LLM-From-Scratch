use crate::autograd::Graph;
use crate::checkpoint;
use crate::config::TrainConfig;
use crate::data::{encode_corpus, iterate_batches, load_text, make_windows};
use crate::error::Result;
use crate::model::TransformerLm;
use crate::optim::{clip_grad_norm, Adam};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;
use std::time::Instant;

pub fn train(cfg: &TrainConfig) -> Result<()> {
    let text = load_text(&cfg.data_path)?;
    let tokenizer = Tokenizer::train(cfg.tokenizer, &text, cfg.vocab_size)?;
    let ids = encode_corpus(&tokenizer, &text);
    let windows = make_windows(&ids, cfg.seq_len)?;

    let mut model_cfg = cfg.model.clone();
    model_cfg.vocab_size = tokenizer.vocab_size();
    if cfg.seq_len > model_cfg.max_seq_len {
        model_cfg.max_seq_len = cfg.seq_len;
    }
    model_cfg.validate()?;

    let mut rng = Rng::new(cfg.seed);
    let mut model = TransformerLm::new(model_cfg, &mut rng)?;
    let mut optim = Adam::new(&model.params, cfg.lr);

    println!("Transformer LLM from scratch");
    println!("  corpus tokens : {}", ids.len());
    println!("  vocab size    : {}", tokenizer.vocab_size());
    println!("  windows       : {}", windows.len());
    println!("  parameters    : {}", model.parameter_count());
    println!(
        "  architecture  : d_model={}, heads={}, layers={}, d_ff={}",
        model.config.d_model, model.config.n_heads, model.config.n_layers, model.config.d_ff
    );

    let started = Instant::now();
    let mut step = 0usize;
    for epoch in 1..=cfg.epochs {
        let batches = iterate_batches(&windows, cfg.batch_size, cfg.seq_len, &mut rng);
        let mut epoch_loss = 0.0;
        for batch in &batches {
            model.zero_grad();
            let mut graph = Graph::new();
            let (loss_id, cache) = model.loss(
                &mut graph,
                &batch.inputs,
                &batch.targets,
                batch.batch,
                batch.seq,
            );
            let loss = graph.value(loss_id).data[0];
            graph.backward(loss_id);
            model.copy_grads(&graph, &cache);
            let _norm = clip_grad_norm(&mut model.params, cfg.grad_clip);
            optim.step(&mut model.params);

            epoch_loss += loss;
            step += 1;
            if step % cfg.log_every == 0 {
                println!(
                    "epoch {epoch:>3}  step {step:>5}  loss {loss:.4}  elapsed {:.1}s",
                    started.elapsed().as_secs_f32()
                );
            }
        }
        let mean = epoch_loss / batches.len().max(1) as f32;
        println!("epoch {epoch:>3}  mean loss {mean:.4}");
    }

    checkpoint::save(&cfg.out_path, &model, &tokenizer)?;
    println!("saved checkpoint to {}", cfg.out_path);
    Ok(())
}
