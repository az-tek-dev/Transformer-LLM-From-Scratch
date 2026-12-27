use crate::error::{msg, Result};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct SequenceBatch {
    pub inputs: Vec<usize>,
    pub targets: Vec<usize>,
    pub batch: usize,
    pub seq: usize,
}

pub fn load_text(path: impl AsRef<Path>) -> Result<String> {
    let text = fs::read_to_string(path)?;
    if text.trim().is_empty() {
        return msg("training corpus is empty");
    }
    Ok(text)
}

pub fn make_windows(ids: &[usize], seq_len: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if ids.len() <= seq_len {
        return msg(format!(
            "corpus has {} tokens, need more than seq_len={seq_len}",
            ids.len()
        ));
    }
    let mut windows = Vec::new();
    let stride = (seq_len / 2).max(1);
    let mut start = 0;
    while start + seq_len < ids.len() {
        let chunk = &ids[start..start + seq_len + 1];
        windows.push((chunk[..seq_len].to_vec(), chunk[1..].to_vec()));
        start += stride;
    }
    if windows.is_empty() {
        return msg("no training windows could be built from the corpus");
    }
    Ok(windows)
}

pub fn batch_from_windows(
    windows: &[(Vec<usize>, Vec<usize>)],
    indices: &[usize],
    seq_len: usize,
) -> SequenceBatch {
    let batch = indices.len();
    let mut inputs = Vec::with_capacity(batch * seq_len);
    let mut targets = Vec::with_capacity(batch * seq_len);
    for &idx in indices {
        inputs.extend_from_slice(&windows[idx].0);
        targets.extend_from_slice(&windows[idx].1);
    }
    SequenceBatch {
        inputs,
        targets,
        batch,
        seq: seq_len,
    }
}

pub fn iterate_batches(
    windows: &[(Vec<usize>, Vec<usize>)],
    batch_size: usize,
    seq_len: usize,
    rng: &mut Rng,
) -> Vec<SequenceBatch> {
    let mut order: Vec<usize> = (0..windows.len()).collect();
    rng.shuffle(&mut order);
    order
        .chunks(batch_size)
        .filter(|chunk| !chunk.is_empty())
        .map(|chunk| batch_from_windows(windows, chunk, seq_len))
        .collect()
}

pub fn encode_corpus(tokenizer: &Tokenizer, text: &str) -> Vec<usize> {
    tokenizer.encode(text)
}
