use crate::config::ModelConfig;
use crate::error::{msg, Result};
use crate::model::TransformerLm;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::tokenizer::{
    read_f32, read_string, read_u32, write_f32, write_string, write_u32, Tokenizer,
};
use std::fs;
use std::path::Path;

const MAGIC: &[u8; 4] = b"TLLM";
const VERSION: u32 = 1;

pub fn save(path: impl AsRef<Path>, model: &TransformerLm, tokenizer: &Tokenizer) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    write_u32(&mut out, VERSION);
    write_config(&mut out, &model.config);
    let tok_bytes = tokenizer.save_bytes();
    write_u32(&mut out, tok_bytes.len() as u32);
    out.extend_from_slice(&tok_bytes);
    write_u32(&mut out, model.params.len() as u32);
    for param in &model.params {
        write_string(&mut out, &param.name);
        write_u32(&mut out, param.value.shape.len() as u32);
        for dim in &param.value.shape {
            write_u32(&mut out, *dim as u32);
        }
        write_u32(&mut out, param.value.data.len() as u32);
        for value in &param.value.data {
            write_f32(&mut out, *value);
        }
    }
    fs::write(path, out)?;
    Ok(())
}

pub fn load(path: impl AsRef<Path>) -> Result<(TransformerLm, Tokenizer)> {
    let bytes = fs::read(path)?;
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return msg("not a TLLM checkpoint");
    }
    let mut offset = 4;
    let version = read_u32(&bytes, &mut offset)?;
    if version != VERSION {
        return msg(format!("unsupported checkpoint version {version}"));
    }
    let config = read_config(&bytes, &mut offset)?;
    let tok_len = read_u32(&bytes, &mut offset)? as usize;
    if offset + tok_len > bytes.len() {
        return msg("truncated tokenizer payload");
    }
    let mut tok_offset = 0;
    let tokenizer = Tokenizer::load_bytes(&bytes[offset..offset + tok_len], &mut tok_offset)?;
    offset += tok_len;

    let mut rng = Rng::new(1);
    let mut model = TransformerLm::new(config, &mut rng)?;
    let n = read_u32(&bytes, &mut offset)? as usize;
    let mut named = Vec::with_capacity(n);
    for _ in 0..n {
        let name = read_string(&bytes, &mut offset)?;
        let rank = read_u32(&bytes, &mut offset)? as usize;
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(read_u32(&bytes, &mut offset)? as usize);
        }
        let len = read_u32(&bytes, &mut offset)? as usize;
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            data.push(read_f32(&bytes, &mut offset)?);
        }
        named.push((name, Tensor::from_vec(data, shape)));
    }
    model.load_params(&named)?;
    Ok((model, tokenizer))
}

fn write_config(out: &mut Vec<u8>, cfg: &ModelConfig) {
    write_u32(out, cfg.vocab_size as u32);
    write_u32(out, cfg.d_model as u32);
    write_u32(out, cfg.n_heads as u32);
    write_u32(out, cfg.n_layers as u32);
    write_u32(out, cfg.d_ff as u32);
    write_u32(out, cfg.max_seq_len as u32);
    write_f32(out, cfg.layer_norm_eps);
}

fn read_config(bytes: &[u8], offset: &mut usize) -> Result<ModelConfig> {
    Ok(ModelConfig {
        vocab_size: read_u32(bytes, offset)? as usize,
        d_model: read_u32(bytes, offset)? as usize,
        n_heads: read_u32(bytes, offset)? as usize,
        n_layers: read_u32(bytes, offset)? as usize,
        d_ff: read_u32(bytes, offset)? as usize,
        max_seq_len: read_u32(bytes, offset)? as usize,
        layer_norm_eps: read_f32(bytes, offset)?,
    })
}
