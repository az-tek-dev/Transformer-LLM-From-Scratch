use crate::config::TokenizerKind;
use crate::error::{msg, Result};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, usize>,
    pub merges: Vec<(String, String)>,
    pub unk_id: usize,
}

impl Tokenizer {
    pub fn train(kind: TokenizerKind, text: &str, vocab_size: usize) -> Result<Self> {
        match kind {
            TokenizerKind::Char => Self::train_char(text),
            TokenizerKind::Bpe => Self::train_bpe(text, vocab_size.max(8)),
        }
    }

    pub fn train_char(text: &str) -> Result<Self> {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        if chars.is_empty() {
            return msg("cannot train tokenizer on empty text");
        }
        let mut id_to_token = vec!["<unk>".to_string()];
        for ch in chars {
            id_to_token.push(ch.to_string());
        }
        Ok(Self::from_vocab(
            TokenizerKind::Char,
            id_to_token,
            Vec::new(),
        ))
    }

    pub fn train_bpe(text: &str, vocab_size: usize) -> Result<Self> {
        if text.is_empty() {
            return msg("cannot train tokenizer on empty text");
        }
        let mut tokens: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let mut vocab: Vec<String> = {
            let mut chars: Vec<String> = tokens.iter().cloned().collect();
            chars.sort();
            chars.dedup();
            chars
        };
        let mut merges = Vec::new();

        while vocab.len() + 1 < vocab_size {
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for pair in tokens.windows(2) {
                *counts
                    .entry((pair[0].clone(), pair[1].clone()))
                    .or_insert(0) += 1;
            }
            let Some(((a, b), count)) = counts.into_iter().max_by_key(|(_, c)| *c) else {
                break;
            };
            if count < 2 {
                break;
            }
            let merged = format!("{a}{b}");
            tokens = merge_pair(&tokens, &a, &b, &merged);
            if !vocab.iter().any(|t| t == &merged) {
                vocab.push(merged.clone());
            }
            merges.push((a, b));
        }

        vocab.sort();
        let mut id_to_token = vec!["<unk>".to_string()];
        id_to_token.extend(vocab);
        Ok(Self::from_vocab(TokenizerKind::Bpe, id_to_token, merges))
    }

    fn from_vocab(
        kind: TokenizerKind,
        id_to_token: Vec<String>,
        merges: Vec<(String, String)>,
    ) -> Self {
        let mut token_to_id = HashMap::new();
        for (i, tok) in id_to_token.iter().enumerate() {
            token_to_id.insert(tok.clone(), i);
        }
        Self {
            kind,
            id_to_token,
            token_to_id,
            merges,
            unk_id: 0,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        match self.kind {
            TokenizerKind::Char => text
                .chars()
                .map(|c| {
                    self.token_to_id
                        .get(&c.to_string())
                        .copied()
                        .unwrap_or(self.unk_id)
                })
                .collect(),
            TokenizerKind::Bpe => {
                let mut tokens: Vec<String> = text.chars().map(|c| c.to_string()).collect();
                for (a, b) in &self.merges {
                    let merged = format!("{a}{b}");
                    tokens = merge_pair(&tokens, a, b, &merged);
                }
                tokens
                    .into_iter()
                    .map(|tok| self.token_to_id.get(&tok).copied().unwrap_or(self.unk_id))
                    .collect()
            }
        }
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| {
                self.id_to_token
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| "<unk>".to_string())
            })
            .collect::<Vec<_>>()
            .join("")
            .replace("<unk>", "")
    }

    pub fn save_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.kind.to_u8());
        write_u32(&mut out, self.id_to_token.len() as u32);
        for tok in &self.id_to_token {
            write_string(&mut out, tok);
        }
        write_u32(&mut out, self.merges.len() as u32);
        for (a, b) in &self.merges {
            write_string(&mut out, a);
            write_string(&mut out, b);
        }
        out
    }

    pub fn load_bytes(bytes: &[u8], offset: &mut usize) -> Result<Self> {
        let kind = TokenizerKind::from_u8(read_u8(bytes, offset)?)?;
        let n = read_u32(bytes, offset)? as usize;
        let mut id_to_token = Vec::with_capacity(n);
        for _ in 0..n {
            id_to_token.push(read_string(bytes, offset)?);
        }
        let m = read_u32(bytes, offset)? as usize;
        let mut merges = Vec::with_capacity(m);
        for _ in 0..m {
            let a = read_string(bytes, offset)?;
            let b = read_string(bytes, offset)?;
            merges.push((a, b));
        }
        Ok(Self::from_vocab(kind, id_to_token, merges))
    }

    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<()> {
        fs::write(path, self.save_bytes())?;
        Ok(())
    }
}

fn merge_pair(tokens: &[String], a: &str, b: &str, merged: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && tokens[i] == a && tokens[i + 1] == b {
            out.push(merged.to_string());
            i += 2;
        } else {
            out.push(tokens[i].clone());
            i += 1;
        }
    }
    out
}

pub fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn write_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn write_string(out: &mut Vec<u8>, value: &str) {
    write_u32(out, value.len() as u32);
    out.extend_from_slice(value.as_bytes());
}

pub fn read_u8(bytes: &[u8], offset: &mut usize) -> Result<u8> {
    if *offset >= bytes.len() {
        return msg("unexpected end of checkpoint");
    }
    let v = bytes[*offset];
    *offset += 1;
    Ok(v)
}

pub fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    if *offset + 4 > bytes.len() {
        return msg("unexpected end of checkpoint");
    }
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[*offset..*offset + 4]);
    *offset += 4;
    Ok(u32::from_le_bytes(buf))
}

pub fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    if *offset + 8 > bytes.len() {
        return msg("unexpected end of checkpoint");
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[*offset..*offset + 8]);
    *offset += 8;
    Ok(u64::from_le_bytes(buf))
}

pub fn read_f32(bytes: &[u8], offset: &mut usize) -> Result<f32> {
    if *offset + 4 > bytes.len() {
        return msg("unexpected end of checkpoint");
    }
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[*offset..*offset + 4]);
    *offset += 4;
    Ok(f32::from_le_bytes(buf))
}

pub fn read_string(bytes: &[u8], offset: &mut usize) -> Result<String> {
    let len = read_u32(bytes, offset)? as usize;
    if *offset + len > bytes.len() {
        return msg("unexpected end of checkpoint");
    }
    let s = String::from_utf8(bytes[*offset..*offset + len].to_vec())
        .map_err(|_| crate::error::Error::Message("invalid utf-8 in checkpoint".into()))?;
    *offset += len;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_roundtrip() {
        let tok = Tokenizer::train_char("hello river").unwrap();
        let ids = tok.encode("hello");
        assert_eq!(tok.decode(&ids), "hello");
    }

    #[test]
    fn bpe_roundtrip() {
        let tok = Tokenizer::train_bpe("the river the river the town", 40).unwrap();
        let ids = tok.encode("the river");
        assert_eq!(tok.decode(&ids), "the river");
    }
}
