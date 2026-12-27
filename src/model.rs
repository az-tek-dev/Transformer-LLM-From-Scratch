use crate::attention::causal_self_attention;
use crate::autograd::{Graph, Tid};
use crate::config::ModelConfig;
use crate::error::Result;
use crate::nn::Parameter;
use crate::rng::Rng;
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
struct LayerIndex {
    ln1_g: usize,
    ln1_b: usize,
    wq: usize,
    bq: usize,
    wk: usize,
    bk: usize,
    wv: usize,
    bv: usize,
    wo: usize,
    bo: usize,
    ln2_g: usize,
    ln2_b: usize,
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
}

#[derive(Clone, Debug)]
struct ParamIndex {
    tok_emb: usize,
    pos_emb: usize,
    layers: Vec<LayerIndex>,
    ln_f_g: usize,
    ln_f_b: usize,
}

#[derive(Clone, Debug)]
pub struct ForwardCache {
    pub param_ids: Vec<Tid>,
}

#[derive(Clone, Debug)]
pub struct TransformerLm {
    pub config: ModelConfig,
    pub params: Vec<Parameter>,
    index: ParamIndex,
}

impl TransformerLm {
    pub fn new(config: ModelConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let mut params = Vec::new();
        let d = config.d_model;
        let v = config.vocab_size;
        let ff = config.d_ff;

        let tok_emb = push(&mut params, Parameter::randn("tok_emb", &[v, d], 0.02, rng));
        let pos_emb = push(
            &mut params,
            Parameter::randn("pos_emb", &[config.max_seq_len, d], 0.02, rng),
        );

        let mut layers = Vec::new();
        for i in 0..config.n_layers {
            let p = format!("layer{i}");
            layers.push(LayerIndex {
                ln1_g: push(&mut params, Parameter::ones(format!("{p}.ln1.g"), &[d])),
                ln1_b: push(&mut params, Parameter::zeros(format!("{p}.ln1.b"), &[d])),
                wq: push(
                    &mut params,
                    Parameter::randn(format!("{p}.wq"), &[d, d], 0.02, rng),
                ),
                bq: push(&mut params, Parameter::zeros(format!("{p}.bq"), &[d])),
                wk: push(
                    &mut params,
                    Parameter::randn(format!("{p}.wk"), &[d, d], 0.02, rng),
                ),
                bk: push(&mut params, Parameter::zeros(format!("{p}.bk"), &[d])),
                wv: push(
                    &mut params,
                    Parameter::randn(format!("{p}.wv"), &[d, d], 0.02, rng),
                ),
                bv: push(&mut params, Parameter::zeros(format!("{p}.bv"), &[d])),
                wo: push(
                    &mut params,
                    Parameter::randn(format!("{p}.wo"), &[d, d], 0.02, rng),
                ),
                bo: push(&mut params, Parameter::zeros(format!("{p}.bo"), &[d])),
                ln2_g: push(&mut params, Parameter::ones(format!("{p}.ln2.g"), &[d])),
                ln2_b: push(&mut params, Parameter::zeros(format!("{p}.ln2.b"), &[d])),
                w1: push(
                    &mut params,
                    Parameter::randn(format!("{p}.w1"), &[ff, d], 0.02, rng),
                ),
                b1: push(&mut params, Parameter::zeros(format!("{p}.b1"), &[ff])),
                w2: push(
                    &mut params,
                    Parameter::randn(format!("{p}.w2"), &[d, ff], 0.02, rng),
                ),
                b2: push(&mut params, Parameter::zeros(format!("{p}.b2"), &[d])),
            });
        }

        let ln_f_g = push(&mut params, Parameter::ones("ln_f.g", &[d]));
        let ln_f_b = push(&mut params, Parameter::zeros("ln_f.b", &[d]));

        Ok(Self {
            config,
            params,
            index: ParamIndex {
                tok_emb,
                pos_emb,
                layers,
                ln_f_g,
                ln_f_b,
            },
        })
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.params.iter().map(|p| p.value.numel()).sum()
    }

    /// Forward pass that records parameter leaf ids for later gradient copy.
    pub fn forward(
        &self,
        graph: &mut Graph,
        tokens: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tid, ForwardCache) {
        assert_eq!(tokens.len(), batch * seq);
        assert!(seq <= self.config.max_seq_len);

        let mut param_ids = Vec::with_capacity(self.params.len());
        for p in &self.params {
            param_ids.push(graph.leaf(p.value.clone()));
        }

        let tok = param_ids[self.index.tok_emb];
        let pos = param_ids[self.index.pos_emb];
        let mut x = graph.embed(tok, tokens, batch, seq);
        x = graph.add_positional(x, pos);

        for layer in &self.index.layers {
            let ln1 = graph.layer_norm(
                x,
                param_ids[layer.ln1_g],
                param_ids[layer.ln1_b],
                self.config.layer_norm_eps,
            );
            let attn = causal_self_attention(
                graph,
                ln1,
                &self.config,
                param_ids[layer.wq],
                param_ids[layer.bq],
                param_ids[layer.wk],
                param_ids[layer.bk],
                param_ids[layer.wv],
                param_ids[layer.bv],
                param_ids[layer.wo],
                param_ids[layer.bo],
            );
            x = graph.add(x, attn);

            let ln2 = graph.layer_norm(
                x,
                param_ids[layer.ln2_g],
                param_ids[layer.ln2_b],
                self.config.layer_norm_eps,
            );
            let hidden = graph.linear_3d(ln2, param_ids[layer.w1], param_ids[layer.b1]);
            let hidden = graph.gelu(hidden);
            let ff = graph.linear_3d(hidden, param_ids[layer.w2], param_ids[layer.b2]);
            x = graph.add(x, ff);
        }

        x = graph.layer_norm(
            x,
            param_ids[self.index.ln_f_g],
            param_ids[self.index.ln_f_b],
            self.config.layer_norm_eps,
        );

        let d = self.config.d_model;
        let v = self.config.vocab_size;
        let flat = graph.reshape(x, &[batch * seq, d]);
        let logits = graph.matmul_bt(flat, tok);
        let logits = graph.reshape(logits, &[batch * seq, v]);
        (logits, ForwardCache { param_ids })
    }

    pub fn loss(
        &self,
        graph: &mut Graph,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq: usize,
    ) -> (Tid, ForwardCache) {
        let (logits, cache) = self.forward(graph, tokens, batch, seq);
        let loss = graph.cross_entropy(logits, targets);
        (loss, cache)
    }

    pub fn copy_grads(&mut self, graph: &Graph, cache: &ForwardCache) {
        for (param, id) in self.params.iter_mut().zip(cache.param_ids.iter()) {
            param.grad = graph.grad(*id).clone();
        }
    }

    /// Inference-only logits for the last position of a single sequence.
    pub fn next_token_logits(&self, tokens: &[usize]) -> Vec<f32> {
        let seq = tokens.len().min(self.config.max_seq_len);
        let start = tokens.len() - seq;
        let window = &tokens[start..];
        let mut graph = Graph::new();
        let (logits, _) = self.forward(&mut graph, window, 1, seq);
        let vocab = self.config.vocab_size;
        let values = graph.value(logits);
        let last = (seq - 1) * vocab;
        values.data[last..last + vocab].to_vec()
    }
}

fn push(params: &mut Vec<Parameter>, param: Parameter) -> usize {
    let idx = params.len();
    params.push(param);
    idx
}

impl TransformerLm {
    pub fn load_params(&mut self, named: &[(String, Tensor)]) -> Result<()> {
        if named.len() != self.params.len() {
            return crate::error::msg(format!(
                "checkpoint has {} tensors, model expects {}",
                named.len(),
                self.params.len()
            ));
        }
        for (param, (name, tensor)) in self.params.iter_mut().zip(named.iter()) {
            if param.name != *name {
                return crate::error::msg(format!(
                    "parameter name mismatch: expected {}, found {name}",
                    param.name
                ));
            }
            if param.value.shape != tensor.shape {
                return crate::error::msg(format!(
                    "shape mismatch for {name}: expected {:?}, found {:?}",
                    param.value.shape, tensor.shape
                ));
            }
            param.value = tensor.clone();
            param.grad = Tensor::zeros_like(tensor);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Graph;

    #[test]
    fn forward_shapes_and_backward() {
        let mut rng = Rng::new(1);
        let cfg = ModelConfig {
            vocab_size: 11,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            d_ff: 16,
            max_seq_len: 8,
            layer_norm_eps: 1e-5,
        };
        let mut model = TransformerLm::new(cfg, &mut rng).unwrap();
        let tokens = vec![1, 2, 3, 4];
        let targets = vec![2, 3, 4, 5];
        let mut graph = Graph::new();
        let (loss, cache) = model.loss(&mut graph, &tokens, &targets, 1, 4);
        let loss_value = graph.value(loss).data[0];
        assert!(loss_value.is_finite());
        graph.backward(loss);
        model.copy_grads(&graph, &cache);
        let grad_norm: f32 = model
            .params
            .iter()
            .map(|p| p.grad.data.iter().map(|g| g * g).sum::<f32>())
            .sum::<f32>()
            .sqrt();
        assert!(grad_norm > 0.0);

        let wq = model
            .params
            .iter()
            .find(|p| p.name == "layer0.wq")
            .expect("attention query weights");
        let wq_norm: f32 = wq.grad.data.iter().map(|g| g * g).sum::<f32>().sqrt();
        assert!(wq_norm > 0.0, "attention weights must receive gradients");
    }
}
