use crate::autograd::{Graph, Tid};
use crate::config::ModelConfig;

/// Multi-head causal self-attention.
///
/// scores = (Q K^T) / sqrt(d_head)
/// weights = softmax(mask(scores))
/// output = weights V
pub fn causal_self_attention(
    graph: &mut Graph,
    x: Tid,
    cfg: &ModelConfig,
    wq: Tid,
    bq: Tid,
    wk: Tid,
    bk: Tid,
    wv: Tid,
    bv: Tid,
    wo: Tid,
    bo: Tid,
) -> Tid {
    let q = graph.linear_3d(x, wq, bq);
    let k = graph.linear_3d(x, wk, bk);
    let v = graph.linear_3d(x, wv, bv);

    let qh = graph.split_heads(q, cfg.n_heads);
    let kh = graph.split_heads(k, cfg.n_heads);
    let vh = graph.split_heads(v, cfg.n_heads);

    let scale = 1.0 / (cfg.head_dim() as f32).sqrt();
    let scores = graph.batched_matmul_bt(qh, kh);
    let scores = graph.mul_scalar(scores, scale);
    let masked = graph.causal_mask(scores);
    let weights = graph.softmax_last(masked);
    let mixed = graph.batched_matmul(weights, vh);
    let merged = graph.merge_heads(mixed);
    graph.linear_3d(merged, wo, bo)
}
