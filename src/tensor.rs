use crate::rng::Rng;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Self {
        let n = numel(shape);
        Self {
            data: vec![0.0; n],
            shape: shape.to_vec(),
        }
    }

    pub fn zeros_like(other: &Self) -> Self {
        Self::zeros(&other.shape)
    }

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        assert_eq!(
            data.len(),
            numel(&shape),
            "data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Self { data, shape }
    }

    pub fn scalar(value: f32) -> Self {
        Self {
            data: vec![value],
            shape: vec![1],
        }
    }

    pub fn randn(shape: &[usize], std: f32, rng: &mut Rng) -> Self {
        let n = numel(shape);
        let data = (0..n).map(|_| rng.normal() * std).collect();
        Self {
            data,
            shape: shape.to_vec(),
        }
    }

    pub fn fill(&mut self, value: f32) {
        for x in &mut self.data {
            *x = value;
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn add_assign(&mut self, other: &Self) {
        assert_eq!(self.shape, other.shape, "add_assign shape mismatch");
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for x in &mut self.data {
            *x *= factor;
        }
    }

    pub fn l2_norm(&self) -> f32 {
        self.data.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(self.numel(), numel(shape), "reshape size mismatch");
        Self {
            data: self.data.clone(),
            shape: shape.to_vec(),
        }
    }
}

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(
        a.shape, b.shape,
        "add shape mismatch: {:?} vs {:?}",
        a.shape, b.shape
    );
    let data = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| x + y)
        .collect();
    Tensor::from_vec(data, a.shape.clone())
}

pub fn add_bias(x: &Tensor, bias: &Tensor) -> Tensor {
    assert_eq!(bias.rank(), 1, "bias must be rank-1");
    let dim = *x.shape.last().expect("empty tensor");
    assert_eq!(bias.shape[0], dim, "bias dim mismatch");
    let mut out = x.clone();
    let rows = x.numel() / dim;
    for r in 0..rows {
        for d in 0..dim {
            out.data[r * dim + d] += bias.data[d];
        }
    }
    out
}

pub fn add_bias_backward(grad: &Tensor, bias_len: usize) -> Tensor {
    let dim = *grad.shape.last().expect("empty tensor");
    assert_eq!(dim, bias_len);
    let mut db = vec![0.0; dim];
    let rows = grad.numel() / dim;
    for r in 0..rows {
        for d in 0..dim {
            db[d] += grad.data[r * dim + d];
        }
    }
    Tensor::from_vec(db, vec![dim])
}

pub fn add_positional(x: &Tensor, pos: &Tensor) -> Tensor {
    assert_eq!(x.rank(), 3, "activations must be [B, T, D]");
    assert_eq!(pos.rank(), 2, "positional table must be [max_T, D]");
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    assert_eq!(pos.shape[1], d);
    assert!(t <= pos.shape[0], "sequence longer than positional table");
    let mut out = x.clone();
    for bi in 0..b {
        for ti in 0..t {
            for di in 0..d {
                let xi = ((bi * t + ti) * d) + di;
                out.data[xi] += pos.data[ti * d + di];
            }
        }
    }
    out
}

pub fn add_positional_backward(grad: &Tensor, max_t: usize, d: usize) -> Tensor {
    let (b, t, dim) = (grad.shape[0], grad.shape[1], grad.shape[2]);
    assert_eq!(dim, d);
    let mut dpos = vec![0.0; max_t * d];
    for bi in 0..b {
        for ti in 0..t {
            for di in 0..d {
                dpos[ti * d + di] += grad.data[((bi * t + ti) * d) + di];
            }
        }
    }
    Tensor::from_vec(dpos, vec![max_t, d])
}

pub fn mul_scalar(x: &Tensor, factor: f32) -> Tensor {
    let data = x.data.iter().map(|v| v * factor).collect();
    Tensor::from_vec(data, x.shape.clone())
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.rank(), 2);
    assert_eq!(b.rank(), 2);
    let (m, k) = (a.shape[0], a.shape[1]);
    let (k2, n) = (b.shape[0], b.shape[1]);
    assert_eq!(k, k2, "matmul inner dim mismatch");
    let mut data = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aik = a.data[i * k + p];
            for j in 0..n {
                data[i * n + j] += aik * b.data[p * n + j];
            }
        }
    }
    Tensor::from_vec(data, vec![m, n])
}

pub fn matmul_bt(a: &Tensor, b: &Tensor) -> Tensor {
    // C = A @ B^T, A [M, K], B [N, K]
    assert_eq!(a.rank(), 2);
    assert_eq!(b.rank(), 2);
    let (m, k) = (a.shape[0], a.shape[1]);
    let (n, k2) = (b.shape[0], b.shape[1]);
    assert_eq!(k, k2, "matmul_bt inner dim mismatch");
    let mut data = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a.data[i * k + p] * b.data[j * k + p];
            }
            data[i * n + j] = sum;
        }
    }
    Tensor::from_vec(data, vec![m, n])
}

pub fn transpose2d(x: &Tensor) -> Tensor {
    assert_eq!(x.rank(), 2);
    let (m, n) = (x.shape[0], x.shape[1]);
    let mut data = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            data[j * m + i] = x.data[i * n + j];
        }
    }
    Tensor::from_vec(data, vec![n, m])
}

pub fn batched_matmul(a: &Tensor, b: &Tensor) -> Tensor {
    // [B, H, M, K] @ [B, H, K, N] -> [B, H, M, N]
    assert_eq!(a.rank(), 4);
    assert_eq!(b.rank(), 4);
    let (batch, heads, m, k) = (a.shape[0], a.shape[1], a.shape[2], a.shape[3]);
    let n = b.shape[3];
    assert_eq!(b.shape[0], batch);
    assert_eq!(b.shape[1], heads);
    assert_eq!(b.shape[2], k);
    let mut out = Tensor::zeros(&[batch, heads, m, n]);
    for bi in 0..batch {
        for hi in 0..heads {
            for i in 0..m {
                for p in 0..k {
                    let aik = a.data[idx4(batch, heads, m, k, bi, hi, i, p)];
                    for j in 0..n {
                        let oi = idx4(batch, heads, m, n, bi, hi, i, j);
                        let bj = idx4(batch, heads, k, n, bi, hi, p, j);
                        out.data[oi] += aik * b.data[bj];
                    }
                }
            }
        }
    }
    out
}

pub fn batched_matmul_bt(a: &Tensor, b: &Tensor) -> Tensor {
    // [B, H, M, K] @ [B, H, N, K]^T -> [B, H, M, N]
    assert_eq!(a.rank(), 4);
    assert_eq!(b.rank(), 4);
    let (batch, heads, m, k) = (a.shape[0], a.shape[1], a.shape[2], a.shape[3]);
    let n = b.shape[2];
    assert_eq!(b.shape[0], batch);
    assert_eq!(b.shape[1], heads);
    assert_eq!(b.shape[3], k);
    let mut out = Tensor::zeros(&[batch, heads, m, n]);
    for bi in 0..batch {
        for hi in 0..heads {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for p in 0..k {
                        let aik = a.data[idx4(batch, heads, m, k, bi, hi, i, p)];
                        let bjk = b.data[idx4(batch, heads, n, k, bi, hi, j, p)];
                        sum += aik * bjk;
                    }
                    out.data[idx4(batch, heads, m, n, bi, hi, i, j)] = sum;
                }
            }
        }
    }
    out
}

pub fn split_heads(x: &Tensor, n_heads: usize) -> Tensor {
    assert_eq!(x.rank(), 3);
    let (b, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    assert_eq!(d % n_heads, 0);
    let hd = d / n_heads;
    let mut out = Tensor::zeros(&[b, n_heads, t, hd]);
    for bi in 0..b {
        for ti in 0..t {
            for h in 0..n_heads {
                for di in 0..hd {
                    let src = ((bi * t + ti) * d) + h * hd + di;
                    let dst = idx4(b, n_heads, t, hd, bi, h, ti, di);
                    out.data[dst] = x.data[src];
                }
            }
        }
    }
    out
}

pub fn merge_heads(x: &Tensor) -> Tensor {
    assert_eq!(x.rank(), 4);
    let (b, h, t, hd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let d = h * hd;
    let mut out = Tensor::zeros(&[b, t, d]);
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                for di in 0..hd {
                    let src = idx4(b, h, t, hd, bi, hi, ti, di);
                    let dst = ((bi * t + ti) * d) + hi * hd + di;
                    out.data[dst] = x.data[src];
                }
            }
        }
    }
    out
}

pub fn causal_mask(scores: &Tensor) -> Tensor {
    assert_eq!(scores.rank(), 4, "scores must be [B, H, T, T]");
    let t = scores.shape[2];
    assert_eq!(scores.shape[3], t);
    let mut out = scores.clone();
    let (b, h) = (scores.shape[0], scores.shape[1]);
    for bi in 0..b {
        for hi in 0..h {
            for i in 0..t {
                for j in 0..t {
                    if j > i {
                        out.data[idx4(b, h, t, t, bi, hi, i, j)] = -1.0e9;
                    }
                }
            }
        }
    }
    out
}

pub fn softmax_last(x: &Tensor) -> Tensor {
    let dim = *x.shape.last().expect("empty tensor");
    let rows = x.numel() / dim;
    let mut out = x.clone();
    for r in 0..rows {
        let start = r * dim;
        let slice = &x.data[start..start + dim];
        let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for i in 0..dim {
            let e = (slice[i] - max).exp();
            out.data[start + i] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        for i in 0..dim {
            out.data[start + i] *= inv;
        }
    }
    out
}

pub fn softmax_last_backward(softmax: &Tensor, grad: &Tensor) -> Tensor {
    let dim = *softmax.shape.last().expect("empty tensor");
    let rows = softmax.numel() / dim;
    let mut dx = Tensor::zeros_like(softmax);
    for r in 0..rows {
        let start = r * dim;
        let mut dot = 0.0;
        for i in 0..dim {
            dot += grad.data[start + i] * softmax.data[start + i];
        }
        for i in 0..dim {
            let s = softmax.data[start + i];
            dx.data[start + i] = s * (grad.data[start + i] - dot);
        }
    }
    dx
}

pub fn gelu(x: &Tensor) -> Tensor {
    let data = x.data.iter().map(|v| gelu_scalar(*v)).collect();
    Tensor::from_vec(data, x.shape.clone())
}

pub fn gelu_backward(x: &Tensor, grad: &Tensor) -> Tensor {
    let data = x
        .data
        .iter()
        .zip(grad.data.iter())
        .map(|(v, g)| g * gelu_grad_scalar(*v))
        .collect();
    Tensor::from_vec(data, x.shape.clone())
}

fn gelu_scalar(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_grad_scalar(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    let u = c * (x + 0.044715 * x * x * x);
    let t = u.tanh();
    let sech2 = 1.0 - t * t;
    let du = c * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * sech2 * du
}

pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f32) -> (Tensor, Tensor, Tensor) {
    let dim = *x.shape.last().expect("empty tensor");
    assert_eq!(gamma.shape, vec![dim]);
    assert_eq!(beta.shape, vec![dim]);
    let rows = x.numel() / dim;
    let mut y = Tensor::zeros_like(x);
    let mut mean = vec![0.0; rows];
    let mut rstd = vec![0.0; rows];
    for r in 0..rows {
        let start = r * dim;
        let mut mu = 0.0;
        for d in 0..dim {
            mu += x.data[start + d];
        }
        mu /= dim as f32;
        let mut var = 0.0;
        for d in 0..dim {
            let diff = x.data[start + d] - mu;
            var += diff * diff;
        }
        var /= dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        mean[r] = mu;
        rstd[r] = inv;
        for d in 0..dim {
            let xhat = (x.data[start + d] - mu) * inv;
            y.data[start + d] = xhat * gamma.data[d] + beta.data[d];
        }
    }
    (
        y,
        Tensor::from_vec(mean, vec![rows]),
        Tensor::from_vec(rstd, vec![rows]),
    )
}

pub fn layer_norm_backward(
    x: &Tensor,
    gamma: &Tensor,
    grad: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
) -> (Tensor, Tensor, Tensor) {
    let dim = *x.shape.last().expect("empty tensor");
    let rows = x.numel() / dim;
    let mut dx = Tensor::zeros_like(x);
    let mut dgamma = vec![0.0; dim];
    let mut dbeta = vec![0.0; dim];
    let d_f = dim as f32;
    for r in 0..rows {
        let start = r * dim;
        let mu = mean.data[r];
        let inv = rstd.data[r];
        let mut sum_dxhat = 0.0;
        let mut sum_dxhat_xhat = 0.0;
        let mut dxhat = vec![0.0; dim];
        for d in 0..dim {
            let xhat = (x.data[start + d] - mu) * inv;
            dgamma[d] += grad.data[start + d] * xhat;
            dbeta[d] += grad.data[start + d];
            dxhat[d] = grad.data[start + d] * gamma.data[d];
            sum_dxhat += dxhat[d];
            sum_dxhat_xhat += dxhat[d] * xhat;
        }
        for d in 0..dim {
            let xhat = (x.data[start + d] - mu) * inv;
            dx.data[start + d] = (inv / d_f) * (d_f * dxhat[d] - sum_dxhat - xhat * sum_dxhat_xhat);
        }
    }
    (
        dx,
        Tensor::from_vec(dgamma, vec![dim]),
        Tensor::from_vec(dbeta, vec![dim]),
    )
}

pub fn embed(weight: &Tensor, indices: &[usize], batch: usize, seq: usize) -> Tensor {
    assert_eq!(weight.rank(), 2);
    let (vocab, dim) = (weight.shape[0], weight.shape[1]);
    assert_eq!(indices.len(), batch * seq);
    let mut out = Tensor::zeros(&[batch, seq, dim]);
    for (i, &idx) in indices.iter().enumerate() {
        assert!(idx < vocab, "token id {idx} out of range");
        let src = idx * dim;
        let dst = i * dim;
        out.data[dst..dst + dim].copy_from_slice(&weight.data[src..src + dim]);
    }
    out
}

pub fn embed_backward(weight: &Tensor, indices: &[usize], grad: &Tensor) -> Tensor {
    let (vocab, dim) = (weight.shape[0], weight.shape[1]);
    let mut dw = Tensor::zeros(&[vocab, dim]);
    for (i, &idx) in indices.iter().enumerate() {
        let src = i * dim;
        let dst = idx * dim;
        for d in 0..dim {
            dw.data[dst + d] += grad.data[src + d];
        }
    }
    dw
}

pub fn linear_3d(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Tensor {
    // x [B, T, In], weight [Out, In], bias [Out] -> [B, T, Out]
    assert_eq!(x.rank(), 3);
    let (b, t, in_dim) = (x.shape[0], x.shape[1], x.shape[2]);
    let (out_dim, in2) = (weight.shape[0], weight.shape[1]);
    assert_eq!(in_dim, in2);
    let flat = x.reshape(&[b * t, in_dim]);
    let mut y = matmul_bt(&flat, weight);
    y = add_bias(&y, bias);
    y.reshape(&[b, t, out_dim])
}

pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> (Tensor, Tensor) {
    // logits [N, V], returns (mean loss scalar, softmax)
    assert_eq!(logits.rank(), 2);
    let (n, vocab) = (logits.shape[0], logits.shape[1]);
    assert_eq!(targets.len(), n);
    let probs = softmax_last(logits);
    let mut loss = 0.0;
    for i in 0..n {
        let t = targets[i];
        assert!(t < vocab, "target {t} out of range");
        let p = probs.data[i * vocab + t].max(1e-12);
        loss -= p.ln();
    }
    loss /= n as f32;
    (Tensor::scalar(loss), probs)
}

pub fn cross_entropy_backward(probs: &Tensor, targets: &[usize], grad_loss: f32) -> Tensor {
    let (n, vocab) = (probs.shape[0], probs.shape[1]);
    let mut dlogits = probs.clone();
    for i in 0..n {
        dlogits.data[i * vocab + targets[i]] -= 1.0;
    }
    let scale = grad_loss / n as f32;
    dlogits.scale(scale);
    dlogits
}

pub fn idx4(
    _b: usize,
    h: usize,
    m: usize,
    n: usize,
    bi: usize,
    hi: usize,
    i: usize,
    j: usize,
) -> usize {
    (((bi * h + hi) * m + i) * n) + j
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?})", self.shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_identity() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let i = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let c = matmul(&a, &i);
        assert_eq!(c.data, a.data);
    }

    #[test]
    fn softmax_sums_to_one() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0], vec![2, 3]);
        let s = softmax_last(&x);
        let row0: f32 = s.data[0..3].iter().sum();
        let row1: f32 = s.data[3..6].iter().sum();
        assert!((row0 - 1.0).abs() < 1e-5);
        assert!((row1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn causal_mask_blocks_future() {
        let scores = Tensor::from_vec(vec![1.0; 4], vec![1, 1, 2, 2]);
        let masked = causal_mask(&scores);
        assert_eq!(masked.data[0], 1.0);
        assert!(masked.data[1] < -1.0e8);
        assert_eq!(masked.data[2], 1.0);
        assert_eq!(masked.data[3], 1.0);
    }
}
