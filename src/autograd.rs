use crate::tensor::{self, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tid(pub usize);

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    Add(Tid, Tid),
    AddBias(Tid, Tid),
    AddPositional(Tid, Tid),
    MulScalar(Tid, f32),
    MatMul(Tid, Tid),
    MatMulBt(Tid, Tid),
    BatchedMatMul(Tid, Tid),
    BatchedMatMulBt(Tid, Tid),
    SplitHeads {
        x: Tid,
    },
    MergeHeads(Tid),
    CausalMask(Tid),
    SoftmaxLast(Tid),
    Gelu(Tid),
    LayerNorm {
        x: Tid,
        gamma: Tid,
        beta: Tid,
        mean: Tensor,
        rstd: Tensor,
    },
    Embed {
        weight: Tid,
        indices: Vec<usize>,
    },
    Reshape(Tid),
    CrossEntropy {
        logits: Tid,
        probs: Tensor,
        targets: Vec<usize>,
    },
    Linear3d {
        x: Tid,
        weight: Tid,
        bias: Tid,
    },
}

#[derive(Clone, Debug)]
struct Node {
    value: Tensor,
    grad: Tensor,
    op: Op,
}

#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, value: Tensor) -> Tid {
        self.push(value, Op::Leaf)
    }

    pub fn value(&self, id: Tid) -> &Tensor {
        &self.nodes[id.0].value
    }

    pub fn grad(&self, id: Tid) -> &Tensor {
        &self.nodes[id.0].grad
    }

    pub fn add(&mut self, a: Tid, b: Tid) -> Tid {
        let value = tensor::add(self.value(a), self.value(b));
        self.push(value, Op::Add(a, b))
    }

    pub fn add_bias(&mut self, x: Tid, bias: Tid) -> Tid {
        let value = tensor::add_bias(self.value(x), self.value(bias));
        self.push(value, Op::AddBias(x, bias))
    }

    pub fn add_positional(&mut self, x: Tid, pos: Tid) -> Tid {
        let value = tensor::add_positional(self.value(x), self.value(pos));
        self.push(value, Op::AddPositional(x, pos))
    }

    pub fn mul_scalar(&mut self, x: Tid, factor: f32) -> Tid {
        let value = tensor::mul_scalar(self.value(x), factor);
        self.push(value, Op::MulScalar(x, factor))
    }

    pub fn matmul(&mut self, a: Tid, b: Tid) -> Tid {
        let value = tensor::matmul(self.value(a), self.value(b));
        self.push(value, Op::MatMul(a, b))
    }

    pub fn matmul_bt(&mut self, a: Tid, b: Tid) -> Tid {
        let value = tensor::matmul_bt(self.value(a), self.value(b));
        self.push(value, Op::MatMulBt(a, b))
    }

    pub fn batched_matmul(&mut self, a: Tid, b: Tid) -> Tid {
        let value = tensor::batched_matmul(self.value(a), self.value(b));
        self.push(value, Op::BatchedMatMul(a, b))
    }

    pub fn batched_matmul_bt(&mut self, a: Tid, b: Tid) -> Tid {
        let value = tensor::batched_matmul_bt(self.value(a), self.value(b));
        self.push(value, Op::BatchedMatMulBt(a, b))
    }

    pub fn split_heads(&mut self, x: Tid, n_heads: usize) -> Tid {
        let value = tensor::split_heads(self.value(x), n_heads);
        self.push(value, Op::SplitHeads { x })
    }

    pub fn merge_heads(&mut self, x: Tid) -> Tid {
        let value = tensor::merge_heads(self.value(x));
        self.push(value, Op::MergeHeads(x))
    }

    pub fn causal_mask(&mut self, scores: Tid) -> Tid {
        let value = tensor::causal_mask(self.value(scores));
        self.push(value, Op::CausalMask(scores))
    }

    pub fn softmax_last(&mut self, x: Tid) -> Tid {
        let value = tensor::softmax_last(self.value(x));
        self.push(value, Op::SoftmaxLast(x))
    }

    pub fn gelu(&mut self, x: Tid) -> Tid {
        let value = tensor::gelu(self.value(x));
        self.push(value, Op::Gelu(x))
    }

    pub fn layer_norm(&mut self, x: Tid, gamma: Tid, beta: Tid, eps: f32) -> Tid {
        let (value, mean, rstd) =
            tensor::layer_norm(self.value(x), self.value(gamma), self.value(beta), eps);
        self.push(
            value,
            Op::LayerNorm {
                x,
                gamma,
                beta,
                mean,
                rstd,
            },
        )
    }

    pub fn embed(&mut self, weight: Tid, indices: &[usize], batch: usize, seq: usize) -> Tid {
        let value = tensor::embed(self.value(weight), indices, batch, seq);
        self.push(
            value,
            Op::Embed {
                weight,
                indices: indices.to_vec(),
            },
        )
    }

    pub fn reshape(&mut self, x: Tid, shape: &[usize]) -> Tid {
        let value = self.value(x).reshape(shape);
        self.push(value, Op::Reshape(x))
    }

    pub fn linear_3d(&mut self, x: Tid, weight: Tid, bias: Tid) -> Tid {
        let value = tensor::linear_3d(self.value(x), self.value(weight), self.value(bias));
        self.push(value, Op::Linear3d { x, weight, bias })
    }

    pub fn cross_entropy(&mut self, logits: Tid, targets: &[usize]) -> Tid {
        let (loss, probs) = tensor::cross_entropy(self.value(logits), targets);
        self.push(
            loss,
            Op::CrossEntropy {
                logits,
                probs,
                targets: targets.to_vec(),
            },
        )
    }

    pub fn backward(&mut self, loss: Tid) {
        for node in &mut self.nodes {
            node.grad = Tensor::zeros_like(&node.value);
        }
        self.nodes[loss.0].grad.data[0] = 1.0;

        for i in (0..self.nodes.len()).rev() {
            self.apply_backward(i);
        }
    }

    fn push(&mut self, value: Tensor, op: Op) -> Tid {
        let id = Tid(self.nodes.len());
        let grad = Tensor::zeros_like(&value);
        self.nodes.push(Node { value, grad, op });
        id
    }

    fn apply_backward(&mut self, i: usize) {
        let op = self.nodes[i].op.clone();
        let grad = self.nodes[i].grad.clone();
        let value = self.nodes[i].value.clone();

        match op {
            Op::Leaf => {}
            Op::Add(a, b) => {
                self.nodes[a.0].grad.add_assign(&grad);
                self.nodes[b.0].grad.add_assign(&grad);
            }
            Op::AddBias(x, bias) => {
                self.nodes[x.0].grad.add_assign(&grad);
                let db = tensor::add_bias_backward(&grad, self.nodes[bias.0].value.shape[0]);
                self.nodes[bias.0].grad.add_assign(&db);
            }
            Op::AddPositional(x, pos) => {
                self.nodes[x.0].grad.add_assign(&grad);
                let max_t = self.nodes[pos.0].value.shape[0];
                let d = self.nodes[pos.0].value.shape[1];
                let dpos = tensor::add_positional_backward(&grad, max_t, d);
                self.nodes[pos.0].grad.add_assign(&dpos);
            }
            Op::MulScalar(x, factor) => {
                let dx = tensor::mul_scalar(&grad, factor);
                self.nodes[x.0].grad.add_assign(&dx);
            }
            Op::MatMul(a, b) => {
                let a_val = self.nodes[a.0].value.clone();
                let b_val = self.nodes[b.0].value.clone();
                let da = tensor::matmul(&grad, &tensor::transpose2d(&b_val));
                let db = tensor::matmul(&tensor::transpose2d(&a_val), &grad);
                self.nodes[a.0].grad.add_assign(&da);
                self.nodes[b.0].grad.add_assign(&db);
            }
            Op::MatMulBt(a, b) => {
                // C = A @ B^T
                let a_val = self.nodes[a.0].value.clone();
                let b_val = self.nodes[b.0].value.clone();
                let da = tensor::matmul(&grad, &b_val);
                let db = tensor::matmul(&tensor::transpose2d(&grad), &a_val);
                self.nodes[a.0].grad.add_assign(&da);
                self.nodes[b.0].grad.add_assign(&db);
            }
            Op::BatchedMatMul(a, b) => {
                let a_val = self.nodes[a.0].value.clone();
                let b_val = self.nodes[b.0].value.clone();
                let b_t = transpose_last2(&b_val);
                let a_t = transpose_last2(&a_val);
                let da = tensor::batched_matmul(&grad, &b_t);
                let db = tensor::batched_matmul(&a_t, &grad);
                self.nodes[a.0].grad.add_assign(&da);
                self.nodes[b.0].grad.add_assign(&db);
            }
            Op::BatchedMatMulBt(a, b) => {
                // C = A @ B^T over last two dims
                let a_val = self.nodes[a.0].value.clone();
                let b_val = self.nodes[b.0].value.clone();
                let da = tensor::batched_matmul(&grad, &b_val);
                let db = tensor::batched_matmul(&transpose_last2(&grad), &a_val);
                self.nodes[a.0].grad.add_assign(&da);
                self.nodes[b.0].grad.add_assign(&db);
            }
            Op::SplitHeads { x } => {
                let dx = tensor::merge_heads(&grad);
                self.nodes[x.0].grad.add_assign(&dx);
            }
            Op::MergeHeads(x) => {
                let dx = tensor::split_heads(&grad, self.nodes[x.0].value.shape[1]);
                self.nodes[x.0].grad.add_assign(&dx);
            }
            Op::CausalMask(scores) => {
                let mut ds = grad.clone();
                let t = ds.shape[2];
                let (b, h) = (ds.shape[0], ds.shape[1]);
                for bi in 0..b {
                    for hi in 0..h {
                        for qi in 0..t {
                            for kj in 0..t {
                                if kj > qi {
                                    ds.data[tensor::idx4(b, h, t, t, bi, hi, qi, kj)] = 0.0;
                                }
                            }
                        }
                    }
                }
                self.nodes[scores.0].grad.add_assign(&ds);
            }
            Op::SoftmaxLast(_) => {
                let dx = tensor::softmax_last_backward(&value, &grad);
                if let Op::SoftmaxLast(x) = self.nodes[i].op {
                    self.nodes[x.0].grad.add_assign(&dx);
                }
            }
            Op::Gelu(x) => {
                let x_val = self.nodes[x.0].value.clone();
                let dx = tensor::gelu_backward(&x_val, &grad);
                self.nodes[x.0].grad.add_assign(&dx);
            }
            Op::LayerNorm {
                x,
                gamma,
                beta,
                mean,
                rstd,
            } => {
                let x_val = self.nodes[x.0].value.clone();
                let gamma_val = self.nodes[gamma.0].value.clone();
                let (dx, dgamma, dbeta) =
                    tensor::layer_norm_backward(&x_val, &gamma_val, &grad, &mean, &rstd);
                self.nodes[x.0].grad.add_assign(&dx);
                self.nodes[gamma.0].grad.add_assign(&dgamma);
                self.nodes[beta.0].grad.add_assign(&dbeta);
            }
            Op::Embed { weight, indices } => {
                let w = self.nodes[weight.0].value.clone();
                let dw = tensor::embed_backward(&w, &indices, &grad);
                self.nodes[weight.0].grad.add_assign(&dw);
            }
            Op::Reshape(x) => {
                let shape = self.nodes[x.0].value.shape.clone();
                let dx = grad.reshape(&shape);
                self.nodes[x.0].grad.add_assign(&dx);
            }
            Op::CrossEntropy {
                logits,
                probs,
                targets,
            } => {
                let dlogits = tensor::cross_entropy_backward(&probs, &targets, grad.data[0]);
                self.nodes[logits.0].grad.add_assign(&dlogits);
            }
            Op::Linear3d { x, weight, bias } => {
                let x_val = self.nodes[x.0].value.clone();
                let w_val = self.nodes[weight.0].value.clone();
                let (b, t, in_dim) = (x_val.shape[0], x_val.shape[1], x_val.shape[2]);
                let out_dim = w_val.shape[0];
                let dy = grad.reshape(&[b * t, out_dim]);
                let x_flat = x_val.reshape(&[b * t, in_dim]);
                let dx = tensor::matmul(&dy, &w_val).reshape(&[b, t, in_dim]);
                let dw = tensor::matmul(&tensor::transpose2d(&dy), &x_flat);
                let db = tensor::add_bias_backward(&dy, out_dim);
                self.nodes[x.0].grad.add_assign(&dx);
                self.nodes[weight.0].grad.add_assign(&dw);
                self.nodes[bias.0].grad.add_assign(&db);
            }
        }
    }
}

fn transpose_last2(x: &Tensor) -> Tensor {
    assert_eq!(x.rank(), 4);
    let (b, h, m, n) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let mut out = Tensor::zeros(&[b, h, n, m]);
    for bi in 0..b {
        for hi in 0..h {
            for i in 0..m {
                for j in 0..n {
                    let src = tensor::idx4(b, h, m, n, bi, hi, i, j);
                    let dst = tensor::idx4(b, h, n, m, bi, hi, j, i);
                    out.data[dst] = x.data[src];
                }
            }
        }
    }
    out
}
