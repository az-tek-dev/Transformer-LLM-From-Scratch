use crate::nn::Parameter;

#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub t: i32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Adam {
    pub fn new(params: &[Parameter], lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            m: params.iter().map(|p| vec![0.0; p.value.numel()]).collect(),
            v: params.iter().map(|p| vec![0.0; p.value.numel()]).collect(),
        }
    }

    pub fn step(&mut self, params: &mut [Parameter]) {
        self.t += 1;
        let b1_corr = 1.0 - self.beta1.powi(self.t);
        let b2_corr = 1.0 - self.beta2.powi(self.t);

        for (i, param) in params.iter_mut().enumerate() {
            for j in 0..param.value.numel() {
                let g = param.grad.data[j];
                self.m[i][j] = self.beta1 * self.m[i][j] + (1.0 - self.beta1) * g;
                self.v[i][j] = self.beta2 * self.v[i][j] + (1.0 - self.beta2) * g * g;
                let m_hat = self.m[i][j] / b1_corr;
                let v_hat = self.v[i][j] / b2_corr;
                param.value.data[j] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

pub fn clip_grad_norm(params: &mut [Parameter], max_norm: f32) -> f32 {
    let mut sum_sq = 0.0;
    for p in params.iter() {
        for g in &p.grad.data {
            sum_sq += g * g;
        }
    }
    let norm = sum_sq.sqrt();
    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        for p in params.iter_mut() {
            p.grad.scale(scale);
        }
    }
    norm
}
