use crate::rng::Rng;
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct Parameter {
    pub name: String,
    pub value: Tensor,
    pub grad: Tensor,
}

impl Parameter {
    pub fn new(name: impl Into<String>, value: Tensor) -> Self {
        let grad = Tensor::zeros_like(&value);
        Self {
            name: name.into(),
            value,
            grad,
        }
    }

    pub fn zeros(name: impl Into<String>, shape: &[usize]) -> Self {
        Self::new(name, Tensor::zeros(shape))
    }

    pub fn ones(name: impl Into<String>, shape: &[usize]) -> Self {
        let mut value = Tensor::zeros(shape);
        value.fill(1.0);
        Self::new(name, value)
    }

    pub fn randn(name: impl Into<String>, shape: &[usize], std: f32, rng: &mut Rng) -> Self {
        Self::new(name, Tensor::randn(shape, std, rng))
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }
}
