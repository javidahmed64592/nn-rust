use crate::matrix::Matrix;

#[derive(Clone, Copy, Debug)]
pub enum Activation {
    Sigmoid,
    Tanh,
    ReLU,
}

impl Activation {
    /// Apply the activation elementwise to the pre-activation matrix `z`.
    pub fn apply(&self, z: &Matrix) -> Matrix {
        match self {
            Activation::Sigmoid => z.map(|x| 1.0 / (1.0 + (-x).exp())),
            Activation::Tanh => z.map(|x| x.tanh()),
            Activation::ReLU => z.map(|x| x.max(0.0)),
        }
    }

    /// Derivative of the activation, evaluated from the *output* `a = apply(z)`.
    pub fn derivative_from_output(&self, a: &Matrix) -> Matrix {
        match self {
            Activation::Sigmoid => a.map(|x| x * (1.0 - x)),
            Activation::Tanh => a.map(|x| 1.0 - x * x),
            Activation::ReLU => a.map(|x| if x > 0.0 { 1.0 } else { 0.0 }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid() {
        let z = Matrix::new(1, 1, vec![0.0]);
        let a = Activation::Sigmoid.apply(&z);
        assert!((a.data[0] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_tanh() {
        let z = Matrix::new(1, 1, vec![0.0]);
        let a = Activation::Tanh.apply(&z);
        assert!((a.data[0] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn test_relu() {
        let z = Matrix::new(1, 3, vec![-1.0, 0.0, 2.0]);
        let a = Activation::ReLU.apply(&z);
        assert_eq!(a.data, vec![0.0, 0.0, 2.0]);
    }
}
