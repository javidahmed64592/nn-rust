//! The mean squared error, which training minimises.

use crate::matrix::Matrix;

/// Mean squared error: (1 / 2n) * sum((target - prediction)^2)
pub fn mse(prediction: &Matrix, target: &Matrix) -> f64 {
    let diff = target - prediction;
    diff.hadamard(&diff).sum() / (2.0 * prediction.rows as f64)
}

/// d(mse)/d(prediction) = (prediction - target) / n
pub fn mse_derivative(prediction: &Matrix, target: &Matrix) -> Matrix {
    (prediction - target).scale(1.0 / prediction.rows as f64)
}

/// Tests of the loss and its derivative.
#[cfg(test)]
mod tests {
    use super::*;

    /// The loss of a perfect prediction is 0.
    #[test]
    fn test_mse_zero_when_equal() {
        let a = Matrix::new(2, 1, vec![1.0, 2.0]);
        assert_eq!(mse(&a, &a), 0.0);
    }

    /// The derivative is the difference divided by the number of outputs.
    #[test]
    fn test_mse_derivative() {
        let pred = Matrix::new(2, 1, vec![1.0, 3.0]);
        let target = Matrix::new(2, 1, vec![0.0, 1.0]);
        // (pred - target) / n = [1.0, 2.0] / 2 = [0.5, 1.0]
        let d = mse_derivative(&pred, &target);
        assert_eq!(d.data, vec![0.5, 1.0]);
    }
}
