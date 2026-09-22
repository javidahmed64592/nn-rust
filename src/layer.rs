use crate::activations::Activation;
use crate::matrix::Matrix;

/// A single fully-connected layer: z = W*a_prev + b, a = activation(z).
pub struct Layer {
    pub weights: Matrix, // shape (n_out, n_in)
    pub biases: Matrix,  // shape (n_out, 1)
    pub activation: Activation,

    // Cached from the last forward() call, needed by backward().
    last_input: Option<Matrix>,  // a_prev, shape (n_in, 1)
    last_output: Option<Matrix>, // a = activation(z), shape (n_out, 1)
}

impl Layer {
    pub fn new(n_in: usize, n_out: usize, activation: Activation) -> Self {
        // He-style scaling: sqrt(2 / n_in)
        let scale = (2.0 / n_in as f64).sqrt();
        Layer {
            weights: Matrix::random(n_out, n_in, scale),
            biases: Matrix::zeros(n_out, 1),
            activation,
            last_input: None,
            last_output: None,
        }
    }

    /// input: column vector (n_in, 1). Returns activation output (n_out, 1).
    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        let z = &self.weights.multiply(input) + &self.biases;
        let a = self.activation.apply(&z);
        self.last_input = Some(input.clone());
        self.last_output = Some(a.clone());
        a
    }

    /// grad_output: dL/da for THIS layer's output, shape (n_out, 1).
    /// Updates this layer's weights/biases in place and returns dL/da_prev,
    /// i.e. the gradient to hand to the previous layer's backward().
    pub fn backward(&mut self, grad_output: &Matrix, learning_rate: f64) -> Matrix {
        let a = self
            .last_output
            .as_ref()
            .expect("backward() called before forward()");
        let input = self
            .last_input
            .as_ref()
            .expect("backward() called before forward()");

        // delta = dL/dz = dL/da * da/dz
        let delta = grad_output.hadamard(&self.activation.derivative_from_output(a));

        // dL/dW = delta * a_prev^T,  dL/db = delta
        let grad_weights = delta.multiply(&input.transpose());
        let grad_biases = delta.clone();

        // dL/da_prev = W^T * delta  (computed BEFORE updating weights)
        let grad_input = self.weights.transpose().multiply(&delta);

        self.weights = &self.weights - &grad_weights.scale(learning_rate);
        self.biases = &self.biases - &grad_biases.scale(learning_rate);

        grad_input
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_backward() {
        let mut layer = Layer::new(2, 2, Activation::ReLU);
        let input = Matrix::new(2, 1, vec![1.0, -1.0]);
        let output = layer.forward(&input);
        assert_eq!(output.rows, 2);
        assert_eq!(output.cols, 1);

        let grad_output = Matrix::new(2, 1, vec![0.1, 0.2]);
        let grad_input = layer.backward(&grad_output, 0.01);
        assert_eq!(grad_input.rows, 2);
        assert_eq!(grad_input.cols, 1);
    }
}
