//! A stack of layers, and training it.

use crate::activations::Activation;
use crate::layer::Layer;
use crate::loss;
use crate::matrix::Matrix;

/// A neural network: layers that each feed the next.
pub struct Network {
    /// The layers, from input to output.
    layers: Vec<Layer>,
}

impl Network {
    /// `spec` is a list of (n_in, n_out, activation) for each layer, in order.
    /// E.g. for a 2-3-1 network: [(2, 3, Sigmoid), (3, 1, Sigmoid)]
    pub fn new(spec: &[(usize, usize, Activation)]) -> Self {
        let layers = spec
            .iter()
            .map(|&(n_in, n_out, act)| Layer::new(n_in, n_out, act))
            .collect();
        Network { layers }
    }

    /// Passes a column vector through every layer, and returns the output. Each layer remembers its input and output for the next backward pass.
    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        let mut a = input.clone();
        for layer in self.layers.iter_mut() {
            a = layer.forward(&a);
        }
        a
    }

    /// One gradient-descent step on a single (input, target) example.
    /// Returns the loss for this example, for logging.
    pub fn train_step(&mut self, input: &Matrix, target: &Matrix, learning_rate: f64) -> f64 {
        let prediction = self.forward(input);
        let example_loss = loss::mse(&prediction, target);

        let mut grad = loss::mse_derivative(&prediction, target);
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad, learning_rate);
        }

        example_loss
    }

    /// Train for `epochs` passes over the full dataset (plain SGD: one example at
    /// a time, no batching yet — see "next steps" for mini-batching).
    pub fn train(
        &mut self,
        inputs: &[Matrix],
        targets: &[Matrix],
        epochs: usize,
        learning_rate: f64,
        log_every: usize,
    ) {
        assert_eq!(inputs.len(), targets.len());
        for epoch in 0..epochs {
            let mut total_loss = 0.0;
            for (x, y) in inputs.iter().zip(targets.iter()) {
                total_loss += self.train_step(x, y, learning_rate);
            }
            if log_every > 0 && epoch % log_every == 0 {
                println!(
                    "epoch {:>6} | avg loss {:.6}",
                    epoch,
                    total_loss / inputs.len() as f64
                );
            }
        }
    }
}
