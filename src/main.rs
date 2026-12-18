//! Trains a small network to compute XOR, and prints its predictions.

use nn_rust::activations::Activation;
use nn_rust::matrix::Matrix;
use nn_rust::network::Network;

/// Trains a network with two inputs, four hidden neurons and one output on XOR.
fn main() {
    // XOR: not linearly separable, so it's a good minimal check that backprop
    // through a hidden layer is actually working (a single-layer network can't
    // learn it at all).
    let inputs = vec![
        Matrix::from_column(&[0.0, 0.0]),
        Matrix::from_column(&[0.0, 1.0]),
        Matrix::from_column(&[1.0, 0.0]),
        Matrix::from_column(&[1.0, 1.0]),
    ];
    let targets = vec![
        Matrix::from_column(&[0.0]),
        Matrix::from_column(&[1.0]),
        Matrix::from_column(&[1.0]),
        Matrix::from_column(&[0.0]),
    ];

    // 2 -> 4 (sigmoid) -> 1 (sigmoid)
    let mut net = Network::new(&[(2, 4, Activation::Sigmoid), (4, 1, Activation::Sigmoid)]);

    net.train(&inputs, &targets, 10_000, 0.5, 1_000);

    println!("\nResults after training:");
    for (x, y) in inputs.iter().zip(targets.iter()) {
        let pred = net.forward(x);
        println!(
            "input: [{:.0}, {:.0}]  target: {:.0}  prediction: {:.4}",
            x.get(0, 0),
            x.get(1, 0),
            y.get(0, 0),
            pred.get(0, 0)
        );
    }
}
