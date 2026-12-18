[![Rust](https://img.shields.io/badge/Rust-1.95.0-blue?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/javidahmed64592/nn-rust/ci.yml?branch=main&style=flat-square&label=CI&logo=github)](https://github.com/javidahmed64592/nn-rust/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/github/actions/workflow/status/javidahmed64592/nn-rust/docs.yml?branch=main&style=flat-square&label=Docs&logo=github)](https://github.com/javidahmed64592/nn-rust/actions/workflows/docs.yml)
[![Release](https://img.shields.io/github/actions/workflow/status/javidahmed64592/nn-rust/release.yml?style=flat-square&label=Release&logo=github)](https://github.com/javidahmed64592/nn-rust/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<!-- omit from toc -->
# nn-rust

A neural network written from scratch in Rust, without any machine learning libraries.

<!-- omit from toc -->
## Table of Contents

- [Running](#running)
- [How It Works](#how-it-works)
- [License](#license)

## Running

```sh
cargo run --release
```

This trains a network with two inputs, four hidden neurons and one output to compute XOR, and prints its predictions. XOR can't be learned without a hidden layer, so it shows that training works through every layer.

## How It Works

- `Matrix` holds the numbers, and does the matrix arithmetic that the network needs.
- `Activation` is sigmoid, tanh or ReLU, with its derivative.
- `Layer` is a fully-connected layer. Its forward pass computes `activation(W·a + b)`, and its backward pass updates its weights and biases and returns the gradient for the layer before it.
- `Network` stacks layers, and trains them with stochastic gradient descent on the mean squared error, one example at a time.

For development, see the [maintenance guide](docs/maintenance_guide.md).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
