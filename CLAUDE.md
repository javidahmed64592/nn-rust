# NN Rust

A neural network written from scratch, with no machine learning libraries. The binary trains it on XOR.
Repository files such as the CI workflows come from [template-rust](https://github.com/javidahmed64592/template-rust). This project has its own copies, so copy changes across by hand.

## Layout

- `src/matrix.rs` - `Matrix`, a dense matrix of `f64`, with its arithmetic
- `src/activations.rs` - `Activation`: sigmoid, tanh and ReLU, with their derivatives
- `src/layer.rs` - `Layer`, a fully-connected layer with forward and backward passes
- `src/loss.rs` - The mean squared error and its derivative
- `src/network.rs` - `Network`, a stack of layers, and training it
- `src/lib.rs` - The module list
- `src/main.rs` - Trains a network on XOR and prints its predictions
- `docs/maintenance_guide.md` - Development guide, included in the published documentation

## Rules That Are Easy to Break

- **Inputs and outputs are column vectors** with shape (n, 1). A row vector fails the matrices' shape checks.
- **`Layer::backward` needs the `forward` call before it.** It uses the input and output that `forward` saved, and updates the weights as it goes.
- **Activation derivatives take the activation's output, not its input.** The layer only keeps its output.
- **`.github/workflows/release.yml` is generated.** Change `dist-workspace.toml` and run `dist generate` instead of editing it. CI fails if they don't match.
- **The IDs in `Cargo.toml` and `wix/main.wxs` must match,** and every project needs its own. Windows treats applications with the same IDs as one application.
- **Pushing a version tag publishes a release.** Merging doesn't.

## Commands

```sh
cargo run --release                          # Train on XOR
cargo test                                   # Run tests
cargo clippy --all-targets -- -D warnings    # Linting
cargo fmt                                    # Formatting
cargo deny check                             # Check dependencies
cargo doc --no-deps --open                   # Build and open the documentation
dist generate --check                        # Check that the release workflow is up to date
```

## Conventions

- Doc comments on everything, including modules and tests. `missing_docs` is a warning, and CI treats warnings as errors.
- The version must match in `Cargo.toml` and `Cargo.lock`.
