//! A small neural network written from scratch, with no machine learning libraries.
//!
//! A [`network::Network`] is a stack of fully-connected [`layer::Layer`]s, trained with
//! stochastic gradient descent on the mean squared error.

pub mod activations;
pub mod layer;
pub mod loss;
pub mod matrix;
pub mod network;
