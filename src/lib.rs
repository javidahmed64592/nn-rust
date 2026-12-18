//! A small neural network written from scratch, with no machine learning libraries.
//!
//! A [`network::Network`] is a stack of fully-connected [`layer::Layer`]s, trained with
//! stochastic gradient descent on the mean squared error.
//!
//! See the [`maintenance_guide`] for how to set up a development environment.

pub mod activations;
pub mod layer;
pub mod loss;
pub mod matrix;
pub mod network;

#[cfg(doc)]
#[doc = include_str!("../docs/maintenance_guide.md")]
pub mod maintenance_guide {}
