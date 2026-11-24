//! DenseLines core (see [`core`]) plus optional Python bindings (feature `python`).
pub mod core;
pub use crate::core::*;

#[cfg(feature = "python")]
mod py;
