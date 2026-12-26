//! Windows-specific media services.

pub(crate) mod gpu;
pub mod mf;

pub use gpu::{abandon_d3d11, d3d11_generation, purge_d3d11, reset_d3d11};
