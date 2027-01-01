pub mod arrange;
pub mod diagnostics;
pub mod fabric;
pub mod pod;
pub mod seam;

pub use arrange::*;
pub use diagnostics::*;
pub use fabric::*;
pub use pod::*;
pub use seam::*;

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum IrError {
    #[error("non-finite value in field '{field}': {value}")]
    NonFinite { field: String, value: f32 },
    #[error("invalid parameter '{field}': {reason}")]
    InvalidParam { field: String, reason: String },
    #[error("unknown fabric preset '{0}'")]
    UnknownPreset(String),
}
