//! Marvelous Designer / CLO 3D-aligned 2D Pattern CAD & Processing Engine in pure Rust 2024.
//!
//! Provides:
//! - `curve`: Adaptive cubic/quadratic Bezier sampling, Walk Pattern & Edge Trueing, Smooth Curve fillets.
//! - `ops`: Cut & Sew, Merge, Unfold, Symmetric Clone, Edge/Internal Darts, Dart Rotation/Transfer,
//!   Slash & Spread (Fullness), Offset as Internal Line / Seam Allowance, Pleat Generator, Grading, Notches.
//! - `flatten`: 3D-Pen surface flattening via LSCM (Conformal) + ARAP (As-Rigid-As-Possible) solver.
//! - `cad_io`: Bidirectional AAMA / ASTM D6673 `.dxf` import/export and OBJ UV inverse pattern extraction.
//! - `library`: Modular GarmentCode-style parametric pattern component builders.

pub mod brep;
pub mod cad_io;
pub mod curve;
pub mod flatten;
pub mod heal_and_export;
pub mod library;
pub mod ops;

pub use brep::*;
pub use cad_io::*;
pub use curve::*;
pub use flatten::*;
pub use heal_and_export::*;
pub use library::*;
pub use ops::*;

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum PatternError {
    #[error("invalid geometry in panel '{panel}': {reason}")]
    InvalidGeometry { panel: String, reason: String },
    #[error("named edge '{edge}' not found on panel '{panel}'")]
    UnknownEdge { panel: String, edge: String },
    #[error("invalid parameter '{param}': {reason}")]
    InvalidParam { param: String, reason: String },
    #[error("CAD I/O parse error: {0}")]
    CadParse(String),
    #[error("3D surface flattening failed: {0}")]
    FlattenFailed(String),
}
