use crate::fabric::LocalZone;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum BvGroup {
    Torso,
    Neck,
    Pelvis,
    ArmL,
    ArmR,
    LegL,
    LegR,
}

/// Fitted elliptic-cylinder / capsule bounding volume around an avatar anatomical segment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoundingVolume {
    pub group: BvGroup,
    pub center: [f32; 3],
    pub axis: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub height: f32,
    pub rx: f32,
    pub rz: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SuperimposeMode {
    Over,
    Under,
    Side,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArrangeSpecV2 {
    BvWrap {
        group: BvGroup,
        /// Normalized height along BV axis in [0, 1].
        h_norm: f32,
        /// Azimuthal angle around BV axis in degrees [-180, 180] (0 = front +forward).
        theta_deg: f32,
        /// Extra radial clearance in mm beyond BV surface.
        #[serde(default = "default_bv_clearance")]
        offset_mm: f32,
        /// Fraction of cylinder circumference wrapped (0 = flat tangent, 1 = curved wrap).
        #[serde(default = "default_one")]
        curvature_ratio: f32,
    },
    Superimpose {
        target_panel: String,
        mode: SuperimposeMode,
        /// Explicit offset in mm; None auto-computes sum of both panels' collision thicknesses.
        #[serde(default)]
        offset_mm: Option<f32>,
    },
    LayerClone {
        source_panel: String,
        mode: SuperimposeMode,
        #[serde(default = "default_true")]
        turned_seam: bool,
    },
    Manual {
        translation: [f32; 3],
        rotation_euler_deg: [f32; 3],
    },
}

fn default_bv_clearance() -> f32 {
    8.0
}
fn default_one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MeshMode {
    Tri,
    QuadAligned,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamedEdge {
    pub name: String,
    /// Indices into `outer_loop` forming this contiguous boundary edge chain.
    pub vertex_indices: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InternalLine {
    pub id: String,
    pub points_2d: Vec<[f32; 2]>,
    #[serde(default)]
    pub fold_angle_deg: Option<f32>,
    #[serde(default)]
    pub fold_strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalRefinement {
    pub edge_or_line: String,
    pub target_particle_distance_mm: f32,
    pub band_width_mm: f32,
}

/// Complete 2D panel specification for headless meshing & multi-layer draping.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PanelSpecV2 {
    pub id: String,
    pub fabric: String,
    #[serde(default)]
    pub layer: i32,
    #[serde(default)]
    pub grain_deg: f32,
    #[serde(default = "default_particle_distance")]
    pub particle_distance_mm: f32,
    #[serde(default = "default_mesh_mode")]
    pub mesh_mode: MeshMode,
    /// Counter-clockwise outer boundary polyline in meters.
    pub outer_loop: Vec<[f32; 2]>,
    /// Named boundary edge ranges over `outer_loop`.
    #[serde(default)]
    pub named_edges: Vec<NamedEdge>,
    /// Interior cutout loops (clockwise or auto-oriented) in meters.
    #[serde(default)]
    pub holes: Vec<Vec<[f32; 2]>>,
    #[serde(default)]
    pub internal_lines: Vec<InternalLine>,
    #[serde(default)]
    pub zones: Vec<LocalZone>,
    #[serde(default)]
    pub local_refinements: Vec<LocalRefinement>,
    #[serde(default)]
    pub arrange: Option<ArrangeSpecV2>,
}

fn default_particle_distance() -> f32 {
    12.0
}
fn default_mesh_mode() -> MeshMode {
    MeshMode::Tri
}
