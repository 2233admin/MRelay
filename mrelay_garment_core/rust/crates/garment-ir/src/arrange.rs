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

impl InternalLine {
    /// Effective fold angle in degrees (`180.0` = flat when omitted/None).
    pub fn effective_fold_angle_deg(&self) -> f32 {
        self.fold_angle_deg.unwrap_or(180.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalRefinement {
    pub edge_or_line: String,
    pub target_particle_distance_mm: f32,
    pub band_width_mm: f32,
}

/// Parametric 2D B-Rep anchor point (stable vertex identity across CAD edits).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnchorPoint2D {
    pub id: String,
    pub pos: [f32; 2],
    #[serde(default = "default_true")]
    pub corner: bool,
}

/// Analytic curve parameterization for a B-Rep panel edge (aligned with CLO/MD, Garment Particles, DressWild, and DXF).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CurveSegmentKind {
    Line,
    QuadraticBezier {
        ctrl: [f32; 2],
    },
    CubicBezier {
        ctrl1: [f32; 2],
        ctrl2: [f32; 2],
    },
    /// Circular arc defined by DXF bulge = tan(sweep_angle / 4).
    Arc {
        bulge: f32,
    },
}

/// Ordered parametric boundary edge referencing start/end anchor IDs with per-edge non-destructive seam allowance.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CurveEdge {
    pub id: String,
    pub name: String,
    pub start_anchor: String,
    pub end_anchor: String,
    pub curve: CurveSegmentKind,
    /// Per-edge non-destructive seam allowance in mm (0 = sew line equals cut line).
    #[serde(default)]
    pub seam_allowance_mm: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum NotchShape {
    #[default]
    Slit,
    VNotch,
    TNotch,
    Castle,
}

/// First-class tailoring notch attached to a named boundary edge or edge_id at normalized arc parameter `u in [0, 1]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NotchSpec {
    pub id: String,
    pub edge: String,
    pub u: f32,
    #[serde(default = "default_notch_depth")]
    pub depth_mm: f32,
    #[serde(default = "default_notch_width")]
    pub width_mm: f32,
    #[serde(default = "default_notch_count")]
    pub count: u8,
    #[serde(default)]
    pub shape: NotchShape,
}

fn default_notch_depth() -> f32 {
    4.0
}
fn default_notch_width() -> f32 {
    3.0
}
fn default_notch_count() -> u8 {
    1
}
fn default_strengthen_scale() -> f32 {
    4.0
}

/// Linked symmetry / instance relationship between two pattern panels (CLO/MD Symmetric Pattern with Sewing).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SymmetryRelationKind {
    InstanceClone,
    SymmetricMirrorX {
        #[serde(default)]
        axis_x: f32,
    },
    SymmetricMirrorY {
        #[serde(default)]
        axis_y: f32,
    },
    SymmetricAxis {
        axis_origin: [f32; 2],
        axis_dir: [f32; 2],
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SymmetryLinkSpec {
    pub id: String,
    pub source_panel: String,
    pub linked_panel: String,
    pub relation: SymmetryRelationKind,
    #[serde(default = "default_true")]
    pub mirror_seams: bool,
}

/// Point-wise industrial grading rule (`dx`, `dy` displacement in mm per size step) compatible with ASTM D6673 `.rul`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PointGradeRule {
    /// Anchor ID (for parametric B-Rep) or vertex index string (e.g., `"0"`, `"3"`) on `outer_loop`.
    pub anchor_or_vertex: String,
    pub dx_mm_per_size: f32,
    pub dy_mm_per_size: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GradingTableSpec {
    pub base_size: String,
    pub sizes: Vec<String>,
    pub rules: Vec<PointGradeRule>,
}

/// Complete 2D panel specification for headless meshing, parametric CAD B-Rep, & multi-layer draping.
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
    /// Counter-clockwise outer Sew Line boundary polyline in meters.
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
    /// Optional parametric B-Rep anchor points (2026–2027 Curve B-Rep).
    #[serde(default)]
    pub anchors: Vec<AnchorPoint2D>,
    /// Optional ordered parametric curve edges referencing `anchors`.
    #[serde(default)]
    pub curve_edges: Vec<CurveEdge>,
    /// First-class tailoring notches attached to boundary edges.
    #[serde(default)]
    pub notches: Vec<NotchSpec>,
    /// Default non-destructive seam allowance in mm (Sew Line in `outer_loop` remains untouched).
    #[serde(default)]
    pub seam_allowance_default_mm: f32,
    /// Optional cached Cut Line polygon (outer_loop offset by per-edge / default seam allowance).
    #[serde(default)]
    pub cut_loop: Vec<[f32; 2]>,
    /// Optional linked-editing symmetry group ID.
    #[serde(default)]
    pub symmetry_group: Option<String>,
    /// Point-wise ASTM/AAMA grading displacement rules (mm per size step).
    #[serde(default)]
    pub grading_rules: Vec<PointGradeRule>,
    /// MD Freeze: vertices have `inv_mass = 0` while remaining active collision obstacles.
    #[serde(default)]
    pub frozen: bool,
    /// MD Strengthen: temporarily boosts stretch, shear, and bending stiffness by `strengthen_scale`.
    #[serde(default)]
    pub strengthened: bool,
    /// Stiffness multiplier when `strengthened == true` (default `4.0`).
    #[serde(default = "default_strengthen_scale")]
    pub strengthen_scale: f32,
    /// MD Deactivate: skipped during integration, gravity, and collision.
    #[serde(default)]
    pub deactivated: bool,
    /// When `deactivated == true`, also disable sewing constraints touching this panel (default `true`).
    #[serde(default = "default_true")]
    pub deactivate_sewing: bool,
    /// MD Solidify strength in `[0, 1]` (blends rest shape / edge lengths toward simulated pose).
    #[serde(default)]
    pub solidify_strength: f32,
    /// MD Solidify dihedral angle retention strength in `[0, 1]`.
    #[serde(default)]
    pub solidify_angle_strength: f32,
    /// MD Warp Shrinkage multiplier (`< 1.0` shrinks rest length, `> 1.0` stretches; default `1.0`).
    #[serde(default = "default_one")]
    pub shrinkage_warp: f32,
    /// MD Weft Shrinkage multiplier (`< 1.0` shrinks rest length, `> 1.0` stretches; default `1.0`).
    #[serde(default = "default_one")]
    pub shrinkage_weft: f32,
    /// Physical / render thickness in mm for collision & Thick OBJ export (default `1.0`).
    #[serde(default = "default_one")]
    pub thickness_mm: f32,
}

impl Default for PanelSpecV2 {
    fn default() -> Self {
        Self {
            id: String::new(),
            fabric: "cotton_poplin".to_string(),
            layer: 0,
            grain_deg: 0.0,
            particle_distance_mm: default_particle_distance(),
            mesh_mode: default_mesh_mode(),
            outer_loop: Vec::new(),
            named_edges: Vec::new(),
            holes: Vec::new(),
            internal_lines: Vec::new(),
            zones: Vec::new(),
            local_refinements: Vec::new(),
            arrange: None,
            anchors: Vec::new(),
            curve_edges: Vec::new(),
            notches: Vec::new(),
            seam_allowance_default_mm: 0.0,
            cut_loop: Vec::new(),
            symmetry_group: None,
            grading_rules: Vec::new(),
            frozen: false,
            strengthened: false,
            strengthen_scale: default_strengthen_scale(),
            deactivated: false,
            deactivate_sewing: true,
            solidify_strength: 0.0,
            solidify_angle_strength: 0.0,
            shrinkage_warp: 1.0,
            shrinkage_weft: 1.0,
            thickness_mm: 1.0,
        }
    }
}

impl PanelSpecV2 {
    /// Validate parametric B-Rep metadata if present (anchors, curve edges, notches, seam allowance).
    pub fn validate_brep(&self) -> Result<(), crate::IrError> {
        if !self.seam_allowance_default_mm.is_finite() || self.seam_allowance_default_mm < 0.0 {
            return Err(crate::IrError::InvalidParam {
                field: format!("panel.{}.seam_allowance_default_mm", self.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        if !self.curve_edges.is_empty() {
            let mut anchor_ids = std::collections::HashSet::with_capacity(self.anchors.len());
            for a in &self.anchors {
                if !a.pos[0].is_finite() || !a.pos[1].is_finite() {
                    return Err(crate::IrError::NonFinite {
                        field: format!("panel.{}.anchor.{}", self.id, a.id),
                        value: a.pos[0],
                    });
                }
                if !anchor_ids.insert(a.id.as_str()) {
                    return Err(crate::IrError::InvalidParam {
                        field: format!("panel.{}.anchor.{}", self.id, a.id),
                        reason: "duplicate anchor id".into(),
                    });
                }
            }
            let mut edge_ids = std::collections::HashSet::with_capacity(self.curve_edges.len());
            for e in &self.curve_edges {
                if !edge_ids.insert(e.id.as_str()) {
                    return Err(crate::IrError::InvalidParam {
                        field: format!("panel.{}.curve_edge.{}", self.id, e.id),
                        reason: "duplicate curve_edge id".into(),
                    });
                }
                if !anchor_ids.contains(e.start_anchor.as_str())
                    || !anchor_ids.contains(e.end_anchor.as_str())
                {
                    return Err(crate::IrError::InvalidParam {
                        field: format!("panel.{}.curve_edge.{}", self.id, e.id),
                        reason: "references unknown anchor id".into(),
                    });
                }
                if !e.seam_allowance_mm.is_finite() || e.seam_allowance_mm < 0.0 {
                    return Err(crate::IrError::InvalidParam {
                        field: format!("panel.{}.curve_edge.{}.seam_allowance_mm", self.id, e.id),
                        reason: "must be finite and >= 0".into(),
                    });
                }
            }
        }
        for n in &self.notches {
            if !n.u.is_finite() || !(0.0..=1.0).contains(&n.u) || !n.depth_mm.is_finite() || n.depth_mm <= 0.0 {
                return Err(crate::IrError::InvalidParam {
                    field: format!("panel.{}.notch.{}", self.id, n.id),
                    reason: "u must be in [0, 1] and depth_mm > 0".into(),
                });
            }
        }
        Ok(())
    }
}

fn default_particle_distance() -> f32 {
    12.0
}
fn default_mesh_mode() -> MeshMode {
    MeshMode::Tri
}
