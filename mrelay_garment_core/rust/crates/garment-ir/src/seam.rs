use crate::IrError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SeamType {
    Flat,
    Turned,
    Custom,
}

/// Marvelous Designer Seam Line Type (`Turned` = 180° flat-pressed seam like MD `Press` tool).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SeamLineType {
    #[default]
    Custom,
    Flat,
    Turned,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SublayerOrder {
    Auto,
    Front,
    Back,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReverseMode {
    Auto,
    Forward,
    Reversed,
}

/// Whether an `EdgeRef` addresses a panel boundary `named_edge` or an interior `internal_line`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum EdgeTargetKind {
    #[default]
    BoundaryEdge,
    InternalLine,
}

/// Segment reference along a named panel boundary edge or internal line (`t0..t1` in normalized arc length `[0, 1]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeRef {
    pub panel: String,
    pub edge: String,
    #[serde(default)]
    pub t0: f32,
    #[serde(default = "default_one")]
    pub t1: f32,
    #[serde(default)]
    pub target: EdgeTargetKind,
}

impl Default for EdgeRef {
    fn default() -> Self {
        Self {
            panel: String::new(),
            edge: String::new(),
            t0: 0.0,
            t1: 1.0,
            target: EdgeTargetKind::BoundaryEdge,
        }
    }
}

impl EdgeRef {
    pub fn boundary(panel: impl Into<String>, edge: impl Into<String>, t0: f32, t1: f32) -> Self {
        Self {
            panel: panel.into(),
            edge: edge.into(),
            t0,
            t1,
            target: EdgeTargetKind::BoundaryEdge,
        }
    }

    pub fn internal_line(panel: impl Into<String>, line_id: impl Into<String>, t0: f32, t1: f32) -> Self {
        Self {
            panel: panel.into(),
            edge: line_id.into(),
            t0,
            t1,
            target: EdgeTargetKind::InternalLine,
        }
    }
}

/// Mapping from a pre-edit edge segment to its post-edit destination(s) after `cut`, `merge`, `unfold`, `dart`, or `slash_and_spread`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeRemapEntry {
    pub old_panel: String,
    pub old_edge: String,
    /// Pre-edit normalized parameter span `[old_t0, old_t1]` covered by this fragment.
    #[serde(default)]
    pub old_t0: f32,
    #[serde(default = "default_one")]
    pub old_t1: f32,
    pub new_panel: String,
    pub new_edge: String,
    /// Post-edit normalized parameter span `[new_t0, new_t1]` on `new_edge`.
    #[serde(default)]
    pub new_t0: f32,
    #[serde(default = "default_one")]
    pub new_t1: f32,
    #[serde(default)]
    pub reversed: bool,
}

/// Deterministic topological audit trail emitted by structural 2D pattern editing ops so `garment-seam` can remap seams, elastics, and trims automatically.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct TopologyRemapReport {
    pub op: String,
    #[serde(default)]
    pub remapped_edges: Vec<EdgeRemapEntry>,
    #[serde(default)]
    pub removed_edges: Vec<(String, String)>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeamTension {
    pub ratio: f32,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeamTape {
    pub stiffness: f32,
    pub width_mm: f32,
}

/// M:N sewing topology & crafting properties aligned with CLO 3D Edit Sewing + Vellum Stitch/Weld.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeamSpecV2 {
    pub id: String,
    /// M-side ordered chain of edge references.
    pub side_m: Vec<EdgeRef>,
    /// N-side ordered chain of edge references.
    pub side_n: Vec<EdgeRef>,
    #[serde(default = "default_reverse")]
    pub reverse: ReverseMode,
    /// Explicit notch anchors `[[u_m, u_n], ...]` strictly increasing in `(0, 1)`.
    #[serde(default)]
    pub anchors: Vec<[f32; 2]>,
    #[serde(default = "default_seam_type")]
    pub seam_type: SeamType,
    /// MD Seam Line Type (`Custom` / `Flat` / `Turned`; `Turned` = 180° flat-pressed seam).
    #[serde(default)]
    pub seam_line_type: SeamLineType,
    /// Target dihedral angle in degrees [0, 360]; default 180 = flat.
    #[serde(default = "default_fold_angle")]
    pub fold_angle_deg: f32,
    /// Fold strength in [0, 100].
    #[serde(default = "default_fold_strength")]
    pub fold_strength: f32,
    #[serde(default)]
    pub tension: Option<SeamTension>,
    #[serde(default = "default_sublayer")]
    pub sublayer: SublayerOrder,
    #[serde(default)]
    pub tape: Option<SeamTape>,
    #[serde(default = "default_true")]
    pub weld: bool,
    #[serde(default = "default_true")]
    pub add_bend_across_weld: bool,
    /// XPBD seam pull compliance during stage-1 drape.
    #[serde(default = "default_seam_compliance")]
    pub compliance: f32,
}

impl Default for SeamSpecV2 {
    fn default() -> Self {
        Self {
            id: String::new(),
            side_m: Vec::new(),
            side_n: Vec::new(),
            reverse: default_reverse(),
            anchors: Vec::new(),
            seam_type: default_seam_type(),
            seam_line_type: SeamLineType::Custom,
            fold_angle_deg: default_fold_angle(),
            fold_strength: default_fold_strength(),
            tension: None,
            sublayer: default_sublayer(),
            tape: None,
            weld: true,
            add_bend_across_weld: true,
            compliance: default_seam_compliance(),
        }
    }
}

fn default_reverse() -> ReverseMode {
    ReverseMode::Forward
}
fn default_seam_type() -> SeamType {
    SeamType::Flat
}
fn default_fold_angle() -> f32 {
    180.0
}
fn default_fold_strength() -> f32 {
    50.0
}
fn default_sublayer() -> SublayerOrder {
    SublayerOrder::Auto
}
fn default_true() -> bool {
    true
}
fn default_seam_compliance() -> f32 {
    1e-5
}

impl SeamSpecV2 {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.side_m.is_empty() || self.side_n.is_empty() {
            return Err(IrError::InvalidParam {
                field: format!("seam.{}.side_m/side_n", self.id),
                reason: "both M and N edge chains must be non-empty".into(),
            });
        }
        for e in self.side_m.iter().chain(self.side_n.iter()) {
            if !e.t0.is_finite() || !e.t1.is_finite() || e.t0 < 0.0 || e.t1 > 1.0 || e.t1 <= e.t0 {
                return Err(IrError::InvalidParam {
                    field: format!("seam.{}.{}.{}", self.id, e.panel, e.edge),
                    reason: format!("invalid normalized interval [{}, {}]", e.t0, e.t1),
                });
            }
        }
        let mut prev_m = 0.0_f32;
        let mut prev_n = 0.0_f32;
        for &[um, un] in &self.anchors {
            if !um.is_finite() || !un.is_finite() || um <= prev_m || um >= 1.0 || un <= prev_n || un >= 1.0 {
                return Err(IrError::InvalidParam {
                    field: format!("seam.{}.anchors", self.id),
                    reason: "anchors must be strictly increasing within (0, 1)".into(),
                });
            }
            prev_m = um;
            prev_n = un;
        }
        if !self.fold_angle_deg.is_finite() || !(0.0..=360.0).contains(&self.fold_angle_deg) {
            return Err(IrError::InvalidParam {
                field: format!("seam.{}.fold_angle_deg", self.id),
                reason: "must lie in [0, 360]".into(),
            });
        }
        if !self.fold_strength.is_finite() || !(0.0..=100.0).contains(&self.fold_strength) {
            return Err(IrError::InvalidParam {
                field: format!("seam.{}.fold_strength", self.id),
                reason: "must lie in [0, 100]".into(),
            });
        }
        if let Some(t) = &self.tension
            && (!t.ratio.is_finite() || t.ratio <= 0.1 || t.ratio > 3.0 || !t.strength.is_finite() || t.strength < 0.0)
        {
            return Err(IrError::InvalidParam {
                field: format!("seam.{}.tension", self.id),
                reason: "ratio must be in (0.1, 3.0] and strength >= 0".into(),
            });
        }
        if let Some(tp) = &self.tape
            && (!tp.stiffness.is_finite() || tp.stiffness <= 0.0 || !tp.width_mm.is_finite() || tp.width_mm <= 0.0)
        {
            return Err(IrError::InvalidParam {
                field: format!("seam.{}.tape", self.id),
                reason: "stiffness and width_mm must be > 0".into(),
            });
        }
        Ok(())
    }
}

/// Elastic band / shirring contraction specification along an edge or internal line.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ElasticSpec {
    pub id: String,
    pub panel: String,
    pub edge_or_line: String,
    #[serde(default)]
    pub t0: f32,
    #[serde(default = "default_one")]
    pub t1: f32,
    /// Target contracted length ratio in (0.15, 1.0], e.g. 0.55 shrinks edge to 55%.
    pub ratio: f32,
    /// Contraction stiffness weight in (0, 100].
    pub strength: f32,
    /// Optional local particle distance (mm) along the elastic line for shirring folds.
    #[serde(default)]
    pub refine_particle_distance_mm: Option<f32>,
}

impl ElasticSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.ratio.is_finite() || !(0.15..=1.0).contains(&self.ratio) {
            return Err(IrError::InvalidParam {
                field: format!("elastic.{}.ratio", self.id),
                reason: "must lie in [0.15, 1.0]".into(),
            });
        }
        if !self.strength.is_finite() || self.strength <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("elastic.{}.strength", self.id),
                reason: "must be > 0".into(),
            });
        }
        if !self.t0.is_finite() || !self.t1.is_finite() || self.t0 < 0.0 || self.t1 > 1.0 || self.t1 <= self.t0 {
            return Err(IrError::InvalidParam {
                field: format!("elastic.{}.t0/t1", self.id),
                reason: "invalid normalized interval".into(),
            });
        }
        Ok(())
    }
}

/// Physical garment trims aligned with Marvelous Designer / CLO 3D trim physics:
/// Zippers (partial pull closure + tape stiffening), Piping/Binding (thickened stiff edge rod),
/// Puckering (micro-gather & alternating fold bias), and physical Button-Buttonhole closures.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TrimSpec {
    Zipper {
        id: String,
        side_m: Vec<EdgeRef>,
        side_n: Vec<EdgeRef>,
        #[serde(default = "default_reverse")]
        reverse: ReverseMode,
        /// Fraction of zipper length zipped closed in `[0.0, 1.0]` (`1.0` = fully closed).
        #[serde(default = "default_one")]
        pull_progress: f32,
        /// Teeth closure stiffness in N/m (higher = tighter zipper track).
        #[serde(default = "default_zipper_stiffness")]
        teeth_stiffness: f32,
        /// Tape width in mm (stiffens border along both zipper tapes).
        #[serde(default = "default_tape_width")]
        tape_width_mm: f32,
        /// Standoff gap between closed zipper teeth in mm.
        #[serde(default = "default_zipper_gap")]
        closed_offset_mm: f32,
    },
    Piping {
        id: String,
        panel: String,
        edge_or_line: String,
        #[serde(default)]
        t0: f32,
        #[serde(default = "default_one")]
        t1: f32,
        /// Cord radius in mm (adds physical collision radius along edge).
        #[serde(default = "default_piping_radius")]
        radius_mm: f32,
        /// Bending stiffness multiplier along the corded piping edge.
        #[serde(default = "default_piping_bend")]
        bend_stiffness: f32,
        /// Linear mass density in g/m added along the cord.
        #[serde(default = "default_piping_density")]
        density_g_per_m: f32,
    },
    Puckering {
        id: String,
        panel: String,
        edge_or_line: String,
        #[serde(default)]
        t0: f32,
        #[serde(default = "default_one")]
        t1: f32,
        /// Micro-pucker amplitude in mm (drives alternating fold bias).
        #[serde(default = "default_pucker_amp")]
        amplitude_mm: f32,
        /// Pucker spacing wavelength in mm.
        #[serde(default = "default_pucker_wave")]
        wavelength_mm: f32,
        /// Local thread contraction ratio in `(0.75, 1.0]`.
        #[serde(default = "default_pucker_ratio")]
        shrinkage_ratio: f32,
    },
    ButtonPair {
        id: String,
        button_panel: String,
        button_uv: [f32; 2],
        hole_panel: String,
        hole_uv: [f32; 2],
        #[serde(default = "default_button_radius")]
        radius_mm: f32,
        #[serde(default = "default_button_stiffness")]
        stiffness: f32,
        #[serde(default = "default_true")]
        engaged: bool,
    },
}

fn default_zipper_stiffness() -> f32 { 5000.0 }
fn default_tape_width() -> f32 { 10.0 }
fn default_zipper_gap() -> f32 { 1.5 }
fn default_piping_radius() -> f32 { 3.0 }
fn default_piping_bend() -> f32 { 0.08 }
fn default_piping_density() -> f32 { 12.0 }
fn default_pucker_amp() -> f32 { 2.5 }
fn default_pucker_wave() -> f32 { 18.0 }
fn default_pucker_ratio() -> f32 { 0.94 }
fn default_button_radius() -> f32 { 7.5 }
fn default_button_stiffness() -> f32 { 4000.0 }

impl TrimSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        match self {
            TrimSpec::Zipper { id, side_m, side_n, pull_progress, teeth_stiffness, .. } => {
                if side_m.is_empty() || side_n.is_empty() {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.zipper.{id}"),
                        reason: "side_m and side_n must be non-empty".into(),
                    });
                }
                if !pull_progress.is_finite() || !(0.0..=1.0).contains(pull_progress) {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.zipper.{id}.pull_progress"),
                        reason: "must lie in [0.0, 1.0]".into(),
                    });
                }
                if !teeth_stiffness.is_finite() || *teeth_stiffness <= 0.0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.zipper.{id}.teeth_stiffness"),
                        reason: "must be > 0".into(),
                    });
                }
            }
            TrimSpec::Piping { id, radius_mm, bend_stiffness, density_g_per_m, t0, t1, .. } => {
                if !radius_mm.is_finite() || *radius_mm <= 0.0 || !bend_stiffness.is_finite() || *bend_stiffness < 0.0 || !density_g_per_m.is_finite() || *density_g_per_m < 0.0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.piping.{id}"),
                        reason: "radius_mm must be > 0 and bend/density >= 0".into(),
                    });
                }
                if !t0.is_finite() || !t1.is_finite() || *t0 < 0.0 || *t1 > 1.0 || *t1 <= *t0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.piping.{id}.t0/t1"),
                        reason: "invalid normalized interval".into(),
                    });
                }
            }
            TrimSpec::Puckering { id, shrinkage_ratio, wavelength_mm, t0, t1, .. } => {
                if !shrinkage_ratio.is_finite() || !(0.6..=1.0).contains(shrinkage_ratio) || !wavelength_mm.is_finite() || *wavelength_mm <= 0.0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.puckering.{id}"),
                        reason: "shrinkage_ratio must be in [0.6, 1.0] and wavelength_mm > 0".into(),
                    });
                }
                if !t0.is_finite() || !t1.is_finite() || *t0 < 0.0 || *t1 > 1.0 || *t1 <= *t0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.puckering.{id}.t0/t1"),
                        reason: "invalid normalized interval".into(),
                    });
                }
            }
            TrimSpec::ButtonPair { id, button_uv, hole_uv, radius_mm, stiffness, .. } => {
                if !button_uv[0].is_finite() || !button_uv[1].is_finite() || !hole_uv[0].is_finite() || !hole_uv[1].is_finite() || !radius_mm.is_finite() || *radius_mm <= 0.0 || !stiffness.is_finite() || *stiffness <= 0.0 {
                    return Err(IrError::InvalidParam {
                        field: format!("trim.button.{id}"),
                        reason: "UVs must be finite and radius/stiffness > 0".into(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Closed-cavity internal air pressure / puffer volume inflation zone (MD Pressure / Vellum Pressure).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PressureZoneSpec {
    pub id: String,
    /// Panel IDs forming the inflated shell or closed baffle chamber.
    pub panel_ids: Vec<String>,
    /// Gauge pressure in Pascals (positive = outward inflation, negative = vacuum).
    #[serde(default)]
    pub pressure_pa: f32,
    /// Target volume scale relative to initial cavity volume (e.g. `1.25` for 25% puffer fill; `0.0` = pressure-force only).
    #[serde(default)]
    pub rest_volume_scale: f32,
    /// XPBD volume constraint compliance (smaller = stiffer volume preservation).
    #[serde(default = "default_vol_compliance")]
    pub volume_compliance: f32,
}

fn default_vol_compliance() -> f32 { 1e-4 }

impl PressureZoneSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.panel_ids.is_empty() {
            return Err(IrError::InvalidParam {
                field: format!("pressure.{}.panel_ids", self.id),
                reason: "panel_ids must be non-empty".into(),
            });
        }
        if !self.pressure_pa.is_finite() || !self.rest_volume_scale.is_finite() || self.rest_volume_scale < 0.0 || !self.volume_compliance.is_finite() || self.volume_compliance < 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("pressure.{}", self.id),
                reason: "pressure parameters must be finite and non-negative where required".into(),
            });
        }
        Ok(())
    }
}

