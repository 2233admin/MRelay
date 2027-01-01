use crate::{
    ElasticSpec, FabricPhysicsV2, IrError, PanelSpecV2, PressureZoneSpec, SeamSpecV2, TrimSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_pin_stiffness() -> f32 {
    10_000.0
}
fn default_tack_stiffness() -> f32 {
    8_000.0
}
fn default_tape_width_mm() -> f32 {
    10.0
}
fn default_teeth_gauge_mm() -> f32 {
    3.0
}
fn default_slider_style() -> String {
    "standard".to_string()
}
fn default_topstitch_offset_mm() -> f32 {
    3.0
}
fn default_stitch_length_mm() -> f32 {
    3.0
}
fn default_rows() -> u8 {
    1
}
fn default_row_spacing_mm() -> f32 {
    5.0
}
fn default_color_hex() -> String {
    "#222222".to_string()
}
fn default_pucker_amp_mm() -> f32 {
    2.5
}
fn default_pucker_wave_mm() -> f32 {
    18.0
}
fn default_pucker_width_mm() -> f32 {
    12.0
}
fn default_seam_tape_stretch() -> f32 {
    1.0
}
fn default_steam_radius_mm() -> f32 {
    50.0
}
fn default_schema_version() -> String {
    "2.4.0".to_string()
}

/// Marvelous Designer Pin constraint holding a panel UV point to a fixed or target 3D point.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PinSpec {
    pub id: String,
    #[serde(default)]
    pub group: String,
    pub panel_id: String,
    pub uv: [f32; 2],
    #[serde(default)]
    pub target_xyz: Option<[f32; 3]>,
    #[serde(default = "default_pin_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl PinSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.uv[0].is_finite() || !self.uv[1].is_finite() {
            return Err(IrError::NonFinite {
                field: format!("pin.{}.uv", self.id),
                value: self.uv[0],
            });
        }
        if let Some(t) = self.target_xyz
            && (!t[0].is_finite() || !t[1].is_finite() || !t[2].is_finite())
        {
            return Err(IrError::NonFinite {
                field: format!("pin.{}.target_xyz", self.id),
                value: t[0],
            });
        }
        if !self.stiffness.is_finite() || self.stiffness <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("pin.{}.stiffness", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        Ok(())
    }
}

/// Marvelous Designer Tack target kind (cloth-to-cloth or cloth-to-avatar).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TackKind {
    #[default]
    PanelToPanel,
    PanelToAvatar,
}

/// Marvelous Designer Tack constraint linking a panel point to another panel point or avatar 3D point.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TackSpec {
    pub id: String,
    #[serde(default)]
    pub kind: TackKind,
    pub panel_a: String,
    pub uv_a: [f32; 2],
    #[serde(default)]
    pub panel_b: Option<String>,
    #[serde(default)]
    pub uv_b: Option<[f32; 2]>,
    #[serde(default)]
    pub avatar_xyz: Option<[f32; 3]>,
    #[serde(default)]
    pub rest_length_mm: f32,
    #[serde(default = "default_tack_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl TackSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.uv_a[0].is_finite() || !self.uv_a[1].is_finite() {
            return Err(IrError::NonFinite {
                field: format!("tack.{}.uv_a", self.id),
                value: self.uv_a[0],
            });
        }
        if !self.rest_length_mm.is_finite() || self.rest_length_mm < 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("tack.{}.rest_length_mm", self.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        if !self.stiffness.is_finite() || self.stiffness <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("tack.{}.stiffness", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        match self.kind {
            TackKind::PanelToPanel => {
                if self.panel_b.is_none() || self.uv_b.is_none() {
                    return Err(IrError::InvalidParam {
                        field: format!("tack.{}", self.id),
                        reason: "panel_to_panel tack requires panel_b and uv_b".into(),
                    });
                }
            }
            TackKind::PanelToAvatar => {
                if self.avatar_xyz.is_none() {
                    return Err(IrError::InvalidParam {
                        field: format!("tack.{}", self.id),
                        reason: "panel_to_avatar tack requires avatar_xyz".into(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Marvelous Designer Zipper specification (`open_ratio = 0.0` fully closed, `1.0` fully open).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ZipperSpec {
    pub id: String,
    pub panel_a: String,
    pub edge_a: String,
    pub panel_b: String,
    pub edge_b: String,
    /// Open fraction in `[0.0, 1.0]`: `t < open_ratio` stays free (open V-slit), `t >= open_ratio` is closed/welded.
    #[serde(default)]
    pub open_ratio: f32,
    #[serde(default = "default_tape_width_mm")]
    pub tape_width_mm: f32,
    #[serde(default = "default_teeth_gauge_mm")]
    pub teeth_gauge_mm: f32,
    #[serde(default = "default_slider_style")]
    pub slider_style: String,
    #[serde(default)]
    pub reverse: bool,
}

impl ZipperSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.open_ratio.is_finite() || !(0.0..=1.0).contains(&self.open_ratio) {
            return Err(IrError::InvalidParam {
                field: format!("zipper.{}.open_ratio", self.id),
                reason: "must lie in [0.0, 1.0]".into(),
            });
        }
        if !self.tape_width_mm.is_finite() || self.tape_width_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("zipper.{}.tape_width_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.teeth_gauge_mm.is_finite() || self.teeth_gauge_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("zipper.{}.teeth_gauge_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        Ok(())
    }
}

/// Marvelous Designer Topstitch geometric & visual specification along a panel boundary edge.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopstitchSpec {
    pub id: String,
    pub panel_id: String,
    pub edge_name: String,
    #[serde(default = "default_topstitch_offset_mm")]
    pub offset_mm: f32,
    #[serde(default = "default_stitch_length_mm")]
    pub stitch_length_mm: f32,
    #[serde(default = "default_rows")]
    pub rows: u8,
    #[serde(default = "default_row_spacing_mm")]
    pub row_spacing_mm: f32,
    #[serde(default = "default_color_hex")]
    pub color_hex: String,
}

impl TopstitchSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.offset_mm.is_finite() || self.offset_mm < 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("topstitch.{}.offset_mm", self.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        if !self.stitch_length_mm.is_finite() || self.stitch_length_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("topstitch.{}.stitch_length_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        if self.rows == 0 {
            return Err(IrError::InvalidParam {
                field: format!("topstitch.{}.rows", self.id),
                reason: "must be >= 1".into(),
            });
        }
        if !self.row_spacing_mm.is_finite() || self.row_spacing_mm < 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("topstitch.{}.row_spacing_mm", self.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        Ok(())
    }
}

/// Marvelous Designer Puckering specification attached to a seam.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PuckeringSpec {
    pub id: String,
    pub seam_id: String,
    #[serde(default = "default_pucker_amp_mm")]
    pub amplitude_mm: f32,
    #[serde(default = "default_pucker_wave_mm")]
    pub wavelength_mm: f32,
    #[serde(default = "default_pucker_width_mm")]
    pub width_mm: f32,
}

impl PuckeringSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.amplitude_mm.is_finite() || self.amplitude_mm < 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("puckering.{}.amplitude_mm", self.id),
                reason: "must be finite and >= 0".into(),
            });
        }
        if !self.wavelength_mm.is_finite() || self.wavelength_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("puckering.{}.wavelength_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.width_mm.is_finite() || self.width_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("puckering.{}.width_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        Ok(())
    }
}

/// Marvelous Designer Seam Tape specification reinforcing a panel edge against elongation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeamTapeSpec {
    pub id: String,
    pub panel_id: String,
    pub edge_name: String,
    /// Target edge stretch scale relative to rest length (e.g. `1.0` non-stretchy stay tape, `0.95` slight ease).
    #[serde(default = "default_seam_tape_stretch")]
    pub stretch_scale: f32,
    #[serde(default = "default_tape_width_mm")]
    pub width_mm: f32,
}

impl SeamTapeSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.stretch_scale.is_finite() || !(0.5..=1.5).contains(&self.stretch_scale) {
            return Err(IrError::InvalidParam {
                field: format!("seam_tape.{}.stretch_scale", self.id),
                reason: "must lie in [0.5, 1.5]".into(),
            });
        }
        if !self.width_mm.is_finite() || self.width_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("seam_tape.{}.width_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        Ok(())
    }
}

/// Marvelous Designer Steam brush zone (`shrinkage < 1.0` shrinks, `> 1.0` stretches; `hardness in [0, 1]` controls radial falloff).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SteamZoneSpec {
    pub id: String,
    pub panel_id: String,
    pub center_uv: [f32; 2],
    #[serde(default = "default_steam_radius_mm")]
    pub radius_mm: f32,
    #[serde(default = "default_one")]
    pub shrinkage: f32,
    #[serde(default)]
    pub hardness: f32,
}

impl SteamZoneSpec {
    pub fn validate(&self) -> Result<(), IrError> {
        if !self.center_uv[0].is_finite() || !self.center_uv[1].is_finite() {
            return Err(IrError::NonFinite {
                field: format!("steam_zone.{}.center_uv", self.id),
                value: self.center_uv[0],
            });
        }
        if !self.radius_mm.is_finite() || self.radius_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: format!("steam_zone.{}.radius_mm", self.id),
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.shrinkage.is_finite() || !(0.5..=1.5).contains(&self.shrinkage) {
            return Err(IrError::InvalidParam {
                field: format!("steam_zone.{}.shrinkage", self.id),
                reason: "must lie in [0.5, 1.5]".into(),
            });
        }
        if !self.hardness.is_finite() || !(0.0..=1.0).contains(&self.hardness) {
            return Err(IrError::InvalidParam {
                field: format!("steam_zone.{}.hardness", self.id),
                reason: "must lie in [0.0, 1.0]".into(),
            });
        }
        Ok(())
    }
}

/// Avatar mesh specification supporting custom `.obj` collider meshes and automatic BV fitting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct AvatarSpec {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub custom_mesh_verts: Vec<[f32; 3]>,
    #[serde(default)]
    pub custom_mesh_tris: Vec<[u32; 3]>,
    #[serde(default)]
    pub auto_fit_bv_from_mesh: bool,
}

/// Complete backward-compatible top-level GarmentSpec v2.x IR with Marvelous Designer v0.4.0 controls.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GarmentSpecV2 {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub garment_id: String,
    #[serde(default)]
    pub fabrics: HashMap<String, FabricPhysicsV2>,
    #[serde(default)]
    pub panels: Vec<PanelSpecV2>,
    #[serde(default)]
    pub seams: Vec<SeamSpecV2>,
    #[serde(default)]
    pub elastics: Vec<ElasticSpec>,
    #[serde(default)]
    pub trims: Vec<TrimSpec>,
    #[serde(default)]
    pub pressure_zones: Vec<PressureZoneSpec>,
    #[serde(default)]
    pub avatar: Option<AvatarSpec>,
    #[serde(default)]
    pub pins: Vec<PinSpec>,
    #[serde(default)]
    pub tacks: Vec<TackSpec>,
    #[serde(default)]
    pub zippers: Vec<ZipperSpec>,
    #[serde(default)]
    pub topstitches: Vec<TopstitchSpec>,
    #[serde(default)]
    pub puckerings: Vec<PuckeringSpec>,
    #[serde(default)]
    pub seam_tapes: Vec<SeamTapeSpec>,
    #[serde(default)]
    pub steam_zones: Vec<SteamZoneSpec>,
}

impl Default for GarmentSpecV2 {
    fn default() -> Self {
        Self {
            schema_version: default_schema_version(),
            garment_id: String::new(),
            fabrics: HashMap::new(),
            panels: Vec::new(),
            seams: Vec::new(),
            elastics: Vec::new(),
            trims: Vec::new(),
            pressure_zones: Vec::new(),
            avatar: None,
            pins: Vec::new(),
            tacks: Vec::new(),
            zippers: Vec::new(),
            topstitches: Vec::new(),
            puckerings: Vec::new(),
            seam_tapes: Vec::new(),
            steam_zones: Vec::new(),
        }
    }
}

/// Diagnostic audit report emitted by `import_dirty_dxf_with_heal`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct RawHealReport {
    pub source_format: String,
    pub inferred_unit: String,
    pub scale_to_m: f32,
    pub panel_count: usize,
    pub dedup_vertices: usize,
    pub closed_gaps: usize,
    pub removed_micro_edges: usize,
    pub fixed_winding_count: usize,
    pub clipped_bowties: usize,
    pub separated_cut_sew_count: usize,
    pub simplified_vertices: usize,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Alert produced by `check_sewing_lengths` when seam side lengths mismatch beyond `threshold_mm` (MD default 25.4 mm = 1 inch) or notch parity mismatches.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeamLengthAlert {
    pub seam_id: String,
    pub len_a_mm: f32,
    pub len_b_mm: f32,
    pub diff_mm: f32,
    pub ratio: f32,
    pub threshold_mm: f32,
    #[serde(default)]
    pub notch_mismatch: bool,
    pub message: String,
}

/// Report emitted by `auto_infer_seams`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct AutoSeamReport {
    pub inferred_seams: Vec<SeamSpecV2>,
    pub length_mismatch_alerts: Vec<SeamLengthAlert>,
}

/// Single panel's metric-preserving placement transform in a packed `[0, 1]^2` UV atlas.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PanelUvTransform {
    pub panel_id: String,
    pub offset: [f32; 2],
    pub scale: f32,
    pub rotated_90: bool,
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub source_width_m: f32,
    pub source_height_m: f32,
}

/// Output of `pack_panel_uvs` for non-overlapping `[0, 1]^2` texture UV packing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct UvPackResult {
    pub panel_uvs: Vec<PanelUvTransform>,
    pub utilization: f32,
    pub atlas_width: f32,
    pub atlas_height: f32,
    pub margin: f32,
}
