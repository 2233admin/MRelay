use crate::IrError;
use crate::pod::FabricParamPod;
use serde::{Deserialize, Serialize};
use std::f32::consts::FRAC_PI_2;

/// Complete Marvelous Designer / CLO 3D (15 physical parameters) + Houdini Vellum
/// orthotropic fabric specification with local crafting zones.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FabricPhysicsV2 {
    pub name: String,
    /// Area mass density in g/m^2 (e.g., 35 silk chiffon, 130 cotton poplin, 410 denim 12oz).
    pub density_gsm: f32,
    /// Physical contact thickness (mm), decoupled from visual rendering thickness.
    pub thickness_collision_mm: f32,
    /// Visual rendering thickness (mm) for solidify/bevel post-processing.
    pub thickness_render_mm: f32,
    /// Avatar skin offset distance (mm).
    pub skin_offset_mm: f32,
    /// Warp-direction membrane tensile stiffness (N/m).
    pub stretch_warp: f32,
    /// Weft-direction membrane tensile stiffness (N/m).
    pub stretch_weft: f32,
    /// In-plane shear stiffness (N/m).
    pub shear: f32,
    /// Orthotropic Poisson coupling coefficient in [0.0, 0.48].
    pub poisson_ratio: f32,
    /// Compressive membrane stiffness multiplier relative to tension in [0.0, 1.0].
    pub compression_stiffness: f32,
    /// Maximum allowed warp engineering strain before hard clamping (e.g., 0.08 = 8%).
    pub strain_limit_warp: f32,
    /// Maximum allowed weft engineering strain before hard clamping.
    pub strain_limit_weft: f32,
    /// Warp-direction bending stiffness (N*m).
    pub bend_warp: f32,
    /// Weft-direction bending stiffness (N*m).
    pub bend_weft: f32,
    /// Critical fold ratio in [0.0, 1.0]; critical angle = buckling_ratio * (pi/2).
    pub buckling_ratio: f32,
    /// Post-buckling residual bending stiffness ratio in [0.0, 1.0].
    pub buckling_stiffness: f32,
    /// Internal velocity/Rayleigh damping in [0.0, 1.0].
    pub internal_damping: f32,
    /// Static Coulomb friction coefficient.
    pub friction_static: f32,
    /// Dynamic Coulomb friction coefficient (<= friction_static).
    pub friction_dynamic: f32,
    /// Warp shrinkage percentage (100.0 = neutral, 95.0 = 5% shrink, 105.0 = 5% relax).
    pub shrinkage_warp: f32,
    /// Weft shrinkage percentage (100.0 = neutral).
    pub shrinkage_weft: f32,
    /// Dihedral deviation angle (deg) beyond which rest angle plastically drifts (>= 180 disables).
    pub plasticity_threshold_deg: f32,
    /// Plasticity rest-angle relaxation rate in [0.0, 1.0].
    pub plasticity_rate: f32,
    /// Plasticity strain-hardening factor >= 0.0.
    pub plasticity_hardening: f32,
    /// Material UV grainline orientation angle in degrees.
    pub grain_deg: f32,
}

impl Default for FabricPhysicsV2 {
    fn default() -> Self {
        Self::preset("cotton_poplin").expect("default preset cotton_poplin exists")
    }
}

impl FabricPhysicsV2 {
    pub fn validate(&self) -> Result<(), IrError> {
        let checks: [(&str, f32); 24] = [
            ("density_gsm", self.density_gsm),
            ("thickness_collision_mm", self.thickness_collision_mm),
            ("thickness_render_mm", self.thickness_render_mm),
            ("skin_offset_mm", self.skin_offset_mm),
            ("stretch_warp", self.stretch_warp),
            ("stretch_weft", self.stretch_weft),
            ("shear", self.shear),
            ("poisson_ratio", self.poisson_ratio),
            ("compression_stiffness", self.compression_stiffness),
            ("strain_limit_warp", self.strain_limit_warp),
            ("strain_limit_weft", self.strain_limit_weft),
            ("bend_warp", self.bend_warp),
            ("bend_weft", self.bend_weft),
            ("buckling_ratio", self.buckling_ratio),
            ("buckling_stiffness", self.buckling_stiffness),
            ("internal_damping", self.internal_damping),
            ("friction_static", self.friction_static),
            ("friction_dynamic", self.friction_dynamic),
            ("shrinkage_warp", self.shrinkage_warp),
            ("shrinkage_weft", self.shrinkage_weft),
            ("plasticity_threshold_deg", self.plasticity_threshold_deg),
            ("plasticity_rate", self.plasticity_rate),
            ("plasticity_hardening", self.plasticity_hardening),
            ("grain_deg", self.grain_deg),
        ];
        for (field, value) in checks {
            if !value.is_finite() {
                return Err(IrError::NonFinite {
                    field: field.to_string(),
                    value,
                });
            }
        }
        if self.density_gsm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: "density_gsm".into(),
                reason: "must be > 0".into(),
            });
        }
        if self.thickness_collision_mm <= 0.0 {
            return Err(IrError::InvalidParam {
                field: "thickness_collision_mm".into(),
                reason: "must be > 0".into(),
            });
        }
        if self.thickness_render_mm < 0.0 || self.skin_offset_mm < 0.0 {
            return Err(IrError::InvalidParam {
                field: "thickness_render_mm/skin_offset_mm".into(),
                reason: "must be >= 0".into(),
            });
        }
        if self.stretch_warp <= 0.0 || self.stretch_weft <= 0.0 || self.shear <= 0.0 {
            return Err(IrError::InvalidParam {
                field: "stretch_warp/stretch_weft/shear".into(),
                reason: "must be > 0".into(),
            });
        }
        if !(0.0..=0.48).contains(&self.poisson_ratio) {
            return Err(IrError::InvalidParam {
                field: "poisson_ratio".into(),
                reason: "must lie in [0.0, 0.48]".into(),
            });
        }
        if !(0.0..=1.0).contains(&self.compression_stiffness) {
            return Err(IrError::InvalidParam {
                field: "compression_stiffness".into(),
                reason: "must lie in [0.0, 1.0]".into(),
            });
        }
        if self.strain_limit_warp <= 0.0 || self.strain_limit_weft <= 0.0 {
            return Err(IrError::InvalidParam {
                field: "strain_limit_warp/weft".into(),
                reason: "must be > 0".into(),
            });
        }
        if self.bend_warp < 0.0 || self.bend_weft < 0.0 {
            return Err(IrError::InvalidParam {
                field: "bend_warp/bend_weft".into(),
                reason: "must be >= 0".into(),
            });
        }
        if !(0.0..=1.0).contains(&self.buckling_ratio)
            || !(0.0..=1.0).contains(&self.buckling_stiffness)
        {
            return Err(IrError::InvalidParam {
                field: "buckling_ratio/buckling_stiffness".into(),
                reason: "must lie in [0.0, 1.0]".into(),
            });
        }
        if !(0.0..=1.0).contains(&self.internal_damping) {
            return Err(IrError::InvalidParam {
                field: "internal_damping".into(),
                reason: "must lie in [0.0, 1.0]".into(),
            });
        }
        if self.friction_static < 0.0 || self.friction_dynamic < 0.0 {
            return Err(IrError::InvalidParam {
                field: "friction_static/friction_dynamic".into(),
                reason: "must be >= 0".into(),
            });
        }
        if self.friction_dynamic > self.friction_static + 1e-6 {
            return Err(IrError::InvalidParam {
                field: "friction_dynamic".into(),
                reason: "must be <= friction_static".into(),
            });
        }
        if !(50.0..=150.0).contains(&self.shrinkage_warp)
            || !(50.0..=150.0).contains(&self.shrinkage_weft)
        {
            return Err(IrError::InvalidParam {
                field: "shrinkage_warp/shrinkage_weft".into(),
                reason: "must lie in [50.0, 150.0] %".into(),
            });
        }
        if !(0.0..=1.0).contains(&self.plasticity_rate) || self.plasticity_hardening < 0.0 {
            return Err(IrError::InvalidParam {
                field: "plasticity_rate/hardening".into(),
                reason: "rate in [0,1], hardening >= 0".into(),
            });
        }
        Ok(())
    }

    pub fn to_pod(&self) -> FabricParamPod {
        FabricParamPod {
            density_kg_m2: self.density_gsm * 1e-3,
            thickness_collision_m: self.thickness_collision_mm * 1e-3,
            thickness_render_m: self.thickness_render_mm * 1e-3,
            skin_offset_m: self.skin_offset_mm * 1e-3,
            stretch_warp: self.stretch_warp,
            stretch_weft: self.stretch_weft,
            shear: self.shear,
            poisson_ratio: self.poisson_ratio,
            compression_stiffness: self.compression_stiffness,
            strain_limit_warp: self.strain_limit_warp,
            strain_limit_weft: self.strain_limit_weft,
            bend_warp: self.bend_warp,
            bend_weft: self.bend_weft,
            buckling_angle_rad: self.buckling_ratio * FRAC_PI_2,
            buckling_stiffness: self.buckling_stiffness,
            internal_damping: self.internal_damping,
            friction_static: self.friction_static,
            friction_dynamic: self.friction_dynamic,
            shrinkage_warp_scale: self.shrinkage_warp * 0.01,
            shrinkage_weft_scale: self.shrinkage_weft * 0.01,
            plasticity_threshold_rad: self.plasticity_threshold_deg.to_radians(),
            plasticity_rate: self.plasticity_rate,
            plasticity_hardening: self.plasticity_hardening,
            grain_rad: self.grain_deg.to_radians(),
        }
    }

    pub fn preset(name: &str) -> Result<Self, IrError> {
        calibrated_presets()
            .into_iter()
            .find(|p| p.name == name)
            .ok_or_else(|| IrError::UnknownPreset(name.to_string()))
    }
}

/// Backward-compatible legacy 6-scalar cloth descriptor from MRelay `pattern.py:44-54,158-165`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LegacyClothV1 {
    pub name: String,
    pub density: f32,
    pub young: f32,
    pub bend: f32,
    pub friction: f32,
    pub strain: f32,
    pub fine: f32,
    #[serde(default)]
    pub fused: bool,
}

impl From<LegacyClothV1> for FabricPhysicsV2 {
    fn from(old: LegacyClothV1) -> Self {
        let mut density_gsm = (old.density.max(0.05)) * 200.0;
        let mut young_nm = old.young.max(50.0);
        let mut bend_nm = (old.bend.max(0.1)) * 1e-3;
        if old.fused {
            density_gsm *= 1.4;
            young_nm = young_nm.max(6000.0);
            bend_nm = bend_nm.max(0.030);
        }
        let mu_s = old.friction.clamp(0.05, 1.5);
        Self {
            name: old.name,
            density_gsm,
            thickness_collision_mm: 1.5,
            thickness_render_mm: 0.8,
            skin_offset_mm: 2.0,
            stretch_warp: young_nm,
            stretch_weft: young_nm * 0.92,
            shear: young_nm * 0.22,
            poisson_ratio: 0.25,
            compression_stiffness: 0.15,
            strain_limit_warp: old.strain.clamp(0.02, 0.80),
            strain_limit_weft: (old.strain * 1.15).clamp(0.02, 0.85),
            bend_warp: bend_nm,
            bend_weft: bend_nm * 0.90,
            buckling_ratio: 0.35,
            buckling_stiffness: 0.25,
            internal_damping: 0.05,
            friction_static: mu_s,
            friction_dynamic: mu_s * 0.82,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 180.0,
            plasticity_rate: 0.0,
            plasticity_hardening: 0.0,
            grain_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LocalZoneKind {
    Bond,
    Skive,
    Steam,
    Solidify,
}

/// Local polygon crafting modifier (MD Bond/Skive/Steam/Solidify) inside a 2D panel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalZone {
    pub id: String,
    pub kind: LocalZoneKind,
    pub polygon_2d: Vec<[f32; 2]>,
    #[serde(default = "default_one")]
    pub stretch_scale: f32,
    #[serde(default = "default_one")]
    pub bend_scale: f32,
    #[serde(default = "default_one")]
    pub thickness_scale: f32,
    #[serde(default = "default_hundred")]
    pub shrinkage_warp: f32,
    #[serde(default = "default_hundred")]
    pub shrinkage_weft: f32,
    #[serde(default)]
    pub solidify_strength: f32,
}

fn default_one() -> f32 {
    1.0
}

fn default_hundred() -> f32 {
    100.0
}

/// 10 calibrated fabric presets spanning KES-FB & CLO/MD published physical ranges.
pub fn calibrated_presets() -> Vec<FabricPhysicsV2> {
    vec![
        FabricPhysicsV2 {
            name: "cotton_poplin".into(),
            density_gsm: 130.0,
            thickness_collision_mm: 1.2,
            thickness_render_mm: 0.45,
            skin_offset_mm: 2.0,
            stretch_warp: 3200.0,
            stretch_weft: 2700.0,
            shear: 520.0,
            poisson_ratio: 0.25,
            compression_stiffness: 0.18,
            strain_limit_warp: 0.06,
            strain_limit_weft: 0.08,
            bend_warp: 0.014,
            bend_weft: 0.011,
            buckling_ratio: 0.38,
            buckling_stiffness: 0.28,
            internal_damping: 0.05,
            friction_static: 0.38,
            friction_dynamic: 0.30,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 55.0,
            plasticity_rate: 0.08,
            plasticity_hardening: 0.15,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "cotton_twill".into(),
            density_gsm: 245.0,
            thickness_collision_mm: 1.6,
            thickness_render_mm: 0.75,
            skin_offset_mm: 2.0,
            stretch_warp: 4600.0,
            stretch_weft: 3900.0,
            shear: 820.0,
            poisson_ratio: 0.26,
            compression_stiffness: 0.22,
            strain_limit_warp: 0.05,
            strain_limit_weft: 0.07,
            bend_warp: 0.028,
            bend_weft: 0.022,
            buckling_ratio: 0.45,
            buckling_stiffness: 0.35,
            internal_damping: 0.06,
            friction_static: 0.42,
            friction_dynamic: 0.34,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 50.0,
            plasticity_rate: 0.10,
            plasticity_hardening: 0.20,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "denim_12oz".into(),
            density_gsm: 407.0,
            thickness_collision_mm: 2.2,
            thickness_render_mm: 1.15,
            skin_offset_mm: 2.2,
            stretch_warp: 7500.0,
            stretch_weft: 6200.0,
            shear: 1450.0,
            poisson_ratio: 0.28,
            compression_stiffness: 0.30,
            strain_limit_warp: 0.04,
            strain_limit_weft: 0.05,
            bend_warp: 0.068,
            bend_weft: 0.052,
            buckling_ratio: 0.58,
            buckling_stiffness: 0.45,
            internal_damping: 0.08,
            friction_static: 0.52,
            friction_dynamic: 0.42,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 42.0,
            plasticity_rate: 0.14,
            plasticity_hardening: 0.25,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "silk_chiffon".into(),
            density_gsm: 38.0,
            thickness_collision_mm: 0.9,
            thickness_render_mm: 0.20,
            skin_offset_mm: 1.8,
            stretch_warp: 1400.0,
            stretch_weft: 1200.0,
            shear: 160.0,
            poisson_ratio: 0.20,
            compression_stiffness: 0.05,
            strain_limit_warp: 0.09,
            strain_limit_weft: 0.11,
            bend_warp: 0.0022,
            bend_weft: 0.0018,
            buckling_ratio: 0.15,
            buckling_stiffness: 0.10,
            internal_damping: 0.03,
            friction_static: 0.22,
            friction_dynamic: 0.16,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 180.0,
            plasticity_rate: 0.0,
            plasticity_hardening: 0.0,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "silk_satin".into(),
            density_gsm: 95.0,
            thickness_collision_mm: 1.1,
            thickness_render_mm: 0.35,
            skin_offset_mm: 1.8,
            stretch_warp: 2400.0,
            stretch_weft: 1950.0,
            shear: 280.0,
            poisson_ratio: 0.22,
            compression_stiffness: 0.08,
            strain_limit_warp: 0.07,
            strain_limit_weft: 0.09,
            bend_warp: 0.0055,
            bend_weft: 0.0042,
            buckling_ratio: 0.22,
            buckling_stiffness: 0.15,
            internal_damping: 0.035,
            friction_static: 0.18,
            friction_dynamic: 0.14,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 180.0,
            plasticity_rate: 0.0,
            plasticity_hardening: 0.0,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "wool_melton".into(),
            density_gsm: 480.0,
            thickness_collision_mm: 2.8,
            thickness_render_mm: 2.00,
            skin_offset_mm: 2.5,
            stretch_warp: 5200.0,
            stretch_weft: 4600.0,
            shear: 1150.0,
            poisson_ratio: 0.27,
            compression_stiffness: 0.28,
            strain_limit_warp: 0.06,
            strain_limit_weft: 0.07,
            bend_warp: 0.085,
            bend_weft: 0.074,
            buckling_ratio: 0.62,
            buckling_stiffness: 0.50,
            internal_damping: 0.10,
            friction_static: 0.58,
            friction_dynamic: 0.48,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 60.0,
            plasticity_rate: 0.06,
            plasticity_hardening: 0.12,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "jersey_knit".into(),
            density_gsm: 175.0,
            thickness_collision_mm: 1.4,
            thickness_render_mm: 0.65,
            skin_offset_mm: 1.8,
            stretch_warp: 950.0,
            stretch_weft: 420.0,
            shear: 210.0,
            poisson_ratio: 0.34,
            compression_stiffness: 0.10,
            strain_limit_warp: 0.25,
            strain_limit_weft: 0.45,
            bend_warp: 0.008,
            bend_weft: 0.006,
            buckling_ratio: 0.25,
            buckling_stiffness: 0.18,
            internal_damping: 0.06,
            friction_static: 0.45,
            friction_dynamic: 0.36,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 180.0,
            plasticity_rate: 0.0,
            plasticity_hardening: 0.0,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "rib_knit".into(),
            density_gsm: 230.0,
            thickness_collision_mm: 1.8,
            thickness_render_mm: 0.95,
            skin_offset_mm: 1.8,
            stretch_warp: 1200.0,
            stretch_weft: 280.0,
            shear: 240.0,
            poisson_ratio: 0.36,
            compression_stiffness: 0.12,
            strain_limit_warp: 0.20,
            strain_limit_weft: 0.65,
            bend_warp: 0.015,
            bend_weft: 0.009,
            buckling_ratio: 0.30,
            buckling_stiffness: 0.22,
            internal_damping: 0.07,
            friction_static: 0.48,
            friction_dynamic: 0.39,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 180.0,
            plasticity_rate: 0.0,
            plasticity_hardening: 0.0,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "organza".into(),
            density_gsm: 32.0,
            thickness_collision_mm: 1.0,
            thickness_render_mm: 0.22,
            skin_offset_mm: 2.0,
            stretch_warp: 3600.0,
            stretch_weft: 3400.0,
            shear: 680.0,
            poisson_ratio: 0.22,
            compression_stiffness: 0.25,
            strain_limit_warp: 0.04,
            strain_limit_weft: 0.04,
            bend_warp: 0.022,
            bend_weft: 0.020,
            buckling_ratio: 0.52,
            buckling_stiffness: 0.40,
            internal_damping: 0.04,
            friction_static: 0.26,
            friction_dynamic: 0.20,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 48.0,
            plasticity_rate: 0.12,
            plasticity_hardening: 0.18,
            grain_deg: 0.0,
        },
        FabricPhysicsV2 {
            name: "interlining_canvas".into(),
            density_gsm: 210.0,
            thickness_collision_mm: 1.8,
            thickness_render_mm: 0.90,
            skin_offset_mm: 2.0,
            stretch_warp: 9500.0,
            stretch_weft: 8500.0,
            shear: 2600.0,
            poisson_ratio: 0.26,
            compression_stiffness: 0.35,
            strain_limit_warp: 0.03,
            strain_limit_weft: 0.03,
            bend_warp: 0.095,
            bend_weft: 0.082,
            buckling_ratio: 0.72,
            buckling_stiffness: 0.58,
            internal_damping: 0.09,
            friction_static: 0.48,
            friction_dynamic: 0.40,
            shrinkage_warp: 100.0,
            shrinkage_weft: 100.0,
            plasticity_threshold_deg: 45.0,
            plasticity_rate: 0.15,
            plasticity_hardening: 0.25,
            grain_deg: 0.0,
        },
    ]
}
