//! Byte-exact CUDA-aligned POD structures shared between Rust `garment-solver`
//! and `cuda/include/garment_pod.cuh`. All sizes & offsets are compile-time verified.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct FabricParamPod {
    pub density_kg_m2: f32,            // offset 0
    pub thickness_collision_m: f32,    // offset 4
    pub thickness_render_m: f32,       // offset 8
    pub skin_offset_m: f32,            // offset 12
    pub stretch_warp: f32,             // offset 16
    pub stretch_weft: f32,             // offset 20
    pub shear: f32,                    // offset 24
    pub poisson_ratio: f32,            // offset 28
    pub compression_stiffness: f32,    // offset 32
    pub strain_limit_warp: f32,        // offset 36
    pub strain_limit_weft: f32,        // offset 40
    pub bend_warp: f32,                // offset 44
    pub bend_weft: f32,                // offset 48
    pub buckling_angle_rad: f32,       // offset 52
    pub buckling_stiffness: f32,       // offset 56
    pub internal_damping: f32,         // offset 60
    pub friction_static: f32,          // offset 64
    pub friction_dynamic: f32,         // offset 68
    pub shrinkage_warp_scale: f32,     // offset 72
    pub shrinkage_weft_scale: f32,     // offset 76
    pub plasticity_threshold_rad: f32, // offset 80
    pub plasticity_rate: f32,          // offset 84
    pub plasticity_hardening: f32,     // offset 88
    pub grain_rad: f32,                // offset 92
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct TriStvkConstraintPod {
    pub v: [u32; 3],        // offset 0
    pub panel_id: u32,      // offset 12
    /// Column-major 2x2 inverse rest UV edge matrix `Dm^-1 = [d00, d10, d01, d11]`.
    pub dm_inv: [f32; 4],   // offset 16
    pub rest_area: f32,     // offset 32
    pub stretch_warp: f32,  // offset 36
    pub stretch_weft: f32,  // offset 40
    pub shear: f32,         // offset 44
    pub poisson: f32,       // offset 48
    pub comp_ratio: f32,    // offset 52
    pub strain_limit_u: f32,// offset 56
    pub strain_limit_v: f32,// offset 60
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct BendConstraintPod {
    /// `[v0, v1, v2, v3]` where `(v0, v1)` is shared edge, `v2` & `v3` opposite vertices.
    pub v: [u32; 4],             // offset 0
    pub rest_angle: f32,         // offset 16
    pub bend_stiff: f32,         // offset 20
    pub buckling_angle_rad: f32, // offset 24
    pub buckling_stiffness: f32, // offset 28
    pub plastic_thresh_rad: f32, // offset 32
    pub plastic_rate: f32,       // offset 36
    pub plastic_hardening: f32,  // offset 40
    pub is_seam_fold: u32,       // offset 44
    pub fold_strength: f32,      // offset 48
    pub rest_edge_len: f32,      // offset 52
    pub _pad: [f32; 2],          // offset 56
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct SeamConstraintPod {
    pub v_a: u32,          // offset 0
    pub v_b: u32,          // offset 4
    pub rest_len: f32,     // offset 8
    pub compliance: f32,   // offset 12
    pub tension_ratio: f32,// offset 16
    pub sublayer_bias: i32,// offset 20 (-1 back, 0 auto, +1 front)
    pub is_elastic: u32,   // offset 24
    pub is_taped: u32,     // offset 28
    pub weld_ready: u32,   // offset 32
    pub _pad: [u32; 3],    // offset 36
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct AttachConstraintPod {
    pub cloth_v: u32,       // offset 0
    pub body_tri: u32,      // offset 4
    pub bary: [f32; 3],     // offset 8
    pub sliding_rate: f32,  // offset 20
    pub velocity_blend: f32,// offset 24
    pub stiffness: f32,     // offset 28
    pub offset_m: f32,      // offset 32
    pub _pad: [f32; 3],     // offset 36
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct SolverParamsPod {
    pub dt: f32,                    // offset 0
    pub substeps: u32,              // offset 4
    pub gs_iters: u32,              // offset 8
    pub jacobi_iters: u32,          // offset 12
    pub post_collision_passes: u32, // offset 16
    pub polish_passes: u32,         // offset 20
    pub layer_shock: f32,           // offset 24
    pub damping: f32,               // offset 28
    pub gravity: [f32; 3],          // offset 32
    pub deflate_offset_m: f32,      // offset 44
    pub inflate_progress: f32,      // offset 48
    pub overstretch_limit: f32,     // offset 52
    pub max_multipass: u32,         // offset 56
    pub enable_self_collision: u32, // offset 60
    pub enable_body_collision: u32, // offset 64
    pub max_contacts_per_vert: u32, // offset 68
    pub contact_stiffness: f32,     // offset 72
    pub friction_scale: f32,        // offset 76
    pub weld_stage: u32,            // offset 80 (0 = soft stitch, 1 = welded + gravity)
    pub _pad: [u32; 3],             // offset 84
}

impl Default for SolverParamsPod {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substeps: 8,
            gs_iters: 4,
            jacobi_iters: 2,
            post_collision_passes: 4,
            polish_passes: 2,
            layer_shock: 4.0,
            damping: 0.04,
            gravity: [0.0, -9.81, 0.0],
            deflate_offset_m: 0.0,
            inflate_progress: 1.0,
            overstretch_limit: 1.15,
            max_multipass: 3,
            enable_self_collision: 1,
            enable_body_collision: 1,
            max_contacts_per_vert: 64,
            contact_stiffness: 0.85,
            friction_scale: 1.0,
            weld_stage: 1,
            _pad: [0; 3],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Default)]
pub struct DiagnosticsPod {
    pub max_penetration_mm: f32,    // offset 0
    pub penetrating_verts: u32,     // offset 4
    pub max_seam_gap_mm: f32,       // offset 8
    pub layer_inversions: u32,      // offset 12
    pub max_strain_pct: f32,        // offset 16
    pub mean_stress_kpa: f32,       // offset 20
    pub max_stress_kpa: f32,        // offset 24
    pub fit_tight_ratio: f32,       // offset 28
    pub contact_overflow_count: u32,// offset 32
    pub multipass_retries: u32,     // offset 36
    pub solve_time_ms: f32,         // offset 40
    pub active_backend: u32,        // offset 44 (0 = CPU_RAYON, 1 = CUDA)
    pub self_intersections: u32,    // offset 48
    pub _pad: [u32; 3],             // offset 52
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Default)]
pub struct TriCraftPod {
    pub solidify_strength: f32, // offset 0
    pub pressure_pa: f32,       // offset 4
    pub steam_relax: f32,       // offset 8
    pub pressure_zone_id: i32,  // offset 12 (-1 = none)
    pub _pad: [f32; 4],         // offset 16
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Default)]
pub struct ButtonConstraintPod {
    pub v_button: u32,  // offset 0
    pub v_hole: u32,    // offset 4
    pub radius_m: f32,  // offset 8
    pub compliance: f32,// offset 12
    pub engaged: u32,   // offset 16
    pub _pad: [u32; 3], // offset 20
}

/// 2026–2027 frontier solver paradigm selector.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolverParadigm {
    /// Legacy substepped XPBD (v0.2.0 baseline preserved for parity).
    XpbdLegacy = 0,
    /// 2026–2027 Augmented Vertex Block Descent + Local Schur Relaxation + Periodic Anderson Acceleration.
    #[default]
    AvbdSchurPaa = 1,
}

/// Contact formulation selector covering 2025–2026 barrier-filtered, barrier-free CCD, and differentiable smooth contact.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContactBarrierMode {
    /// Legacy v0.2.0 layer-shock repulsion.
    LayerShockLegacy = 0,
    /// Biphasic Barrier-Filtered Thickened Contact b(d - eta, d_hat - eta) with stencil filtering.
    #[default]
    BarrierFilteredThickness = 1,
    /// Barrier-Free Penetration-Free CCD + AVBD inequality multipliers + lagged IPC Coulomb friction.
    BarrierFreeCcd = 2,
    /// C^2 Long-Range Smooth Differentiable Contact kernel for inverse optimization.
    LongRangeSmoothDiff = 3,
}

/// Membrane strain-limiting energy model.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StrainLimitModel {
    /// Legacy v0.2.0 hard directional stretch clamp.
    HardClampLegacy = 0,
    /// StiffGIPC C^2-continuous clamped cubic inexact I_5 strain-limiting potential.
    #[default]
    CubicInexactI5 = 1,
}

/// High-level serde configuration for the 2026–2027 AVBD-Schur-PAA + Barrier/CCD + Adjoint solver.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct SolverConfigV3 {
    #[serde(default)]
    pub paradigm: SolverParadigm,
    #[serde(default)]
    pub contact_mode: ContactBarrierMode,
    #[serde(default)]
    pub strain_model: StrainLimitModel,
    #[serde(default = "default_avbd_iters")]
    pub avbd_iters: u32,
    /// Local Schur complement relaxation factor in `[0.0, 0.95]` (mitigates VBD pseudo-stiffness).
    #[serde(default = "default_schur_relax")]
    pub schur_relaxation: f32,
    /// Periodic Anderson Acceleration mixing period K (0 disables AA).
    #[serde(default = "default_paa_k")]
    pub paa_period_k: u32,
    /// Anderson Acceleration history window m in `[2, 8]`.
    #[serde(default = "default_paa_m")]
    pub paa_history_m: u32,
    /// Chebyshev spectral radius estimate in `[0.0, 0.995]`.
    #[serde(default = "default_cheb_rho")]
    pub chebyshev_rho: f32,
    /// Initial AVBD augmented Lagrangian penalty beta_0.
    #[serde(default = "default_beta_init")]
    pub avbd_beta_init: f32,
    /// Maximum AVBD augmented Lagrangian penalty beta_max.
    #[serde(default = "default_beta_max")]
    pub avbd_beta_max: f32,
    /// Dual multiplier warm-start decay gamma in `[0.0, 1.0]`.
    #[serde(default = "default_gamma")]
    pub avbd_gamma: f32,
    /// StiffGIPC cubic I_5 strain-limiting stiffness weight lambda'.
    #[serde(default = "default_i5_weight")]
    pub i5_strain_weight: f32,
    /// Barrier activation distance d_hat in mm.
    #[serde(default = "default_dhat_mm")]
    pub barrier_dhat_mm: f32,
    /// Core thickness offset eta in mm for biphasic barrier b(d - eta, d_hat - eta).
    #[serde(default = "default_eta_mm")]
    pub barrier_eta_mm: f32,
    /// Long-range smooth contact length scale sigma in mm.
    #[serde(default = "default_sigma_mm")]
    pub long_range_sigma_mm: f32,
    /// Enable implicit-adjoint sensitivity calculation.
    #[serde(default)]
    pub enable_adjoint: bool,
}

fn default_avbd_iters() -> u32 { 12 }
fn default_schur_relax() -> f32 { 0.65 }
fn default_paa_k() -> u32 { 4 }
fn default_paa_m() -> u32 { 4 }
fn default_cheb_rho() -> f32 { 0.92 }
fn default_beta_init() -> f32 { 1.0e4 }
fn default_beta_max() -> f32 { 1.0e8 }
fn default_gamma() -> f32 { 0.99 }
fn default_i5_weight() -> f32 { 2.5e4 }
fn default_dhat_mm() -> f32 { 2.5 }
fn default_eta_mm() -> f32 { 0.6 }
fn default_sigma_mm() -> f32 { 15.0 }

impl Default for SolverConfigV3 {
    fn default() -> Self {
        Self {
            paradigm: SolverParadigm::AvbdSchurPaa,
            contact_mode: ContactBarrierMode::BarrierFilteredThickness,
            strain_model: StrainLimitModel::CubicInexactI5,
            avbd_iters: default_avbd_iters(),
            schur_relaxation: default_schur_relax(),
            paa_period_k: default_paa_k(),
            paa_history_m: default_paa_m(),
            chebyshev_rho: default_cheb_rho(),
            avbd_beta_init: default_beta_init(),
            avbd_beta_max: default_beta_max(),
            avbd_gamma: default_gamma(),
            i5_strain_weight: default_i5_weight(),
            barrier_dhat_mm: default_dhat_mm(),
            barrier_eta_mm: default_eta_mm(),
            long_range_sigma_mm: default_sigma_mm(),
            enable_adjoint: false,
        }
    }
}

impl SolverConfigV3 {
    pub fn validate(&self) -> Result<(), crate::IrError> {
        if !self.schur_relaxation.is_finite() || !(0.0..=0.98).contains(&self.schur_relaxation) {
            return Err(crate::IrError::InvalidParam {
                field: "solver_v3.schur_relaxation".into(),
                reason: "must lie in [0.0, 0.98]".into(),
            });
        }
        if !self.chebyshev_rho.is_finite() || !(0.0..=0.999).contains(&self.chebyshev_rho) {
            return Err(crate::IrError::InvalidParam {
                field: "solver_v3.chebyshev_rho".into(),
                reason: "must lie in [0.0, 0.999]".into(),
            });
        }
        if !self.avbd_beta_init.is_finite()
            || !self.avbd_beta_max.is_finite()
            || self.avbd_beta_init <= 0.0
            || self.avbd_beta_max < self.avbd_beta_init
        {
            return Err(crate::IrError::InvalidParam {
                field: "solver_v3.avbd_beta".into(),
                reason: "0 < avbd_beta_init <= avbd_beta_max required".into(),
            });
        }
        if !self.barrier_dhat_mm.is_finite()
            || !self.barrier_eta_mm.is_finite()
            || self.barrier_eta_mm < 0.0
            || self.barrier_dhat_mm <= self.barrier_eta_mm
        {
            return Err(crate::IrError::InvalidParam {
                field: "solver_v3.barrier_dhat_mm/barrier_eta_mm".into(),
                reason: "0 <= barrier_eta_mm < barrier_dhat_mm required".into(),
            });
        }
        Ok(())
    }

    pub fn to_pod(&self) -> SolverParadigmPod {
        SolverParadigmPod {
            paradigm: self.paradigm as u32,
            contact_mode: self.contact_mode as u32,
            strain_model: self.strain_model as u32,
            avbd_iters: self.avbd_iters.max(1),
            schur_relaxation: self.schur_relaxation,
            paa_period_k: self.paa_period_k,
            paa_history_m: self.paa_history_m.clamp(1, 8),
            chebyshev_rho: self.chebyshev_rho,
            avbd_beta_init: self.avbd_beta_init,
            avbd_beta_max: self.avbd_beta_max,
            avbd_gamma: self.avbd_gamma,
            i5_strain_weight: self.i5_strain_weight,
            barrier_dhat_m: self.barrier_dhat_mm * 1e-3,
            barrier_eta_m: self.barrier_eta_mm * 1e-3,
            long_range_sigma_m: self.long_range_sigma_mm * 1e-3,
            enable_adjoint: u32::from(self.enable_adjoint),
        }
    }
}

/// Output of implicit-function-theorem adjoint differentiation through cloth equilibrium.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Default)]
pub struct AdjointSensitivityReport {
    pub loss: f64,
    pub d_loss_d_stretch_warp: f64,
    pub d_loss_d_stretch_weft: f64,
    pub d_loss_d_bend_warp: f64,
    pub d_loss_d_bend_weft: f64,
    pub d_loss_d_density_gsm: f64,
    pub d_loss_d_pattern_scale_u: f64,
    pub d_loss_d_pattern_scale_v: f64,
    pub adjoint_cg_iters: u32,
    pub adjoint_residual: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct SolverParadigmPod {
    pub paradigm: u32,           // offset 0
    pub contact_mode: u32,       // offset 4
    pub strain_model: u32,       // offset 8
    pub avbd_iters: u32,         // offset 12
    pub schur_relaxation: f32,   // offset 16
    pub paa_period_k: u32,       // offset 20
    pub paa_history_m: u32,      // offset 24
    pub chebyshev_rho: f32,      // offset 28
    pub avbd_beta_init: f32,     // offset 32
    pub avbd_beta_max: f32,      // offset 36
    pub avbd_gamma: f32,         // offset 40
    pub i5_strain_weight: f32,   // offset 44
    pub barrier_dhat_m: f32,     // offset 48
    pub barrier_eta_m: f32,      // offset 52
    pub long_range_sigma_m: f32, // offset 56
    pub enable_adjoint: u32,     // offset 60
}

impl Default for SolverParadigmPod {
    fn default() -> Self {
        SolverConfigV3::default().to_pod()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Default)]
pub struct AdjointGradPod {
    pub d_stretch_warp: f32,   // offset 0
    pub d_stretch_weft: f32,   // offset 4
    pub d_bend_warp: f32,      // offset 8
    pub d_bend_weft: f32,      // offset 12
    pub d_density_kg_m2: f32,  // offset 16
    pub d_pattern_scale_u: f32,// offset 20
    pub d_pattern_scale_v: f32,// offset 24
    pub _pad: f32,             // offset 28
}

const _: () = assert!(std::mem::size_of::<FabricParamPod>() == 96);
const _: () = assert!(std::mem::size_of::<TriStvkConstraintPod>() == 64);
const _: () = assert!(std::mem::size_of::<BendConstraintPod>() == 64);
const _: () = assert!(std::mem::size_of::<SeamConstraintPod>() == 48);
const _: () = assert!(std::mem::size_of::<AttachConstraintPod>() == 48);
const _: () = assert!(std::mem::size_of::<SolverParamsPod>() == 96);
const _: () = assert!(std::mem::size_of::<DiagnosticsPod>() == 64);
const _: () = assert!(std::mem::size_of::<TriCraftPod>() == 32);
const _: () = assert!(std::mem::size_of::<ButtonConstraintPod>() == 32);
const _: () = assert!(std::mem::size_of::<SolverParadigmPod>() == 64);
const _: () = assert!(std::mem::size_of::<AdjointGradPod>() == 32);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn verify_cuda_pod_layout_offsets() {
        assert_eq!(offset_of!(FabricParamPod, stretch_warp), 16);
        assert_eq!(offset_of!(FabricParamPod, buckling_angle_rad), 52);
        assert_eq!(offset_of!(FabricParamPod, grain_rad), 92);

        assert_eq!(offset_of!(TriStvkConstraintPod, dm_inv), 16);
        assert_eq!(offset_of!(TriStvkConstraintPod, rest_area), 32);
        assert_eq!(offset_of!(TriStvkConstraintPod, strain_limit_v), 60);

        assert_eq!(offset_of!(BendConstraintPod, rest_angle), 16);
        assert_eq!(offset_of!(BendConstraintPod, buckling_angle_rad), 24);
        assert_eq!(offset_of!(BendConstraintPod, is_seam_fold), 44);

        assert_eq!(offset_of!(SeamConstraintPod, rest_len), 8);
        assert_eq!(offset_of!(SeamConstraintPod, sublayer_bias), 20);
        assert_eq!(offset_of!(SeamConstraintPod, weld_ready), 32);

        assert_eq!(offset_of!(AttachConstraintPod, bary), 8);
        assert_eq!(offset_of!(AttachConstraintPod, sliding_rate), 20);

        assert_eq!(offset_of!(SolverParamsPod, layer_shock), 24);
        assert_eq!(offset_of!(SolverParamsPod, gravity), 32);
        assert_eq!(offset_of!(SolverParamsPod, weld_stage), 80);

        assert_eq!(offset_of!(DiagnosticsPod, max_penetration_mm), 0);
        assert_eq!(offset_of!(DiagnosticsPod, contact_overflow_count), 32);
        assert_eq!(offset_of!(DiagnosticsPod, self_intersections), 48);

        assert_eq!(offset_of!(TriCraftPod, pressure_pa), 4);
        assert_eq!(offset_of!(TriCraftPod, pressure_zone_id), 12);
        assert_eq!(offset_of!(ButtonConstraintPod, engaged), 16);

        assert_eq!(offset_of!(SolverParadigmPod, schur_relaxation), 16);
        assert_eq!(offset_of!(SolverParadigmPod, avbd_beta_init), 32);
        assert_eq!(offset_of!(SolverParadigmPod, barrier_dhat_m), 48);
        assert_eq!(offset_of!(SolverParadigmPod, enable_adjoint), 60);
        assert_eq!(offset_of!(AdjointGradPod, d_density_kg_m2), 16);
    }
}
