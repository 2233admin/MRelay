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

const _: () = assert!(std::mem::size_of::<FabricParamPod>() == 96);
const _: () = assert!(std::mem::size_of::<TriStvkConstraintPod>() == 64);
const _: () = assert!(std::mem::size_of::<BendConstraintPod>() == 64);
const _: () = assert!(std::mem::size_of::<SeamConstraintPod>() == 48);
const _: () = assert!(std::mem::size_of::<AttachConstraintPod>() == 48);
const _: () = assert!(std::mem::size_of::<SolverParamsPod>() == 96);
const _: () = assert!(std::mem::size_of::<DiagnosticsPod>() == 64);
const _: () = assert!(std::mem::size_of::<TriCraftPod>() == 32);
const _: () = assert!(std::mem::size_of::<ButtonConstraintPod>() == 32);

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
    }
}
