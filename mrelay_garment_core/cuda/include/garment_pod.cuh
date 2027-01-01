#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Byte-exact mirror of Rust `garment-ir/src/pod.rs` (#[repr(C)] + bytemuck::Pod).
// Static assertions guarantee zero host/device struct drift.

typedef struct FabricParamPod {
    float density_kg_m2;            // 0
    float thickness_collision_m;    // 4
    float thickness_render_m;       // 8
    float skin_offset_m;            // 12
    float stretch_warp;             // 16
    float stretch_weft;             // 20
    float shear;                    // 24
    float poisson_ratio;            // 28
    float compression_stiffness;    // 32
    float strain_limit_warp;        // 36
    float strain_limit_weft;        // 40
    float bend_warp;                // 44
    float bend_weft;                // 48
    float buckling_angle_rad;       // 52
    float buckling_stiffness;       // 56
    float internal_damping;         // 60
    float friction_static;          // 64
    float friction_dynamic;         // 68
    float shrinkage_warp_scale;     // 72
    float shrinkage_weft_scale;     // 76
    float plasticity_threshold_rad; // 80
    float plasticity_rate;          // 84
    float plasticity_hardening;     // 88
    float grain_rad;                // 92
} FabricParamPod;

typedef struct TriStvkConstraintPod {
    uint32_t v[3];        // 0
    uint32_t panel_id;    // 12
    float dm_inv[4];      // 16
    float rest_area;      // 32
    float stretch_warp;   // 36
    float stretch_weft;   // 40
    float shear;          // 44
    float poisson;        // 48
    float comp_ratio;     // 52
    float strain_limit_u; // 56
    float strain_limit_v; // 60
} TriStvkConstraintPod;

typedef struct BendConstraintPod {
    uint32_t v[4];            // 0
    float rest_angle;         // 16
    float bend_stiff;         // 20
    float buckling_angle_rad; // 24
    float buckling_stiffness; // 28
    float plastic_thresh_rad; // 32
    float plastic_rate;       // 36
    float plastic_hardening;  // 40
    uint32_t is_seam_fold;    // 44
    float fold_strength;      // 48
    float rest_edge_len;      // 52
    float _pad[2];            // 56
} BendConstraintPod;

typedef struct SeamConstraintPod {
    uint32_t v_a;        // 0
    uint32_t v_b;        // 4
    float rest_len;      // 8
    float compliance;    // 12
    float tension_ratio; // 16
    int32_t sublayer_bias; // 20
    uint32_t is_elastic; // 24
    uint32_t is_taped;   // 28
    uint32_t weld_ready; // 32
    uint32_t _pad[3];    // 36
} SeamConstraintPod;

typedef struct AttachConstraintPod {
    uint32_t cloth_v;     // 0
    uint32_t body_tri;    // 4
    float bary[3];        // 8
    float sliding_rate;   // 20
    float velocity_blend; // 24
    float stiffness;      // 28
    float offset_m;       // 32
    float _pad[3];        // 36
} AttachConstraintPod;

typedef struct SolverParamsPod {
    float dt;                     // 0
    uint32_t substeps;            // 4
    uint32_t gs_iters;            // 8
    uint32_t jacobi_iters;        // 12
    uint32_t post_collision_passes; // 16
    uint32_t polish_passes;       // 20
    float layer_shock;            // 24
    float damping;                // 28
    float gravity[3];             // 32
    float deflate_offset_m;       // 44
    float inflate_progress;       // 48
    float overstretch_limit;      // 52
    uint32_t max_multipass;       // 56
    uint32_t enable_self_collision; // 60
    uint32_t enable_body_collision; // 64
    uint32_t max_contacts_per_vert; // 68
    float contact_stiffness;      // 72
    float friction_scale;         // 76
    uint32_t weld_stage;          // 80
    uint32_t _pad[3];             // 84
} SolverParamsPod;

typedef struct DiagnosticsPod {
    float max_penetration_mm;      // 0
    uint32_t penetrating_verts;    // 4
    float max_seam_gap_mm;         // 8
    uint32_t layer_inversions;     // 12
    float max_strain_pct;          // 16
    float mean_stress_kpa;         // 20
    float max_stress_kpa;          // 24
    float fit_tight_ratio;         // 28
    uint32_t contact_overflow_count; // 32
    uint32_t multipass_retries;    // 36
    float solve_time_ms;           // 40
    uint32_t active_backend;       // 44
    uint32_t self_intersections;   // 48
    uint32_t _pad[3];              // 52
} DiagnosticsPod;

typedef struct TriCraftPod {
    float solidify_strength;  // 0
    float pressure_pa;        // 4
    float steam_relax;        // 8
    int32_t pressure_zone_id; // 12
    float _pad[4];            // 16
} TriCraftPod;

typedef struct ButtonConstraintPod {
    uint32_t v_button;  // 0
    uint32_t v_hole;    // 4
    float radius_m;     // 8
    float compliance;   // 12
    uint32_t engaged;   // 16
    uint32_t _pad[3];   // 20
} ButtonConstraintPod;

typedef struct SolverParadigmPod {
    uint32_t paradigm;           // 0
    uint32_t contact_mode;       // 4
    uint32_t strain_model;       // 8
    uint32_t avbd_iters;         // 12
    float schur_relaxation;      // 16
    uint32_t paa_period_k;       // 20
    uint32_t paa_history_m;      // 24
    float chebyshev_rho;         // 28
    float avbd_beta_init;        // 32
    float avbd_beta_max;         // 36
    float avbd_gamma;            // 40
    float i5_strain_weight;      // 44
    float barrier_dhat_m;        // 48
    float barrier_eta_m;         // 52
    float long_range_sigma_m;    // 56
    uint32_t enable_adjoint;     // 60
} SolverParadigmPod;

typedef struct AdjointGradPod {
    float d_stretch_warp;    // 0
    float d_stretch_weft;    // 4
    float d_bend_warp;       // 8
    float d_bend_weft;       // 12
    float d_density_kg_m2;   // 16
    float d_pattern_scale_u; // 20
    float d_pattern_scale_v; // 24
    float _pad;              // 28
} AdjointGradPod;

#ifdef __cplusplus
} // extern "C"

static_assert(sizeof(FabricParamPod) == 96, "FabricParamPod size mismatch");
static_assert(sizeof(TriStvkConstraintPod) == 64, "TriStvkConstraintPod size mismatch");
static_assert(sizeof(BendConstraintPod) == 64, "BendConstraintPod size mismatch");
static_assert(sizeof(SeamConstraintPod) == 48, "SeamConstraintPod size mismatch");
static_assert(sizeof(AttachConstraintPod) == 48, "AttachConstraintPod size mismatch");
static_assert(sizeof(SolverParamsPod) == 96, "SolverParamsPod size mismatch");
static_assert(sizeof(DiagnosticsPod) == 64, "DiagnosticsPod size mismatch");
static_assert(sizeof(TriCraftPod) == 32, "TriCraftPod size mismatch");
static_assert(sizeof(ButtonConstraintPod) == 32, "ButtonConstraintPod size mismatch");
static_assert(sizeof(SolverParadigmPod) == 64, "SolverParadigmPod size mismatch");
static_assert(sizeof(AdjointGradPod) == 32, "AdjointGradPod size mismatch");
static_assert(offsetof(FabricParamPod, buckling_angle_rad) == 52, "offset mismatch");
static_assert(offsetof(TriStvkConstraintPod, dm_inv) == 16, "offset mismatch");
static_assert(offsetof(BendConstraintPod, is_seam_fold) == 44, "offset mismatch");
static_assert(offsetof(SeamConstraintPod, sublayer_bias) == 20, "offset mismatch");
static_assert(offsetof(AttachConstraintPod, sliding_rate) == 20, "offset mismatch");
static_assert(offsetof(SolverParamsPod, gravity) == 32, "offset mismatch");
static_assert(offsetof(DiagnosticsPod, contact_overflow_count) == 32, "offset mismatch");
static_assert(offsetof(TriCraftPod, pressure_zone_id) == 12, "offset mismatch");
static_assert(offsetof(ButtonConstraintPod, engaged) == 16, "offset mismatch");
static_assert(offsetof(SolverParadigmPod, schur_relaxation) == 16, "offset mismatch");
static_assert(offsetof(SolverParadigmPod, avbd_beta_init) == 32, "offset mismatch");
static_assert(offsetof(SolverParadigmPod, barrier_dhat_m) == 48, "offset mismatch");
static_assert(offsetof(SolverParadigmPod, enable_adjoint) == 60, "offset mismatch");
static_assert(offsetof(AdjointGradPod, d_density_kg_m2) == 16, "offset mismatch");
#endif
