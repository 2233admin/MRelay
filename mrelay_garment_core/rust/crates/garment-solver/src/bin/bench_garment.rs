use garment_ir::{FabricPhysicsV2, MeshMode, NamedEdge, PanelSpecV2, SolverParamsPod};
use garment_mesh::mesh_panel;
use garment_seam::CompiledSeams;
use garment_solver::GarmentSolver;
use std::collections::HashMap;
use std::time::Instant;

fn make_grid_panel(target_verts: usize) -> PanelSpecV2 {
    let side = (target_verts as f64).sqrt().round().max(10.0) as f32;
    let size_m = 1.0_f32;
    let pd_mm = (size_m * 1000.0) / (side - 1.0);
    PanelSpecV2 {
        id: format!("bench_{target_verts}"),
        fabric: "cotton_poplin".into(),
        layer: 0,
        grain_deg: 0.0,
        particle_distance_mm: pd_mm,
        mesh_mode: MeshMode::QuadAligned,
        outer_loop: vec![[0.0, 0.0], [size_m, 0.0], [size_m, size_m], [0.0, size_m]],
        named_edges: vec![
            NamedEdge {
                name: "bottom".into(),
                vertex_indices: vec![0, 1],
            },
            NamedEdge {
                name: "right".into(),
                vertex_indices: vec![1, 2],
            },
            NamedEdge {
                name: "top".into(),
                vertex_indices: vec![2, 3],
            },
            NamedEdge {
                name: "left".into(),
                vertex_indices: vec![3, 0],
            },
        ],
        holes: vec![],
        internal_lines: vec![],
        zones: vec![],
        local_refinements: vec![],
        arrange: None,
        ..Default::default()
    }
}

fn bench_with_threads(
    panel: &garment_mesh::PanelMesh,
    fabs: &HashMap<String, FabricPhysicsV2>,
    params: &SolverParamsPod,
    frames: usize,
    threads: usize,
) -> (f64, f64, f32, usize, usize) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool build failed");
    pool.install(|| {
        let mut solver =
            GarmentSolver::from_panels(std::slice::from_ref(panel), fabs, CompiledSeams::default())
                .expect("solver init failed");
        solver.pin_vertex(0);
        solver.pin_vertex(1);
        let t_sim = Instant::now();
        let mut last_diag = Default::default();
        for _ in 0..frames {
            last_diag = solver.step(params).expect("step failed");
        }
        let sim_ms = t_sim.elapsed().as_secs_f64() * 1000.0;
        let ms_per_frame = sim_ms / frames as f64;
        let ms_per_substep = ms_per_frame / params.substeps as f64;
        (
            ms_per_frame,
            ms_per_substep,
            last_diag.max_strain_pct,
            solver.tri_constraints.batches.len(),
            solver.bend_constraints.batches.len(),
        )
    })
}

fn main() {
    let avail_threads = rayon::current_num_threads();
    let multi_threads = avail_threads.clamp(2, 8);
    println!(
        "=== MRelay Garment Core (Rust 2024 CPU Rayon) Scaling Microbenchmark (1T vs {multi_threads}T) ==="
    );
    let fabs = HashMap::from([(
        "cotton_poplin".into(),
        FabricPhysicsV2::preset("cotton_poplin").unwrap(),
    )]);

    for &target_v in &[1_000usize, 4_000, 10_000] {
        let spec = make_grid_panel(target_v);
        let t_mesh = Instant::now();
        let panel = mesh_panel(&spec).expect("mesh failed");
        let mesh_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;

        let n_v = panel.uv.len();
        let n_t = panel.triangles.len();
        let min_ang = panel.min_angle_deg();

        let params = SolverParamsPod {
            dt: 1.0 / 60.0,
            substeps: 4,
            gs_iters: 2,
            jacobi_iters: 1,
            post_collision_passes: 1,
            polish_passes: 1,
            enable_self_collision: 0,
            enable_body_collision: 0,
            ..Default::default()
        };

        let frames = 5;
        let (f1, sub1, strain1, tc, bc) = bench_with_threads(&panel, &fabs, &params, frames, 1);
        let (fm, subm, _strainm, _, _) =
            bench_with_threads(&panel, &fabs, &params, frames, multi_threads);
        let speedup = f1 / fm.max(1e-6);

        println!(
            "target={target_v:>6} | verts={n_v:>6} tris={n_t:>6} min_ang={min_ang:>4.1}deg | mesh={mesh_ms:>7.2} ms | 1T={f1:>7.2} ms ({sub1:>5.2}/sub) | {multi_threads}T={fm:>7.2} ms ({subm:>5.2}/sub) | speedup={speedup:>4.2}x | colors={tc}/{bc} | strain={strain1:.2}%"
        );
    }
}
