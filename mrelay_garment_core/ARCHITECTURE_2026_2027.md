# MRelay Garment Core v0.3.0 — 2026–2027 Frontier Cloth Simulation & Parametric Pattern CAD Architecture RFC

**Status**: Proposed & In Implementation (`feat/garment-core-rust2024`)  
**Scope**: Strictly isolated under `mrelay_garment_core/` (7 Rust 2024 crates + CUDA `.cu` kernels + thin Python control plane)  
**Tracks**: GitHub Issue `#102` (v0.2.0 MD/CLO parity audit & M1–M4 roadmap), Issue `#65`

---

## 1. Motivation & Paradigm Shift (2024–2025 XPBD → 2026–2027 Frontier)

MRelay Garment Core v0.2.0 delivered a clean, zero-warning Rust 2024 + CUDA baseline (`23/23` Rust tests, `16/16` Python tests) using substepped XPBD with StVK orthotropic membranes and a polyline-based 2D pattern ops module. However, both our candid code audit (`#102`) and 2025–2026 peer-reviewed advances expose two structural bottlenecks in the legacy paradigm:

1. **Solver Paradigm Bottleneck**:
   - Substepped XPBD (`1` Gauss-Seidel/Jacobi pass per substep) suffers from slow global error propagation on stiff woven fabrics (`E > 5000 N/m`) and lacks hard-constraint guarantees for high stiffness ratios (seams, zippers, attachments, rigid-soft contact).
   - Vanilla Vertex Block Descent (VBD) scales to `>100M` DoFs with local `3x3` block Newton updates [cite: 982(2289,2293)], but exhibits **pseudo-stiffness** and severe stagnation in low-frequency modes because neighbors are held momentarily fixed [cite: 983(2291)], over-stretching under high loads [cite: 985(2302)], and convergence failure on infinite-stiffness hard constraints or high stiffness ratios [cite: 984(2294)].
   - Traditional IPC barriers guarantee non-intersection [cite: 976(2270)], yet introduce pattern distortion and **contact locking** between adjacent stencil primitives closer than material thickness [cite: 965(2235)], incur small times-of-impact (TOIs) in dense multi-layer contact [cite: 977(2273)], and produce exploding or vanishing gradients for differentiable inverse design [cite: 550(2234), 981(2284)].

2. **2D Pattern CAD & Topology Bottleneck**:
   - Modern 2025–2026 garment representations—such as **Garment Particles** (ordered cubic Bézier / arc parametric panel edges with 2D–3D symmetry) [cite: 959(2259,2261)] and **DressWild** (straight + Bézier edges, 6-DoF draping pose, and edge stitching tags) [cite: 961(2266)]—require a true **Parametric Curve B-Rep** rather than flat vertex-index polylines.
   - In v0.2.0, polyline mutations (`cut`, `merge`, `unfold`, `add_edge_dart`, `rotate_dart`, `slash_and_spread`, `add_seam_allowance`) either invalidated downstream `named_edges` indices, wiped seam references to `edge_0..edge_m`, or corrupted the Sew Line by mutating `outer_loop`. Furthermore, real benchmark CDT meshes exhibited `min_ang = 7.8 deg` slivers.

---

## 2. The 2026–2027 Unified Architecture

### Pillar I: Augmented Vertex Block Descent with Local Schur Relaxation & Periodic Anderson Acceleration (`AVBD-Schur-PAA`)

We preserve the legacy XPBD backend (`SolverParadigm::XpbdLegacy`) for regression parity while introducing a 2026–2027 frontier primary solver (`SolverParadigm::AvbdSchurPaa`) across both CPU (`Rayon` graph-colored sweeps) and CUDA `.cu` kernels:

1. **Augmented Lagrangian Vertex Block Descent (AVBD)** [cite: 984(2292,2294,2297)]:
   - Each hard or high-stiffness-ratio constraint $C_j(\mathbf{x})$ (seam welds, zipper teeth, button pairs, pin/body attachments, contact inequalities) carries a dual multiplier $\lambda_j$ and adaptive penalty $\beta_j \in [\beta_0, \beta_{\max}]$ with warm-start decay $\gamma \in (0, 1)$:
     $$E_{\text{AL}}(\mathbf{x}) = \sum_j \left(\lambda_j C_j(\mathbf{x}) + \frac{\beta_j}{2} \|C_j(\mathbf{x})\|^2\right), \quad \lambda_j \leftarrow \text{proj}\left(\lambda_j + \beta_j C_j(\mathbf{x})\right).$$
   - Each vertex $i$ solves a local SPD $3 \times 3$ block Newton step $\mathbf{H}_{ii} \Delta \mathbf{x}_i = -\mathbf{g}_i$ combining inertia $\frac{m_i}{h^2}\mathbf{I}$, orthotropic StVK + bending + simplified local Rayleigh damping [cite: 982(2296)], $I_5$ strain-limiting Hessians, and active augmented Lagrangian constraints.

2. **Local Schur Relaxation (SchurVBD)** [cite: 983(2291)]:
   - Standard VBD fixes neighbors ($\Delta \mathbf{x}_j = \mathbf{0}$), overestimating local curvature $\mathbf{H}_{ii}$ (pseudo-stiffness).
   - We compute the local Schur complement correction over the 1-ring incident neighborhood $\mathcal{N}(i)$:
     $$\mathbf{S}_{ii} = \mathbf{H}_{ii} - \omega_{\text{schur}} \sum_{j \in \mathcal{N}(i)} \mathbf{H}_{ij} \mathbf{H}_{jj}^{-1} \mathbf{H}_{ji}, \quad \omega_{\text{schur}} \in [0, 1],$$
     projected onto the SPD cone ($\lambda_{\min}(\mathbf{S}_{ii}) \ge \epsilon_{\text{spd}} \frac{m_i}{h^2}$). This restores compliance along low-frequency global modes and accelerates multi-panel drape settling without global linear solves.

3. **Periodic Anderson Acceleration over Chebyshev Sweeps (PAA-VBD)** [cite: 986(2301,2304)]:
   - Within each substep, vertices run Chebyshev-accelerated graph-colored sweeps ($\omega_k$ governed by estimated spectral radius $\rho$) for fast local convergence.
   - Every $K$ iterations (default $K=4$, history window $m=4$), a lightweight $m \times m$ Tikhonov-regularized least-squares Anderson mixing step combines recent residual vectors $\mathbf{r}_k = \mathbf{x}_k^{\text{sweep}} - \mathbf{x}_k$ to annihilate global cross-vertex error modes with energy-monotone safeguarding (rejecting any AA proposal that increases total incremental potential).

4. **$C^2$-Continuous Clamped Cubic Inexact $I_5$ Strain Limiting (StiffGIPC-style)** [cite: 581(2277,2278)] + **Adaptive Virtual Strain Guard (SIM1-style)** [cite: 985(2295,2299)]:
   - Along warp ($\mathbf{n}_u$) and weft ($\mathbf{n}_v$) material axes of deformation gradient $\mathbf{F}$, define $I_5^u = \|\mathbf{F}\mathbf{n}_u\|^2$ and limit stretch $s_{\max}^u = 1 + \varepsilon_{\lim}^u$:
     $$\Psi_{\text{SL}}^u(\mathbf{F}) = \lambda' a_t \max\!\left(\sqrt{I_5^u} - s_{\max}^u,\, 0\right)^3.$$
   - Because $\Psi_{\text{SL}}^u$ is $C^2$-continuous with closed-form gradient and PSD-projected $3\times 3$ vertex Hessian blocks, it eliminates VBD over-stretching without membrane locking.

---

### Pillar II: Penetration-Free Thickened & Differentiable Contact Suite

We unify three 2025–2026 contact formulations under `ContactBarrierMode`:

1. **Barrier-Filtered Thickened Contact (`BarrierFilteredThickness`)** [cite: 965(2238,2269,2271,2272)]:
   - Biphasic IPC barrier shifted by physical core thickness $\eta$:
     $$b(d, \hat{d}, \eta) = -\big((d - \eta) - (\hat{d} - \eta)\big)^2 \ln\!\left(\frac{d - \eta}{\hat{d} - \eta}\right) \quad \text{for } \eta < d < \hat{d}.$$
   - Stencil-neighborhood filtering skips topologically adjacent primitives whose rest distance is below thickness $\eta$, removing contact-locking distortion while supporting initial-overlap relaxation to equilibrium.

2. **Barrier-Free Penetration-Free CCD Contact (`BarrierFreeCcd`)** [cite: 977(2273,2274)]:
   - Uses continuous collision detection (cubic/bisection root-finding over triangle-vertex and edge-edge trajectories) to compute conservative maximum step times-of-impact (TOIs) and resolves active contacts directly through AVBD inequality multipliers ($\lambda_c \ge 0$, $C_{\text{gap}}(\mathbf{x}) \ge 0$) paired with lagged IPC Coulomb friction $\mathbf{g}_{n+1} = -\mu \lambda_n \mathbf{v}_{n+1}$ [cite: 978(2280)].

3. **Long-Range Smooth Differentiable Contact (`LongRangeSmoothDiff`)** [cite: 981(2284)]:
   - Combines a $C^2$-smooth non-prehensile contact kernel with non-vanishing long-range decay $\sigma > 0$ so implicit differentiation yields clean, bounded gradients even before hard contact engages.

4. **Multi-Layer Sequential & Offset-Ordered Stacking (DressWild / DAMA inspired)** [cite: 961(2251), 187(2254)]:
   - Panels are grouped by integer `layer` and ordered bottom-to-top during draping with monotonic radial clearance offsets, preventing initial cross-layer entanglement.

---

### Pillar III: Differentiable Implicit-Adjoint Sensitivity Layer

To support inverse fabric identification, fit optimization, and closed-loop AI pattern tailoring (aligning with differentiable cloth optimization [cite: 59(247), 981(2284)]):
- At converged quasi-static or substep equilibrium $\mathbf{g}(\mathbf{x}^*, \boldsymbol{\theta}) = \mathbf{0}$, the implicit function theorem gives:
  $$\mathbf{H}_{xx} \frac{\partial \mathbf{x}^*}{\partial \boldsymbol{\theta}} = -\frac{\partial \mathbf{g}}{\partial \boldsymbol{\theta}}, \qquad \frac{\mathrm{d}\mathcal{L}}{\mathrm{d}\boldsymbol{\theta}} = \frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}} - \mathbf{w}^\top \frac{\partial \mathbf{g}}{\partial \boldsymbol{\theta}}, \quad \mathbf{H}_{xx} \mathbf{w} = \nabla_{\mathbf{x}} \mathcal{L}.$$
- Implemented via conjugate-gradient / block-Jacobi-preconditioned adjoint solve on the sparse vertex-block Hessian, returning analytic gradients w.r.t. fabric stiffness (`stretch_warp`, `stretch_weft`, `bend_warp`, `bend_weft`, `density_gsm`) and 2D pattern scale/dart/anchor parameters, verified against central finite differences.

---

### Pillar IV: True Marvelous Designer / CLO 3D Parametric Curve B-Rep & Topology Kernel (Issue `#102` M1–M4)

1. **Parametric Curve B-Rep (`garment-ir` + `garment-pattern`)**:
   - First-class `AnchorPoint2D`, `CurveEdge` (`Line`, `QuadraticBezier`, `CubicBezier`, `Arc`), `NotchSpec` (`Slit`, `VNotch`, `TNotch`, `Castle`), per-edge `seam_allowance_mm` (Sew Line stays intact; Cut Line computed non-destructively via self-intersection-clipped offsetting), and `SymmetryLinkSpec` (Linked Instance / Mirror Editing graph propagating edits and seams automatically).
   - Every destructive/structural operation (`cut_and_sew` along arbitrary internal polylines/curves, `merge_panels`, `unfold`, `add_edge_dart`, `rotate_dart`, `slash_and_spread`, `trace_internal_shape`, `convert_to_hole`, `grade_panel_pointwise`, rigid-body rolling `walk_pattern`) preserves stable `edge_id`s and emits a `TopologyRemapReport` that automatically rewrites all dependent `SeamSpecV2`, `ElasticSpec`, and `TrimSpec` references.

2. **Industrial CAD I/O & Internal Line Sewing (`garment-pattern/src/cad_io.rs` + `garment-seam`)**:
   - Full AAMA / ASTM D6673 DXF reader/writer supporting `BLOCKS`/`INSERT` per panel, `ARC` / `LWPOLYLINE` bulge, `SPLINE`→Bézier, Layer `1` (Boundary/Cut), Layer `4` (Notches), Layer `8` (Internal lines), Layer `14` (Sew line), Layer `7` (Grainline), plus `.rul` grading rule tables.
   - `garment-seam` supports `EdgeTargetKind::InternalLine` sewing (patch pockets, pleated waistbands, princess overlays) with conformal mesh splitting and automatic seam remapping.

3. **Ruppert-Refined Constrained Delaunay Triangulation & Quad-Aligned Remeshing (`garment-mesh`)**:
   - Direct adaptive sampling of `CurveEdge` B-Rep boundaries + Ruppert circumcenter Steiner insertion guaranteeing `min_angle >= 20 deg` (zero `< 10 deg` slivers on curved darts/armholes), conformal internal-line constraint preservation, and clean `QuadAligned` grain-oriented remeshing.

4. **100% FFI ↔ Schema ↔ `TailorCraftEnv` Parity (`garment-ffi` + `python/` + `ir/`)**:
   - Every Rust CAD op, B-Rep symmetry op, AVBD-Schur-PAA solver mode, and differentiable adjoint query is exposed via C ABI FFI, mirrored in `garment_spec_v2.schema.json` & `harness_actions_v1.schema.json`, and wired 1:1 in `TailorCraftEnv` with zero Python geometry fallbacks.

---

## 3. Parallel SubAgent Execution Plan (Disjoint Ownership)

| Wave | Worker | Owned Files / Crates | Isolated `CARGO_TARGET_DIR` |
|---|---|---|---|
| **Prep (Parent)** | Parent | `garment-ir/src/*`, `cuda/include/garment_pod.cuh`, `ARCHITECTURE_2026_2027.md`, GitHub RFC Issue | `/tmp/mrelay_t0` |
| **Wave 1 — Worker 1** | Pattern B-Rep & Ops | `garment-pattern/src/{brep.rs, curve.rs, ops.rs, library.rs, lib.rs}` | `/tmp/mrelay_t1` |
| **Wave 1 — Worker 2** | CAD I/O & Seam Remap | `garment-pattern/src/cad_io.rs`, `garment-seam/src/lib.rs` | `/tmp/mrelay_t2` |
| **Wave 1 — Worker 3** | Ruppert CDT & Quad Mesh | `garment-mesh/src/lib.rs` (+ submodules) | `/tmp/mrelay_t3` |
| **Wave 1 — Worker 4** | 2026–2027 Solver & CUDA | `garment-solver/src/*`, `cuda/kernels/*`, `cuda/build_ptx.sh` | `/tmp/mrelay_t4` |
| **Wave 2 — Worker 5** | FFI, Schemas & Python | `garment-ffi/src/*`, `ir/*.json`, `python/mrelay_garment/*`, `python/tests/*` | `/tmp/mrelay_t5` |
| **Final (Parent)** | Full CI & GitHub Push | `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `pytest`, `g++ -std=c++20`, `git push` | `/tmp/mrelay_ci` |

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] A. H. Chen, Z. Liu, Y. Yang, and C. Yuksel, [**Vertex Block Descent**](https://doi.org/10.1145/3658179), *ACM Transactions on Graphics*, 2024. 10.1145/3658179

[2] Y. Qin, Y. Zhou, Q. Zhang, and Z. Zhang, [**SchurVBD: Accelerating Vertex Block Descent by Mitigating Pseudo-Stiffness via Local Schur Relaxation**](https://doi.org/10.1145/3872759), *ACM Transactions on Graphics*, 2026. 10.1145/3872759

[3] Y. Zhou et al., [**SIM1: Physics-Aligned Simulator as Zero-Shot Data Scaler in Deformable Worlds**](https://doi.org/10.1007/978-3-032-37258-1_33), *Lecture Notes in Computer Science*, 2026. 10.1007/978-3-032-37258-1_33

[4] C. Giles, E. Diaz, and C. Yuksel, [**Augmented Vertex Block Descent**](https://doi.org/10.1145/3731195), *ACM Transactions on Graphics*, 2025. 10.1145/3731195

[5] W. Du et al., [**Embedded IPC: Fast and Intersection-free Simulation in Reduced Subspace for Robot Manipulation**](https://doi.org/10.48550/arxiv.2409.16385), *Proceedings - IEEE International Conference on Robotics and Automation/Proceedings*, 2024. 10.48550/arxiv.2409.16385

[6] G. Gomez-Nogales, Z. Chen, R. Martin, E. Garces, and D. M. Kaufman, [**Unlocking Thickness Modeling for Codimensional Contact Simulation**](https://doi.org/10.48550/arxiv.2510.10256), *arXiv*, 2025. 10.48550/arxiv.2510.10256

[7] J. Zheng, Z. Luo, and M. Li, [**Robust and Efficient Penetration-Free Elastodynamics without Barriers**](https://doi.org/10.1145/3811035), *ACM Transactions on Graphics*, 2026. 10.1145/3811035

[8] Z. Liao, S. Wang, and T. Komura, [**SENC: Handling Self-collision in Neural Cloth Simulation**](https://arxiv.org/abs/2407.12479), *arxiv.org*, 2024. 10.48550/arxiv.2407.12479

[9] X. Ye, K. Wu, Z. Pan, and T. Komura, [**Efficient Differentiable Contact Model with Long-range Influence**](https://doi.org/10.48550/arxiv.2509.20917), *International Conference on Learning Representations*, 2026. 10.48550/arxiv.2509.20917

[10] K. Nakayama, I. Shen, R. Liu, Y. Wang, G. Wetzstein, and T. Igarashi, [**Garment Particles: A 2D–3D Symmetric Garment Representation for Generation and Editing**](https://doi.org/10.1145/3799902.3811102), *ACM SIGGRAPH Conference (SIGGRAPH)*, 2026. 10.1145/3799902.3811102

[11] T. Zeng et al., [**DressWild: Feed-Forward Pose-Agnostic Garment Sewing Pattern Generation from In-the-Wild Images**](https://doi.org/10.48550/arxiv.2602.16502), *arXiv*, 2026. 10.48550/arxiv.2602.16502

[12] Y. Yang, N. V. Navkar, and Z. Deng, [**Periodic Anderson Acceleration for GPU-based Elastic Body Simulation**](https://doi.org/10.1145/3819834), *Proceedings of the ACM on Computer Graphics and Interactive Techniques*, 2026. 10.1145/3819834

[13] K. Huang, X. Lu, H. Lin, T. Komura, and M. Li, [**StiffGIPC: Advancing GPU IPC for stiff affine-deformable simulation**](https://arxiv.org/abs/2411.06224), *arxiv.org*, 2024. 10.1145/3735126

[14] K. You, J. Zheng, and M. Li, [**Energy-Controllable Time Integration for Elastodynamic Contact**](https://doi.org/10.1145/3840297), *ACM Transactions on Graphics*, 2026. 10.1145/3840297

[15] D. Eskandar, B. Kabadayi, G. Tiwari, and G. Pons‐Moll, [**DAMA: Disentangled Body-Anchored Gaussians for Controllable Multi-Layered Avatars**](https://doi.org/10.48550/arxiv.2605.21001), *IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2026. 10.48550/arxiv.2605.21001

[16] Y. Zhang, F. Liu, X. Liang, and M. C. Yip, [**Achieving Autonomous Cloth Manipulation with Optimal Control via Differentiable Physics-Aware Regularization and Safety Constraints**](https://doi.org/10.48550/arxiv.2309.11655), *Proceedings - IEEE International Conference on Robotics and Automation/Proceedings*, 2023. 10.48550/arxiv.2309.11655
