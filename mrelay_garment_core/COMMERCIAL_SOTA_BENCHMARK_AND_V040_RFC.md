# Commercial VFX & Fashion CAD SOTA Benchmark Matrix and `v0.4.0` Architecture RFC

**Target System**: `mrelay_garment_core` (`v0.3.0` -> `v0.4.0` Commercial Production Tier)  
**Benchmark Reference Class**: Weta FX (`Loki` multiphysics / anatomical tissue-cloth coupling), CLO 3D / Marvelous Designer (2D/3D garment CAD & physical fabric calibration), SideFX Houdini Vellum / FEM, NVIDIA `Planar-DAT` / `Warp`, and Unreal Engine Chaos Cloth / OpenUSD production pipelines.  
**Engineering Standard**: Every architectural gap, algorithmic choice, and target KPI below is grounded in peer-reviewed publications and empirical benchmarks verified during this project.

---

## 1. Executive Verdict: Where `v0.3.0` Stands Against Commercial SOTA

With `v0.3.0` verified at `53/53` Rust tests (`0` Clippy warnings), `21/21` end-to-end Python tests, `7/7` C++20-syntax-clean CUDA `.cu` kernels, and `46` C ABI exports (`43/43` CAD ops, `62/62` action modes), `mrelay_garment_core` has closed the foundational gap with standalone fashion CAD and modern academic cloth solvers:
- **2D Pattern B-Rep CAD**: Non-destructive Cut vs. Sew lines, parametric Bézier/Arc B-Rep, ASTM D6673 DXF/RUL, symmetry propagation, rigid rolling Walk Pattern, internal-line sewing, and automatic post-edit seam topology remapping now match commercial fashion CAD core semantics.
- **Meshing & 2026–2027 Local-Global Physics**: Ruppert/Üngör conformal CDT (`0` `<10°` slivers on clean B-Rep), graph-colored AVBD + SchurVBD + PAA-VBD (`26.86×` lower static residual than plain VBD on `7500 N/m` stiff woven cloth) [cite: 984(2418), 1019(2421)], StiffGIPC $C^2$ cubic $I_5$ strain limiting [cite: 581(2425,2426)], 3-mode contact (`BarrierFilteredThickness`, `BarrierFreeCcd` + IPC Coulomb friction, `LongRangeSmoothDiff`) [cite: 977(2427), 965(2269)], and implicit-adjoint sensitivities (`0.00%–0.37%` relative error vs. central finite differences) establish a frontier solver foundation.

**However, a true commercial VFX & studio-benchmark system (Weta FX `Loki` / CLO 3D Enterprise / Houdini Vellum / SIGGRAPH 2026 `Planar-DAT`) imposes six production requirements that `v0.3.0` does not yet satisfy**:
1. **Ultra-Dense Multi-Layer Contact & Untangling at Studio Scale**: Production costumes stack collars, lapels, linings, interfacings, armor straps, and pleats under high-velocity character motion where naive repulsive potentials trap existing penetrations [cite: 550(2353), 1016(2409)], whereas 2026 `Planar-DAT` handles `200` cloth layers and `>20M` simultaneous contact pairs under `12.6 ms/step` on GPU without locking [cite: 1022(2432,2433)], and Global Intersection Analysis (GIA) / Intersection Contour Minimization (ICM) untangle pre-existing intersections [cite: 550(2411), 1017(2413), 1018(2415)].
2. **Unified Multiphysics & Codimensional Coupling (Weta FX `Loki` Paradigm)**: Weta FX's `Loki` demonstrates that feature-film fidelity requires a declarative state-machine scheduler with unified 1D (rods/yarns/straps/hair), 2D (cloth shells), and 3D (flesh/muscle/fascia/rigid-body) collision and attachment constraints rather than isolated cloth-only loops [cite: 988(2305,2307,2308,2310)], paired with coupled soft-body/cloth solves (C-IPC / XPBI / EMU) [cite: 992(2323), 590(2330), 48(2181)].
3. **Micro-to-Macro Real Fabric Mechanics (Beyond StVK)**: Linear StVK deviates noticeably from commercial FEM and real textiles at large strain and high stiffness (membrane locking at `~10 MPa` Young's modulus) [cite: 581(2351), 1012(2400)]. Commercial SOTA requires **Homogenized Yarn-Level Cloth (HYLC)** nonlinear constitutive tables [cite: 996(2337), 952(2338,2344), 998(2342)], physical fabric digitization (`KES-FB` / `FAST` / Cusick Drape `≤15%` validation) [cite: 1005(2375), 1006(2377), 1007(2380), 1008(2381)], and differentiable frequency-based inverse parameter calibration (`Unphased Wrinkles` / `DiffXPBD`) [cite: 955(2349), 1012(2393)].
4. **Two-Way Aerodynamics, Wind-Field Drag/Lift & Micro-Flutter**: Studio hero capes, dresses, and athletic garments require angle-of-attack-dependent drag/lift, lee shadowing, and laminar-to-turbulent transition forces rather than isotropic velocity damping [cite: 990(2313), 991(2314), 989(2315,2318)].
5. **Production Studio Interchange & Render-Sim Decoupling (`OpenUSD` + `Alembic`)**: Studios run `600+` costume shots and `1,000+` cloth simulation tasks per film [cite: 1014(2406)]. Default USD cloth imports in engines like Unreal Chaos Cloth fail when warp/weft metadata drifts from solver configs or when render and simulation meshes share identical density [cite: 49(2170)]. Commercial SOTA mandates strict **OpenUSD (`UsdGeomMesh` + custom `MRelayClothAPI` schema) & Alembic (`.abc`)** streaming caches, decoupled simulation-vs-subdivision/yarn-card render proxies [cite: 951(2157,2350), 1003(2365)], and shot-level deterministic cache replay.
6. **Hardware-Verified GPU Multi-Layer Parity & Shot-Farm Engineering Specs**: Full `nvcc` PTX execution on NVIDIA `sm_80`/`sm_89`/`sm_90` GPUs with deterministic CPU↔GPU bit-tolerance CI, memory-budget guarantees (`≤8 GB` VRAM via barrier-augmented Lagrangian / matrix-free VBD) [cite: 1023(2434,2435)], and production telemetry.

---

## 2. Commercial SOTA Gap Matrix (`v0.3.0` vs. Industry Benchmarks)

| Capability Pillar | Weta FX `Loki` / Tissue | CLO 3D / Marvelous Designer | Houdini Vellum / NVIDIA `Planar-DAT` | MRelay Garment Core `v0.3.0` (Current) | `v0.4.0` Commercial-SOTA Target |
|:---|:---|:---|:---|:---|:---|
| **1. Multiphysics Architecture & Scheduling** | Declarative state machine + automatic scheduler coupling 1D rods, 2D shells, 3D FEM/MPM/FLIP/rigid [cite: 988(2305,2307,2310)] | Cloth + rigid avatars + trims/buttons/zippers | Vellum unified XPBD constraints (cloth, hair, soft-body, grains) | Cloth + rigid body collider + buttons/piping/cavity pressure; imperative step loop | **Declarative Multiphysics Graph (`garment-graph`)**: unified 1D Cosserat rods (straps/drawstrings/stitch threads/hair) + 2D cloth shells + 3D XPBI/FEM flesh-skin collider + rigid buckles |
| **2. High-Stiffness Solver & Global Coupling** | Custom sparse linear solvers + MPI distribution [cite: 988(2309)] | Proprietary implicit Newton/PBD hybrid | GPU XPBD / Newton-IPC / `Planar-DAT` [cite: 1022(2432)] | Graph-colored AVBD + local SchurVBD + PAA-VBD (`26.86×` lower residual vs. VBD) [cite: 984(2418)] | **Subspace Coordinate Condensation** (coarse-grid Schur complement matching Newton convergence across resolutions) [cite: 1019(2421)] + GPU Warp/CUDA parity |
| **3. Multi-Layer Contact, Thickness & Untangling** | Unified 1D/2D/3D collision + production untangling [cite: 988(2308)] | Layer ordering + solid/skin offset + freeze/strengthen | `Planar-DAT` (`200` layers, `>20M` pairs, `<12.6 ms/step` GPU) [cite: 1022(2432,2433)] | `BarrierFilteredThickness` + `BarrierFreeCcd` + `LongRangeSmoothDiff` (`0.0000 mm` pen in unit tests) [cite: 965(2269)] | **Planar-DAT Contact Truncation** + **Global Intersection Analysis (GIA) / ICM Repulsive-Normal Untangler** for pre-existing & high-velocity multi-layer penetrations [cite: 550(2411), 1017(2413), 1018(2415)] |
| **4. Constitutive Fabric Physics & Calibration** | Anisotropic FEM + look-dev sculpting/grooming | Physical Fabric Kit (stretch, shear, bend, buckling, thickness) | StVK / Neo-Hookean / user VEX stress models | Orthotropic StVK + Buckling Dropoff + Plasticity + StiffGIPC Cubic $I_5$ + 10 presets [cite: 581(2425)] | **HYLC Nonlinear Yarn-Homogenized Constitutive Tables** [cite: 996(2337), 998(2342)] + **KES-FB / Cusick Drape Importer** (`≤15%` drape-coefficient error gate) [cite: 1007(2380)] + **Frequency-Loss Inverse Optimizer** (`Unphased Wrinkles` over our adjoint engine) [cite: 1012(2393)] |
| **5. Aerodynamics, Moisture & Tearing** | Two-way fluid/wind coupling (volumetric fluids + shells) [cite: 988(2307)] | Wind controller + gravity + steam/shrinkage | POP Wind / Vellum tearing & weld break thresholds | Isotropic drag + Steam/Solidify + Cavity pressure | **Per-Triangle Aerodynamic Drag/Lift + Lee Shadowing** [cite: 990(2313), 991(2314)] + **Stress-Threshold Seam/Fabric Tearing** [cite: 1013(2401)] + **Thermal/Moisture Shrinkage Buckling** [cite: 997(2341,2343)] |
| **6. 2D Pattern CAD & Grading** | Downstream from costume CAD (Marvelous/CLO) | Gold-standard parametric B-Rep, ASTM D6673 DXF/RUL, Walk, Trace, Symmetry, Grading | Procedural Vellum drape (weak 2D pattern CAD) | Parametric B-Rep, non-destructive Cut/Sew, ASTM D6673 DXF/RUL, Symmetry, Walk, Trace, Holes, Pointwise Grading, Auto Seam Remap | **Parametric Constraint Solver (2D Sketch Relations)** + **Dart/Pleat/Gathering Live Parametric History DAG** + **Native `.zprj`/CLO Metadata Bridge** |
| **7. Studio Interchange & Shot Pipeline** | Native OpenUSD / Alembic / Katana / Maya farm | `.zprj`, OBJ, FBX, Alembic (`.abc`), glTF, USD | Native Solaris OpenUSD (`UsdPhysics`) + Alembic `.abc` | JSON IR v2 + OBJ + DXF/RUL + Newton/Zozo adapters | **Native Rust OpenUSD (`.usda`/`.usdc`) & Alembic (`.abc`) Streaming Cache** with canonical warp/weft `MRelayClothAPI` attributes (eliminating USD↔solver property drift) [cite: 49(2170)] + **Decoupled Sim Mesh vs. Catmull-Clark Subdivision / Adaptive Yarn-Card Render Proxy** [cite: 951(2350), 1003(2365)] |

---

## 3. `v0.4.0` Commercial-SOTA Architecture Specification (6 Engineering Pillars)

```mermaid
%% caption: Figure 1: Target v0.4.0 commercial-SOTA multiphysics and production pipeline architecture for MRelay Garment Core.
flowchart LR
  CAD["1. Parametric 2D B-Rep CAD & History DAG\n(ASTM DXF/RUL, Live Constraints, Seam Remap)"]
  MAT["2. HYLC & KES-FB Material Engine\n(Yarn-Homogenized Tables + Adjoint Frequency Fit)"]
  SCHED["3. Declarative Multiphysics Scheduler\n(1D Rods + 2D Cloth + 3D Flesh/Rigid)"]
  SOLVE["4. Condensed AVBD + Planar-DAT + GIA\n(Coarse Schur Condensation, >200-Layer Contact, Untangling)"]
  AERO["5. Aerodynamics & Failure Mechanics\n(Drag/Lift/Lee Wind, Seam/Fabric Tearing)"]
  USD["6. Production Studio Interchange\n(OpenUSD MRelayClothAPI, Alembic Cache, Sim/Render Decoupling)"]

  CAD --> SCHED
  MAT --> SCHED
  SCHED --> SOLVE
  AERO --> SOLVE
  SOLVE --> USD
  USD -. "Inverse Video/Drape Loss" .-> MAT
```

### Pillar 1 — Declarative Multiphysics Coupling & 1D/2D/3D Codimensional Engine (`garment-multiphysics`)
- **Inspiration & Grounding**: Weta FX `Loki`'s declarative state-machine scheduler [cite: 988(2305,2310)], `C-IPC` coupled soft-body/cloth solves [cite: 590(2330)], `XPBI` [cite: 48(2181)], and `EMU` fascia-constrained muscle/flesh deformation [cite: 992(2323,2325)].
- **Engineering Spec**:
  - Replace hardcoded cloth-only substep loops with a **declarative phase graph** (`SimStageGraph`) declaring state dependencies (`Predict -> Broadphase -> CoupledElastodynamics -> ContactTruncate -> Friction -> Untangle -> Commit`) so 1D, 2D, and 3D entities couple without ad-hoc operator splitting (which causes wrong wrinkle orientations and numerical softening) [cite: 590(2346)].
  - Add **1D Discrete Elastic Rods (DER)** for drawstrings, bra/armor straps, belts, piping cores, and fringe/tassels sharing the exact same AVBD vertex-block assembly and contact broadphase.
  - Add **Deformable Anatomical Flesh / Skin-Sliding Proxy** (embedded coarse tetrahedral FEM / XPBI soft layer coupled to skeletal skinning with unilateral detachment/fascia constraints [cite: 995(2332), 814(2361)]) so tight garments (waistbands, collars, corsets, athletic wear) indent soft tissue realistically instead of colliding with a rigid mannequin.

### Pillar 2 — `Planar-DAT` Ultra-Dense Contact + Global Intersection Analysis (`GIA`) Untangler
- **Inspiration & Grounding**: SIGGRAPH 2026 `Planar-DAT` (`200` cloth layers, `>20M` contact pairs, `<12.6 ms/step` GPU without isotropic-truncation locking) [cite: 1022(2432,2433)]; `SENC`/`GIA` intersection-volume gradient [cite: 550(2411)]; `ICM` with repulsive normals [cite: 1017(2413)]; `GarmentCodeData v2` ray-intersection exclusion for initial penetrations [cite: 969(2354,2410)]; `ContourCraft` multi-garment recovery [cite: 1018(2415)].
- **Engineering Spec**:
  - Upgrade `contact_v3.rs` & `contact_barrier_ccd.cu` with **Planar-DAT Directional Truncation** (truncating only along the local contact-plane normal so tangential sliding and escaping motion never lock, even across `50–200` stacked layers).
  - Add a dedicated **GIA / ICM Untangling Pass** (`untangle.rs`): detect triangle-triangle intersection contours, compute oriented repulsive normals / enclosed penetration-volume gradients, and resolve pre-existing or animation-induced penetrations (e.g., fast-moving elbows, sudden pose teleportation, bad initial garment layering) without naive repulsion trapping vertices on the wrong side [cite: 550(2353), 184(2150)].
  - Enforce **Adaptive Contact Pool Sizing** on CPU/GPU (eliminating fixed-cap `contact_overflow_count` spikes on dense shirred/gathered fabrics).

### Pillar 3 — Subspace Coordinate Condensation (`SchurVBD` -> Global-Scale Convergence) & GPU Parity
- **Inspiration & Grounding**: `Coordinate Condensation` (Schur complement over coarse subspace matching Newton convergence across mesh resolutions) [cite: 1019(2421,2422)]; `Barrier-Augmented Lagrangian` (`8 GB` GPU memory scalability) [cite: 1023(2434,2435)].
- **Engineering Spec**:
  - Extend `avbd.rs` with a **2-level hierarchical Schur condensation preconditioner**: aggregate vertex blocks into coarse patches (`8–16` verts/patch), solve the tiny global coarse system via sparse Cholesky/PCG each outer iteration, and prolongate back into colored AVBD + PAA-VBD fine sweeps. This removes the $O(N)$ stiffness-propagation lag of purely local descent on `50k–200k` vertex hero film garments.
  - Run full NVIDIA GPU CI (`sm_80`/`sm_89`/`sm_90`) compiling all `.cu` kernels to PTX, verifying CPU↔GPU parity (`max |Δx| < 1e-4 m`) and benchmarking `10k / 50k / 200k` vertex hero garments.

### Pillar 4 — Homogenized Yarn-Level Constitutive Engine (`HYLC`) + Physical Fabric Calibration
- **Inspiration & Grounding**: `HYLC` (Sperl et al. 2020; Zhang et al. 2024; GPBD+HYLC Chaudhary et al. 2025) [cite: 996(2337), 952(2338,2344), 998(2342)]; `KES-FB` / `FAST` digitization & Cusick Drape `≤15%` error criterion [cite: 1006(2377), 1007(2380), 1008(2381)]; `Unphased Wrinkles` frequency-based differentiable calibration [cite: 1012(2393)]; `DiffXPBD` [cite: 955(2349)].
- **Engineering Spec**:
  - Add a **Tabulated Nonlinear Hyperelastic / HYLC Material Backend** (`constitutive_hylc.rs`) supporting piecewise-cubic warp/weft/shear stress-strain curves and asymmetric tension-compression-curling (capturing rib knits, stockinette curling, 98%-cotton/2%-spandex blends, leather, and stiff denim without linear StVK artifacts [cite: 996(2379), 1012(2400)]).
  - Build a **Physical Lab Importer & Virtual Cusick Drape Calibration Harness** (`garment-calib`): ingest standard `KES-FB` / `FAST` / CLO Fabric Kit test curves, run automated virtual Cusick Drape (`30 cm` circular swatch over `18 cm` pedestal) + cantilever bend tests, and gate every preset at **`≤10%` drape-coefficient error** (tighter than the published `15%` acceptability bound [cite: 1007(2380)]).
  - Expose a **Differentiable Frequency-Loss Inverse Fitter** built directly on `adjoint.rs` so real-world captured swatch videos or Houdini/CLO reference caches automatically fit MRelay fabric parameters [cite: 1012(2393)].

### Pillar 5 — Aerodynamics (Drag, Lift, Lee Shadowing), Tearing & Thermal/Moisture Mechanics
- **Inspiration & Grounding**: Cloth wind fields with lee shadowing [cite: 990(2313)], angle-of-attack fabric drag coefficients & laminar-to-turbulent transition [cite: 991(2314), 989(2318)], critical-tension edge tearing [cite: 1013(2401)], and weave-guided thermal shrinkage buckling [cite: 997(2341,2343)].
- **Engineering Spec**:
  - Implement per-triangle anisotropic **Aerodynamic Force Model** ($\mathbf{f}_{\text{aero}} = \frac{1}{2} \rho_{\text{air}} A \|\mathbf{v}_{\text{rel}}\| [C_D(\alpha)(\mathbf{v}_{\text{rel}}\cdot\mathbf{n})\mathbf{n} + C_L(\alpha)(\mathbf{n}\times\mathbf{v}_{\text{rel}})\times\mathbf{n}]$) with ray/BVH **lee shadowing** for multi-layer capes/skirts and spatial curl-noise turbulence fields.
  - Implement **Fracture / Seam-Pop / Fabric Tearing**: evaluate principal Cauchy stress and seam-thread tension per substep; split mesh edges/seams dynamically when exceeding user-configured tensile rupture limits (`N/m`), updating topology and color batches incrementally.

### Pillar 6 — Commercial Studio Pipeline Standards (`OpenUSD` + `Alembic` + Render/Sim Decoupling)
- **Inspiration & Grounding**: Lightchaser `600+`-shot / `1,000+`-task GPU cloth pipeline [cite: 1014(2406)], UE Chaos Cloth USD warp/weft misalignment & render-vs-sim mesh coupling failure analysis [cite: 49(2170)], GPU isogeometric subdivision cloth [cite: 1003(2365)], and Adaptive Yarn Cards [cite: 951(2157,2350)].
- **Engineering Spec**:
  - **Canonical `MRelayClothAPI` OpenUSD Schema (`.usda`/`.usdc`) & Alembic (`.abc`) Exporter/Importer**: serialize rest 2D UV patterns, 3D deformed time-samples, seam metadata, exact SI warp/weft/bias/bend parameters (zero implicit unit conversion or solver-config drift), and per-vertex strain/stress/contact-impulse diagnostic primvars for Maya, Houdini Solaris, Unreal Engine, and Blender.
  - **Explicit Sim-Mesh vs. Render-Mesh Decoupling**: simulate on an optimal Ruppert/quad-aligned physics mesh (`5k–40k` tris) and bind a high-resolution Catmull-Clark subdivision surface or Adaptive Yarn-Card proxy with barycentric/normal-frame transfer + wrinkle-normal maps for film rendering.
  - **Commercial Engineering Hygiene Standards**:
    - SemVer C ABI stability (`garment_abi_version()` + feature-flag negotiation, zero UB under Miri/ASan/UBSan).
    - Deterministic bit-reproducible simulation mode across thread counts and farm nodes (canonical Morton-ordered reductions).
    - Structured OpenTelemetry/JSON per-frame performance & health telemetry (`substep_ms`, `contact_pairs`, `max_penetration_mm`, `energy_drift_pct`, `untangle_contours`, `peak_vram_mb`).
    - Automated **Commercial Benchmark Suite** (5 canonical studio torture tests: 1. 200-layer stack drop; 2. 100k-tri tailored 3-piece suit on high-speed martial-arts mocap; 3. 15 m/s gusting cape with lee shadowing; 4. tight athletic garment on coupled soft-flesh torso; 5. 20-fabric virtual Cusick Drape & cantilever validation).

---

## 4. Quantitative Commercial-SOTA Acceptance Gates (`v0.4.0` Definition of Done)

| Gate ID | Commercial Benchmark | Hard Pass Criterion |
|:---|:---|:---|
| **G1 (Multi-Layer Density)** | 50–200 layered cloth stack + 3-layer tailored jacket/shirt/vest on dynamic mocap | `0` unresolved interpenetrations, `0` layer inversions, `0` contact buffer overflows, `< 15 ms/step` on RTX-class GPU (`Planar-DAT`) [cite: 1022(2432,2433)] |
| **G2 (Untangling Recovery)** | Deliberate `25 mm` limb teleportation & bad initial multi-layer overlap | `≥ 99.5%` intersection contour length resolved within `≤ 10` frames without mesh explosion (`GIA`/`ICM`) [cite: 550(2411), 1017(2413)] |
| **G3 (Global Stiff Convergence)** | `50k`-vertex `10 MPa` cotton/denim drape (`1/60 s` step) | `≤ 1.0%` overstretch, `0` membrane locking artifacts, `< 1e-2 N` equilibrium residual in `≤ 15` condensed outer sweeps [cite: 581(2351), 1019(2421)] |
| **G4 (Physical Fabric Accuracy)** | Virtual Cusick Drape & cantilever bend across 10 real measured fabrics | Drape coefficient error **`≤ 10%`** (beating the `15%` empirical acceptability bound) [cite: 1007(2380)] |
| **G5 (Studio Interchange Fidelity)** | Roundtrip `IR v2 -> OpenUSD (MRelayClothAPI) -> IR v2` + Alembic `.abc` 240-frame cache | `0` missing warp/weft/seam fields, bit-exact topology & `< 1e-6 m` vertex fidelity, decoupled sim/render binding [cite: 49(2170)] |
| **G6 (Determinism & ABI Safety)** | 1T vs. 8T CPU & CPU vs. CUDA parity + ASan/UBSan FFI fuzzing | `0` memory-safety errors, `0` NaNs/Infs, deterministic replay hash match on CPU, `< 1e-4 m` CPU↔GPU RMSD |

---

## 5. Phased Execution Plan (Ready for Parallel SubAgent Dispatch)

- **Milestone `v0.4.0-alpha` (Physics & Contact SOTA)**: `Planar-DAT` directional contact truncation + `GIA`/`ICM` multi-layer untangler + 2-level Schur Coordinate Condensation + aerodynamic drag/lift/lee fields + adaptive contact pool.
- **Milestone `v0.4.0-beta` (Multiphysics & Real Material SOTA)**: Declarative `SimStageGraph` scheduler + 1D Cosserat rods (straps/drawstrings) + coupled soft-tissue skin-sliding collider + `HYLC` tabulated nonlinear fabric backend + virtual Cusick Drape & adjoint frequency-loss calibration harness.
- **Milestone `v0.4.0-rc1` (Commercial Studio Interchange & GPU Farm Parity)**: Native Rust OpenUSD (`.usda`/`.usdc`) + Alembic (`.abc`) streaming writer/reader + decoupled Catmull-Clark/yarn-card render proxy binding + full NVIDIA GPU parity suite & 5-test studio torture benchmark.

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] C. Giles, E. Diaz, and C. Yuksel, [**Augmented Vertex Block Descent**](https://doi.org/10.1145/3731195), *ACM Transactions on Graphics*, 2025. 10.1145/3731195

[2] T. Trusty, [**Coordinate Condensation: Subspace-Accelerated Coordinate Descent for Physics-Based Simulation**](https://openalex.org/W7092114753), *arXiv*, 2025.

[3] K. Huang, X. Lu, H. Lin, T. Komura, and M. Li, [**StiffGIPC: Advancing GPU IPC for stiff affine-deformable simulation**](https://arxiv.org/abs/2411.06224), *arxiv.org*, 2024. 10.1145/3735126

[4] J. Zheng, Z. Luo, and M. Li, [**Robust and Efficient Penetration-Free Elastodynamics without Barriers**](https://doi.org/10.1145/3811035), *ACM Transactions on Graphics*, 2026. 10.1145/3811035

[5] G. Gomez-Nogales, Z. Chen, R. Martin, E. Garces, and D. M. Kaufman, [**Unlocking Thickness Modeling for Codimensional Contact Simulation**](https://doi.org/10.48550/arxiv.2510.10256), *arXiv*, 2025. 10.48550/arxiv.2510.10256

[6] Z. Liao, S. Wang, and T. Komura, [**SENC: Handling Self-collision in Neural Cloth Simulation**](https://arxiv.org/abs/2407.12479), *arxiv.org*, 2024. 10.48550/arxiv.2407.12479

[7] X. Gong, A. D. Parakkat, and D. Rohmer, [**Collision Free Simplification for 2D Multi-Layered Shapes**](https://doi.org/10.2312/imet.20231260), *HAL*, 2023. 10.2312/imet.20231260

[8] A. H. Chen, J. Hsu, Y. Ayman, and M. Macklin, [**Divide and Truncate: A Penetration and Inversion Free Framework for Coupled Multi-physics Systems**](https://openalex.org/W7155246828), *ACM SIGGRAPH Conference (SIGGRAPH)*, 2026.

[9] J. Ye and J. Zhao, [**The Intersection Contour Minimization Method for Untangling Oriented Deformable Surfaces**](https://doi.org/10.2312/sca/sca12/311-316), *Computer animation and simulation*, 2012. 10.2312/sca/sca12/311-316

[10] A. Grigorev, G. Becherini, M. J. Black, O. Hilliges, and B. Thomaszewski, [**ContourCraft: Learning to Resolve Intersections in Neural Multi-Garment Simulations**](https://doi.org/10.48550/arxiv.2405.09522), *ACM SIGGRAPH Conference (SIGGRAPH)*, 2024. 10.48550/arxiv.2405.09522

[11] S. Lesser et al., [**Loki: a unified multiphysics simulation framework for production**](https://doi.org/10.1145/3528223.3530058), *ACM Transactions on Graphics*, 2022. 10.1145/3528223.3530058

[12] V. Modi, L. Fulton, A. Jacobson, S. Sueda, and D. I. W. Levin, [**EMU: Efficient Muscle Simulation in Deformation Space**](https://doi.org/10.1111/cgf.14185), *Computer Graphics Forum*, 2020. 10.1111/cgf.14185

[13] M. Li, D. M. Kaufman, and C. Jiang, [**Codimensional Incremental Potential Contact**](https://arxiv.org/abs/2012.04457), *arxiv.org*, 2020. 10.1145/3450626.3459767

[14] C. Yu, X. Li, L. Lan, Y. Yang, and C. Jiang, [**XPBI: Position-Based Dynamics with Smoothing Kernels Handles Continuum Inelasticity**](https://doi.org/10.1145/3680528.3687577), *SIGGRAPH Asia Conference Papers*, 2024. 10.1145/3680528.3687577

[15] E. Larionov, M.-L. Eckert, K. Wolff, and T. Stuyck, [**Unphased Wrinkles: Estimating cloth elasticity parameters using a frequency-based loss**](https://doi.org/10.48550/arxiv.2212.08790), *arXiv*, 2022. 10.48550/arxiv.2212.08790

[16] J. X. Zhang, G. W.-C. Lin, L. Bode, H.-Y. Chen, T. Stuyck, and E. Larionov, [**Estimating Cloth Elasticity Parameters From Homogenized Yarn-Level Models**](https://doi.org/10.1145/3677388.3696340), *Motion in Games*, 2024. 10.1145/3677388.3696340

[17] M. Chaudhary, C. Pokhariya, and R. Narain, [**Towards Generalized Position-Based Dynamics**](https://doi.org/10.48550/arxiv.2511.23131), *arXiv*, 2025. 10.48550/arxiv.2511.23131

[18] G. Sperl, R. Narain, and C. Wojtan, [**Homogenized yarn-level cloth**](https://doi.org/10.1145/3386569.3392412), *ACM Transactions on Graphics*, 2020. 10.1145/3386569.3392412

[19] H. Wang, J. F. O’Brien, and R. Ramamoorthi, [**Data-driven elastic models for cloth: modeling and measurement**](https://doi.org/10.1145/2010324.1964966), *ACM Transactions on Graphics*, 2011. 10.1145/2010324.1964966

[20] Y.-F. Tu, M.-Y. Kwan, and K. Yick, [**A Systematic Review of AI-Driven Prediction of Fabric Properties and Handfeel**](https://doi.org/10.3390/ma17205009), *Materials*, 2024. 10.3390/ma17205009

[21] M. M. Naglić, S. Petrak, and A. Tomljenović, [**Analysis of Woven Fabric Mechanical Properties in the Context of Sustainable Clothing Development Process**](https://doi.org/10.3390/polym17152013), *Polymers*, 2025. 10.3390/polym17152013

[22] C. N. Ngoc and S. Boivin, [**Nonlinear Cloth Simulation**](https://inria.hal.science/inria-00071484), *HAL*, 2004.

[23] T. Stuyck and H.-Y. Chen, [**DiffXPBD: Differentiable Position-Based Simulation of Compliant Constraint Dynamics**](https://doi.org/10.1145/3606923), *Proceedings of the ACM on Computer Graphics and Interactive Techniques*, 2023. 10.1145/3606923

[24] M. Keckeisen, S. Kimmerle, B. Thomaszewski, and M. Wacker, [**Modelling Effects of Wind Fields in Cloth Animations**](http://hdl.handle.net/11025/1737), *Digital Library (University of West Bohemia)*, 2004.

[25] H. Moria, H. Chowdhury, F. Aldawi, and F. Alam, [**A Cylindrical Methodology for the Study of Fabric Aerodynamics**](https://doi.org/10.1016/j.proeng.2013.03.121), *Procedia Engineering*, 2013. 10.1016/j.proeng.2013.03.121

[26] K. Hata, A. Shionoya, H. Moria, H. Chowdhury, and F. Alam, [**Evaluation of Aerodynamic Drag Utilizing a Viscoelastic Model**](https://doi.org/10.1016/j.proeng.2013.07.021), *Procedia Engineering*, 2013. 10.1016/j.proeng.2013.07.021

[27] H. Han, M. Sun, S. Zhang, D. Liu, and T. Liu, [**GPU Cloth Simulation Pipeline in Lightchaser Animation Studio**](https://doi.org/10.1145/3478512.3488616), *SIGGRAPH Asia Technical Communications*, 2021. 10.1145/3478512.3488616

[28] B. Li and B. C. Lee, [**Optimizing Real-Time Multi-layer Garment Simulation in UE Chaos Cloth**](https://doi.org/10.47116/apjcri.2025.06.30), *Asia-pacific Journal of Convergent Research Interchange*, 2025. 10.47116/apjcri.2025.06.30

[29] J.-H. Kim, [**Adaptive Yarn Cards: Geometry-Aware Curved Texture Proxies for Efficient Rendering of Dynamic Woven Cloth**](https://doi.org/10.21203/rs.3.rs-10993574/v1), *Research Square*, 2026. 10.21203/rs.3.rs-10993574/v1

[30] R. C. D. Campos, [**GPU-accelerated isogeometric cloth simulation with watertight surfaces**](https://doi.org/10.11606/t.55.2026.tde-25062026-151227), *Digital Library of Theses and Dissertations (Universidade de São Paulo)*, 2026. 10.11606/t.55.2026.tde-25062026-151227

[31] D. Guo, M. Li, Y. Yang, G. Wang, and S. Li, [**Barrier-Augmented Lagrangian for GPU-based Elastodynamic Contact**](https://doi.org/10.48550/arxiv.2407.00046), *ACM Transactions on Graphics*, 2024. 10.48550/arxiv.2407.00046

[32] S. Seligardi, P. Musoni, E. Iotti, G. Contesso, and A. D. Palù, [**Physics-Based 3D Simulation for Synthetic Data Generation and Failure Analysis in Packaging Stability Assessment**](https://openalex.org/W4414562262), *Lecture Notes in Computer Science*, 2025.

[33] J. Kim, [**Pattern-guided thermal buckling and shrinkage simulation for yarn-level woven cloth**](https://doi.org/10.1038/s41598-026-71779-6), *Scientific Reports*, 2026. 10.1038/s41598-026-71779-6

[34] O. Rémillard, [**Embedded thin shells for wrinkle simulation**](https://hdl.handle.net/20.500.14905/135973), *eScholarship@McGill (McGill)*, 2013.

[35] M. Ly, F. Bertails‐Descoubes, and D. Rohmer, [**Unilaterally Incompressible Skinning**](https://inria.hal.science/hal-01512412), *HAL*, 2017.

[36] M. Korosteleva et al., [**GarmentCodeData (v2): A Dataset of 3D Made-to-Measure Garments With Sewing Patterns**](https://doi.org/10.3929/ethz-b-000690432), *Repository for Publications and Research Data (ETH Zurich)*, 2024. 10.3929/ethz-b-000690432

[37] B. Rong et al., [**Gaussian Garments: Reconstructing Simulation-Ready Clothing with Photorealistic Appearance from Multi-View Video**](https://doi.org/10.1109/3dv66043.2025.00102), *International Conference on 3D Vision (3DV)*, 2025. 10.1109/3dv66043.2025.00102
