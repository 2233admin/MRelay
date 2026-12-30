# SPDX-License-Identifier: GPL-3.0-only
"""CI-enforced numerical regression contract and anti-tamper guard for mrelay.fitting.

PROTECTED FILE: Do not weaken assertions, skip tests, or overwrite fitting_golden.json without
explicit review from @2233admin (see .github/CODEOWNERS and CLAUDE.md).
"""

from __future__ import annotations

import ast
import hashlib
import heapq
import itertools
import json
import re
from pathlib import Path

import numpy as np

from mrelay import fitting
from mrelay.character import head, plate, trace
from mrelay.fitting import topology, turnaround
from mrelay.lookdev import picture_camera

ROOT = Path(__file__).resolve().parents[2]
FITTING_DIR = ROOT / "src" / "mrelay" / "fitting"
GOLDEN_PATH = Path(__file__).resolve().parent / "fitting_golden.json"

HOOK_RE = re.compile(
    r"^[ \t]*# PROTECTED-FITTING-HOOK: BEGIN ([A-Za-z0-9_]+)\n(.*?)^[ \t]*# PROTECTED-FITTING-HOOK: END \1$",
    re.MULTILINE | re.DOTALL,
)


BANNED_FITTING_IMPORTS = {
    "bpy",
    "bmesh",
    "mathutils",
    "gpu",
    "scipy",
    "subprocess",
    "urllib",
    "requests",
    "socket",
    "http",
    "importlib",
    "pickle",
    "ctypes",
}

REQUIRED_EXPORTS = {
    "astar_grid_path",
    "audit_mesh_topology",
    "audit_turnaround_epipolar",
    "drape_psor",
    "fit_sphere_gn",
    "fix_winding_bfs",
    "huber_weights",
    "levenberg_marquardt",
    "multistart_lm",
    "plan_discrete_topology_repair",
    "reconcile_turnaround_irls",
    "relax_mesh_weighted",
    "repair_mirror_symmetry_x",
    "solve_rbf_weights",
    "taubin_smooth_polyline",
}


def _norm_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _make_cam(place, to, lens_mm=32.0, sensor_mm=36.0, shift=(0.03, -0.06), width=960, height=540):
    eye = np.array(place, dtype=float)
    ahead = np.array(to, dtype=float) - eye
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    turn = np.stack([right, down, ahead], axis=1)
    return eye, turn, lens_mm / sensor_mm, np.array(shift, dtype=float), width, height


def _unproject_z0(pts: np.ndarray, sol: dict, width: int, height: int) -> np.ndarray:
    eye = np.array(sol["place"], dtype=float)
    turn = np.array(sol["turn"], dtype=float)
    lens = float(sol["lens"]) * width
    sh = sol["shift"]
    over = (pts[:, 0] - width * (0.5 - sh[0])) / lens
    down = (pts[:, 1] - height / 2 - width * sh[1]) / lens
    ray = np.stack([over, down, np.ones(len(pts))], axis=1) @ turn.T
    return (eye + ray * (-eye[2] / ray[:, 2])[:, None])[:, :2]


def test_camera_box_clean_and_outlier_resilience():
    eye, turn, lens, shift, width, height = _make_cam((-1.4, -2.4, 1.9), (0, 0, 0.1))
    x, y, z = 0.5, 0.85, 0.24
    corners = np.array(
        [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z), (-x, -y, 0), (x, -y, 0), (-x, y, 0), (x, y, 0)],
        dtype=float,
    )
    pts, _ = picture_camera.project(corners, eye, turn, lens, shift, width, height)

    clean = picture_camera.solve("box", pts[:7], width, height)
    assert clean["off"] < 0.6
    assert abs(clean["shape"]["depth"] - 1.7) / 1.7 < 0.01
    assert abs(clean["shape"]["height"] - 0.24) / 0.24 < 0.01

    noisy = pts.copy()
    noisy[6] += np.array([28.0, -22.0])
    robust = picture_camera.solve("box", noisy, width, height)
    d_s, h_s = robust["shape"]["depth"] / 2, robust["shape"]["height"]
    flat = np.array([(-0.5, -d_s), (0.5, -d_s), (0.5, d_s), (-0.5, d_s)])
    box_s = np.concatenate([np.c_[flat, np.full(4, h_s)], np.c_[flat[[0, 1, 3, 2]], np.zeros(4)]])
    proj, _ = picture_camera.project(
        box_s,
        np.array(robust["place"]),
        np.array(robust["turn"]),
        robust["lens"],
        np.array(robust["shift"]),
        width,
        height,
    )
    inliers = [0, 1, 2, 3, 4, 5, 7]
    inlier_max = float(np.linalg.norm(proj[inliers] - pts[inliers], axis=1).max())
    assert inlier_max < 1.5, f"Outlier box regression: inlier_max={inlier_max:.3f} px"
    assert abs(robust["shape"]["depth"] - 1.7) / 1.7 < 0.02


def test_camera_circle_clean_and_outlier_resilience():
    eye, turn, lens, shift, width, height = _make_cam((1.5, -2.6, 1.8), (0, 0, 0))
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    rim_3d = np.array([(np.cos(a), np.sin(a), 0.0) for a in angles])
    rim_pts, _ = picture_camera.project(rim_3d, eye, turn, lens, shift, width, height)
    across_pts, _ = picture_camera.project(
        np.array([(-0.8, 0, 0), (0.8, 0, 0)]), eye, turn, lens, shift, width, height
    )
    center_pts, _ = picture_camera.project(np.array([(0, 0, 0)]), eye, turn, lens, shift, width, height)
    mark_pt, _ = picture_camera.project(np.array([(0.5, 0.25, 0)]), eye, turn, lens, shift, width, height)

    clean = picture_camera.solve("circle", rim_pts, width, height, across=across_pts, center=center_pts)
    assert clean["off"] < 0.1
    assert float(np.linalg.norm(_unproject_z0(mark_pt, clean, width, height)[0] - [0.5, 0.25])) < 0.005

    noisy = rim_pts.copy()
    noisy[2] += np.array([22.0, -14.0])
    noisy[8] += np.array([-18.0, 20.0])
    robust = picture_camera.solve("circle", noisy, width, height, across=across_pts, center=center_pts)
    mark_err = float(np.linalg.norm(_unproject_z0(mark_pt, robust, width, height)[0] - [0.5, 0.25]))
    assert mark_err < 0.005, f"Outlier circle regression: mark_err={mark_err:.5f}"
    inliers = [i for i in range(12) if i not in (2, 8)]
    g = _unproject_z0(rim_pts[inliers], robust, width, height)
    rim_u = g / np.linalg.norm(g, axis=1)[:, None]
    proj, _ = picture_camera.project(
        np.c_[rim_u, np.zeros(len(inliers))],
        np.array(robust["place"]),
        np.array(robust["turn"]),
        robust["lens"],
        np.array(robust["shift"]),
        width,
        height,
    )
    inlier_max = float(np.linalg.norm(proj - rim_pts[inliers], axis=1).max())
    assert inlier_max < 1.5, f"Outlier circle regression: inlier_max={inlier_max:.3f} px"


def test_plate_drape_psor_non_penetration_and_convergence():
    top, low = [[0, 0.2], [1, 0.2]], [[0, 0], [1, 0]]
    flick = {"side": "top", "left": [[0.4, 0.2]], "right": [[0.5, 0.2]], "tip": [0.6, 0.4]}
    wing = {"side": "low", "left": [[0.8, 0]], "right": [[0.98, 0]], "tip": [0.8, -0.3], "cuts": 4}
    pts, quads, *_, pins = plate.net(top, low, [flick, wing], columns=24, rows=5)
    surf = 0.35 * np.exp(-(((pts[:, 0] - 0.45) / 0.09) ** 2)) - 0.08 * np.sin(np.pi * pts[:, 0])
    surf[pts[:, 1] > 0.32] = np.nan
    y = plate.drape(quads, surf, 0.01, pins, passes=300, points=pts)
    known = ~np.isnan(surf)
    assert np.isfinite(y).all()
    assert float(np.max(y[known] - (surf[known] - 0.01))) <= 1e-12


def test_head_rbf_singular_guard_sphere_and_relax():
    theta = np.linspace(0.25, np.pi - 0.25, 6)
    phi = np.linspace(-np.pi / 2, np.pi / 2, 6)
    lpts = np.array(
        [
            head.CENTRE
            + np.array([0.10 * np.sin(t) * np.sin(p), -0.11 * np.sin(t) * np.cos(p), 0.12 * np.cos(t)])
            for t in theta
            for p in phi
            if np.sin(t) * np.sin(p) >= 0
        ]
    )
    lpts_dup = np.vstack([lpts, lpts[0], lpts[0], head.CENTRE + np.array([2e-6, -0.11, 0.0])])
    surf = head.Surface(lpts_dup, ease=0.0)
    proj = surf(lpts)
    assert np.isfinite(proj).all()
    rms = float(np.sqrt(np.mean(np.sum((proj - lpts) ** 2, axis=1))))
    assert rms < 1e-9, f"Singular RBF regression: rms={rms}"

    true_c = np.array([0.042, -0.065, 0.015])
    true_r = 0.022
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    lx = true_c[0] + 0.014 * np.cos(ang)
    lz = true_c[2] + 0.008 * np.sin(ang)
    ly = true_c[1] - np.sqrt(true_r**2 - (lx - true_c[0]) ** 2 - (lz - true_c[2]) ** 2)
    c_est = head._sphere(np.stack([lx, ly, lz], axis=1), true_r)
    assert float(np.linalg.norm(c_est - true_c)) < 1e-10

    anime = next(ROOT.glob("src/mrelay/**/anime.json"))
    numbers = json.loads(anime.read_text(encoding="utf-8"))
    p_head, _, parts = head.build(numbers)
    assert np.isfinite(p_head).all()
    ball = head._sphere(p_head[parts["lid"]] + [0, 0.035, 0], numbers["features"]["ball"])
    assert float(np.linalg.norm(p_head[parts["lid"]] - ball, axis=1).min()) > numbers["features"]["ball"]


def test_trace_astar_exact_equivalence_and_corner_preservation():
    yy, xx = np.mgrid[:90, :90]
    x_ref = np.linspace(10, 80, 150)
    y_ref = 15 + 60 * ((x_ref - 10) / 70) + 12 * np.sin(np.pi * (x_ref - 10) / 70)
    d2 = np.min((yy[..., None] - y_ref) ** 2 + (xx[..., None] - x_ref) ** 2, axis=-1)
    strength = np.exp(-d2 / (2 * 2.0**2))
    start, goal = (15, 10), (75, 80)

    p_astar = trace.path(strength, start, goal, corridor=15)
    # Reference exact Dijkstra on identical cost grid
    cost = 0.03 + (1.0 - strength) ** 3
    best = np.full(cost.shape, np.inf)
    best[start] = 0.0
    q = [(0.0, start)]
    while q:
        d, at = heapq.heappop(q)
        if at == goal:
            break
        if d > best[at]:
            continue
        for dy, dx, step_len in trace.STEP:
            ny, nx = at[0] + dy, at[1] + dx
            if 0 <= ny < 90 and 0 <= nx < 90:
                nd = d + cost[ny, nx] * step_len
                if nd < best[ny, nx]:
                    best[ny, nx] = nd
                    heapq.heappush(q, (nd, (ny, nx)))

    astar_cost = sum(
        cost[b] * float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in itertools.pairwise(p_astar)
    )
    assert abs(astar_cost - float(best[goal])) < 1e-10

    # Corner-preserving snap
    scale = 4
    yy_s, xx_s = np.mgrid[: 40 * scale, : 40 * scale]
    xs_hi = (xx_s + 0.5) / scale - 0.5
    ys_hi = (yy_s + 0.5) / scale - 0.5
    t = np.linspace(0, 1, 150)
    v_pts = np.vstack([np.c_[6 + 14 * t, 32 - 24 * t], np.c_[20 + 14 * t, 8 + 24 * t]])
    str_v = np.exp(
        -np.min((xs_hi[..., None] - v_pts[:, 0]) ** 2 + (ys_hi[..., None] - v_pts[:, 1]) ** 2, axis=-1) / 0.98
    )
    snapped, on_ink = trace.snap(str_v, [(6, 32), (20, 8), (34, 32)], scale, preserve_corners=True)
    tip_err = float(np.min(np.linalg.norm(snapped - np.array([20.0, 8.0]), axis=1)))
    assert on_ink >= 0.95 and tip_err < 0.35


def test_turnaround_epipolar_audit_and_irls_reconciliation():
    z = np.linspace(0.0, 1.0, 120)
    rx = 0.20 + 0.08 * np.sin(np.pi * z)
    ry = 0.16 + 0.06 * np.sin(np.pi * z)
    front = np.vstack([np.c_[-rx, z], np.c_[rx, z]])
    z_side = 1.08 * z + 0.05
    side = np.vstack([np.c_[-ry, z_side], np.c_[ry, z_side]])
    side[[8, 32, 140, 190], 1] += np.array([0.14, -0.12, 0.15, -0.13])

    aud = turnaround.audit_turnaround_epipolar(front, side)
    assert not aud["consistent"] and aud["max_abs_dz"] > 0.05
    rec = turnaround.reconcile_turnaround_irls(front, side, front_weight=3.0, side_weight=1.0)
    assert rec["post_max_abs_dz"] < 0.015
    assert abs(rec["side_scale_z"] - (1.0 / 1.08)) < 0.005


def test_topology_mcts_zero_drift_and_triple_defect_repair():
    v_cube = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=float,
    )
    f_cube = np.array(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [1, 2, 6, 5],
            [3, 0, 4, 7],
        ],
        dtype=int,
    )
    valid = topology.plan_discrete_topology_repair(v_cube, f_cube, enforce_symmetry=True)
    assert valid["actions"] == ["noop"] and valid["drift"] == 0.0

    v_bad = v_cube.copy()
    v_bad[1, 0] += 0.03
    f_bad = f_cube.copy()
    f_bad[0] = f_bad[0][::-1]
    f_bad[2] = f_bad[2][::-1]
    f_bad = np.vstack([f_bad, f_bad[1]])
    fixed = topology.plan_discrete_topology_repair(v_bad, f_bad, enforce_symmetry=True)
    aud = fixed["audit_after"]
    assert aud["n_inconsistent_edges"] == 0
    assert aud["n_non_manifold_edges"] == 0
    assert aud["is_watertight"] is True
    assert aud["signed_volume"] > 0.0
    assert aud["symmetry_rms_x"] < 1e-12


def test_fitting_public_api_and_pure_numpy_contract():
    assert set(fitting.__all__) >= REQUIRED_EXPORTS
    for py_file in sorted(FITTING_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in BANNED_FITTING_IMPORTS, (py_file.name, top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in BANNED_FITTING_IMPORTS, (py_file.name, top)


def test_fitting_tamper_evident_sha256_seal():
    """Fail CI immediately if any protected fitting solver, hook, or this guard was silently modified."""
    assert GOLDEN_PATH.is_file(), "Missing tests/unit/fitting_golden.json tamper seal"
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden.get("schema_version") == 1

    mismatches: list[str] = []
    for rel, expected_hash in golden["sealed_files"].items():
        actual_hash = _norm_sha256((ROOT / rel).read_text(encoding="utf-8"))
        if actual_hash != expected_hash:
            mismatches.append(f"FILE {rel}: expected {expected_hash[:12]}..., got {actual_hash[:12]}...")

    by_file: dict[str, dict[str, str]] = {}
    for hook_id, expected_hash in golden["sealed_hooks"].items():
        rel, name = hook_id.split("::", 1)
        by_file.setdefault(rel, {})[name] = expected_hash

    for rel, expected_hooks in by_file.items():
        text = (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
        found = {m.group(1): _norm_sha256(m.group(0)) for m in HOOK_RE.finditer(text)}
        for name, expected_hash in expected_hooks.items():
            if name not in found:
                mismatches.append(f"HOOK MISSING {rel}::{name}")
            elif found[name] != expected_hash:
                mismatches.append(
                    f"HOOK MODIFIED {rel}::{name}: exp {expected_hash[:12]} != got {found[name][:12]}"
                )

    assert not mismatches, (
        "PROTECTED FITTING GUARD TRIGGERED! Unauthorized change in sealed fitting solvers or guard:\n"
        + "\n".join(mismatches)
        + "\nHuman maintainer @2233admin review required before resealing via tools/reseal_fitting_guard.py."
    )
