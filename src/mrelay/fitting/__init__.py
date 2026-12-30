# SPDX-License-Identifier: GPL-3.0-only
"""Pure-NumPy numerical fitting, turnaround reconciliation, and topology repair solvers.

Zero bpy, zero scipy, zero network/subprocess dependencies. Protected by tests/unit/test_fitting_guard.py.
"""

from __future__ import annotations

from .robust_lm import huber_weights, levenberg_marquardt, multistart_lm
from .surface_opt import (
    astar_grid_path,
    drape_psor,
    fit_sphere_gn,
    relax_mesh_weighted,
    solve_rbf_weights,
    taubin_smooth_polyline,
)
from .topology import (
    audit_mesh_topology,
    fix_winding_bfs,
    plan_discrete_topology_repair,
    repair_mirror_symmetry_x,
)
from .turnaround import audit_turnaround_epipolar, reconcile_turnaround_irls

__all__ = [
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
]
