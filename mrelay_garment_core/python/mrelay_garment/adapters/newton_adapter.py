"""NVIDIA Newton 1.9.0 / Warp VBD export adapter producing zero-copy contiguous NumPy cloth buffers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..fabrics import FabricLibrary


def export_to_newton_dict(
    spec_v2: dict[str, Any],
    pipeline_result: dict[str, Any],
) -> dict[str, Any]:
    """Export Rust pipeline output into NVIDIA Newton 1.9.0 / Warp VBD-compatible contiguous buffers.

    Returns contiguous float32/int32 arrays ready for direct `wp.from_numpy(..., dtype=...)` handoff:
    - per-vertex collision thickness, skin offset, lumped mass, and Layer Shock weights;
    - per-triangle rest 2x2 inverse metric Dm^-1 and orthotropic material tensors;
    - explicit Sliding Attach metadata and contact buffer overflow audit.
    """
    positions = np.ascontiguousarray(pipeline_result["positions_3d"], dtype=np.float32)
    triangles = np.ascontiguousarray(pipeline_result["triangles"], dtype=np.int32)
    n_verts = positions.shape[0]
    n_tris = triangles.shape[0]

    uv = np.zeros((n_verts, 2), dtype=np.float32)
    layers = np.zeros((n_verts,), dtype=np.int32)
    vertex_thickness_m = np.full((n_verts,), 0.001, dtype=np.float32)
    vertex_skin_offset_m = np.full((n_verts,), 0.002, dtype=np.float32)
    vertex_layer_shock_weight = np.ones((n_verts,), dtype=np.float32)
    vert_panel_idx = np.zeros((n_verts,), dtype=np.int32)

    fab_lib = FabricLibrary()
    custom_fabrics: dict[str, dict[str, Any]] = spec_v2.get("fabrics") or {}
    panel_spec_map: dict[str, dict[str, Any]] = {p["id"]: p for p in spec_v2.get("panels", [])}
    layer_shock = float((spec_v2.get("solver") or {}).get("layer_shock", 4.0))

    def resolve_fabric(fname: str) -> dict[str, Any]:
        if fname in custom_fabrics:
            return custom_fabrics[fname]
        try:
            return fab_lib.get(fname)
        except KeyError:
            return fab_lib.get("cotton_poplin")

    offsets: dict[str, int] = pipeline_result["panel_vertex_offsets"]
    panel_fabrics: list[dict[str, Any]] = []
    sliding_attachments: list[dict[str, Any]] = []

    for pidx, pm in enumerate(pipeline_result["panel_meshes"]):
        pid = pm["panel_id"]
        off = int(offsets[pid])
        p_uv = np.asarray(pm["uv"], dtype=np.float32)
        cnt = p_uv.shape[0]
        layer = int(pm["layer"])
        pspec = panel_spec_map.get(pid, {})
        fab = resolve_fabric(str(pspec.get("fabric", pm.get("fabric", "cotton_poplin"))))
        panel_fabrics.append(fab)

        uv[off : off + cnt] = p_uv
        layers[off : off + cnt] = layer
        vert_panel_idx[off : off + cnt] = pidx
        vertex_thickness_m[off : off + cnt] = float(fab.get("thickness_collision_mm", 1.0)) * 1e-3
        vertex_skin_offset_m[off : off + cnt] = float(fab.get("skin_offset_mm", 2.0)) * 1e-3
        vertex_layer_shock_weight[off : off + cnt] = float(layer_shock ** max(layer, 0))

        arr = pspec.get("arrange")
        if isinstance(arr, dict) and arr.get("kind") == "superimpose":
            sliding_attachments.append(
                {
                    "panel_id": pid,
                    "target_panel": arr.get("target_panel"),
                    "mode": arr.get("mode", "over"),
                    "offset_m": float(arr.get("offset_m", 0.004)),
                    "vertex_offset": off,
                    "vertex_count": cnt,
                    "normal_compliance": 1e-6,
                    "tangential_sliding": True,
                }
            )

    # Compute per-triangle rest 2x2 inverse metric Dm^-1 in UV space for Warp orthotropic StVK
    t_uv0 = uv[triangles[:, 0]]
    t_uv1 = uv[triangles[:, 1]]
    t_uv2 = uv[triangles[:, 2]]
    d1 = t_uv1 - t_uv0
    d2 = t_uv2 - t_uv0
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    safe_det = np.where(np.abs(det) > 1e-10, det, 1e-10)
    rest_area = np.abs(0.5 * det).astype(np.float32)
    dm_inv = np.empty((n_tris, 2, 2), dtype=np.float32)
    dm_inv[:, 0, 0] = d2[:, 1] / safe_det
    dm_inv[:, 0, 1] = -d2[:, 0] / safe_det
    dm_inv[:, 1, 0] = -d1[:, 1] / safe_det
    dm_inv[:, 1, 1] = d1[:, 0] / safe_det

    # Orthotropic per-triangle stiffness tensor & lumped vertex mass
    tri_orthotropic_params = np.zeros((n_tris, 6), dtype=np.float32)
    vertex_mass_kg = np.zeros((n_verts,), dtype=np.float32)
    if n_tris > 0 and panel_fabrics:
        tri_pidx = vert_panel_idx[triangles[:, 0]]
        for pidx, fab in enumerate(panel_fabrics):
            mask = tri_pidx == pidx
            if not np.any(mask):
                continue
            tri_orthotropic_params[mask, 0] = float(fab.get("stretch_warp", 1200.0))
            tri_orthotropic_params[mask, 1] = float(fab.get("stretch_weft", 1000.0))
            tri_orthotropic_params[mask, 2] = float(fab.get("shear", 250.0))
            tri_orthotropic_params[mask, 3] = float(fab.get("bend_warp", 0.02))
            tri_orthotropic_params[mask, 4] = float(fab.get("bend_weft", 0.02))
            tri_orthotropic_params[mask, 5] = math.radians(float(fab.get("grain_deg", 0.0)))
            gsm_kg_m2 = float(fab.get("density_gsm", 160.0)) * 1e-3
            tri_masses = (rest_area[mask] * gsm_kg_m2 / 3.0).astype(np.float32)
            t_sub = triangles[mask]
            np.add.at(vertex_mass_kg, t_sub[:, 0], tri_masses)
            np.add.at(vertex_mass_kg, t_sub[:, 1], tri_masses)
            np.add.at(vertex_mass_kg, t_sub[:, 2], tri_masses)
    vertex_mass_kg = np.maximum(vertex_mass_kg, 1e-6).astype(np.float32)

    diag = dict(pipeline_result["diagnostics"])
    overflow = int(diag.get("contact_overflow_count", 0))
    contact_overflow_audit = {
        "overflow_count": overflow,
        "passed": overflow == 0,
        "recommended_max_contacts_per_vert": 16 if overflow == 0 else max(32, 16 + overflow * 2),
    }

    return {
        "schema": "nvidia_newton_cloth_handoff_v2",
        "newton_target_version": "1.9.0-vbd",
        "garment_name": spec_v2.get("name", "unnamed"),
        "positions": positions,  # (V, 3) float32
        "uv": uv,  # (V, 2) float32
        "layers": layers,  # (V,) int32
        "triangles": triangles,  # (T, 3) int32
        "rest_area": rest_area,  # (T,) float32
        "dm_inv": np.ascontiguousarray(dm_inv, dtype=np.float32),  # (T, 2, 2) float32
        "vertex_thickness_m": vertex_thickness_m,  # (V,) float32
        "vertex_skin_offset_m": vertex_skin_offset_m,  # (V,) float32
        "vertex_mass_kg": vertex_mass_kg,  # (V,) float32
        "vertex_layer_shock_weight": vertex_layer_shock_weight,  # (V,) float32
        "tri_orthotropic_params": np.ascontiguousarray(tri_orthotropic_params, dtype=np.float32),  # (T, 6) float32
        "sliding_attachments": sliding_attachments,
        "contact_overflow_audit": contact_overflow_audit,
        "trims_count": len(spec_v2.get("trims") or []),
        "pressure_zones_count": len(spec_v2.get("pressure_zones") or []),
        "panel_vertex_offsets": dict(offsets),
        "diagnostics": diag,
    }
