"""ZOZO anthropometric adapter -> BodyMeasurements & ZOZO `ppf-contact-solver` scene export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..blocks import BodyMeasurements
from ..fabrics import FabricLibrary


def _to_meters(val: float, unit: str) -> float:
    if unit == "m":
        return float(val)
    if unit == "cm":
        return float(val) * 0.01
    if unit == "mm":
        return float(val) * 0.001
    raise ValueError(f"Unsupported unit '{unit}'. Expected 'm', 'cm', or 'mm'.")


def zozo_dict_to_measurements(
    record: dict[str, Any],
    unit: str = "cm",
) -> BodyMeasurements:
    """Convert a ZOZO / anthropometric JSON record into standard meter-unit BodyMeasurements."""

    def pick(keys: tuple[str, ...], default_m: float) -> float:
        for k in keys:
            if k in record and record[k] is not None:
                return _to_meters(float(record[k]), unit)
        return default_m

    return BodyMeasurements(
        bust=pick(("chest", "bust", "chest_girth"), 0.88),
        waist=pick(("waist", "waist_girth"), 0.68),
        hip=pick(("hip", "hip_girth"), 0.94),
        shoulder_width=pick(("shoulder_width", "shoulder"), 0.40),
        back_length=pick(("back_length", "cb_length"), 0.40),
        front_length=pick(("front_length", "cf_length"), 0.42),
        waist_height=pick(("waist_height",), 1.03),
        hip_depth=pick(("hip_depth",), 0.20),
        crotch_depth=pick(("crotch_depth", "rise"), 0.27),
        inseam=pick(("inseam", "inside_leg"), 0.76),
        arm_length=pick(("arm_length", "sleeve_length"), 0.56),
        upper_arm=pick(("upper_arm", "bicep"), 0.28),
        elbow=pick(("elbow",), 0.25),
        wrist=pick(("wrist",), 0.16),
        neck=pick(("neck", "neck_girth"), 0.36),
        head=pick(("head", "head_girth"), 0.55),
        height=pick(("height", "stature"), 1.68),
    )


def export_to_zozo_ppf_config(
    spec_v2: dict[str, Any],
    pipeline_result: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Export garment mesh & material parameters for ZOZO `ppf-contact-solver` (cubic barrier + strain limit).

    Optionally writes `zozo_ppf_scene.json` and `garment_draped.obj` into `output_dir`.
    """
    positions = np.asarray(pipeline_result["positions_3d"], dtype=np.float32)
    triangles = np.asarray(pipeline_result["triangles"], dtype=np.int32)
    fab_lib = FabricLibrary()
    custom_fabrics: dict[str, dict[str, Any]] = spec_v2.get("fabrics") or {}
    panel_spec_map: dict[str, dict[str, Any]] = {p["id"]: p for p in spec_v2.get("panels", [])}

    per_panel_materials: list[dict[str, Any]] = []
    thicknesses_m: list[float] = []
    strain_limits: list[float] = []

    for pm in pipeline_result["panel_meshes"]:
        pid = pm["panel_id"]
        pspec = panel_spec_map.get(pid, {})
        fname = str(pspec.get("fabric", pm.get("fabric", "cotton_poplin")))
        if fname in custom_fabrics:
            fab = custom_fabrics[fname]
        else:
            try:
                fab = fab_lib.get(fname)
            except KeyError:
                fab = fab_lib.get("cotton_poplin")

        thick_m = float(fab.get("thickness_collision_mm", 1.0)) * 1e-3
        eps_lim = float(min(fab.get("strain_limit_warp", 0.08), fab.get("strain_limit_weft", 0.08)))
        thicknesses_m.append(thick_m)
        strain_limits.append(eps_lim)
        per_panel_materials.append(
            {
                "panel_id": pid,
                "layer": int(pm["layer"]),
                "fabric": fname,
                "density_kg_m2": round(float(fab.get("density_gsm", 160.0)) * 1e-3, 5),
                "shell_thickness_m": round(thick_m, 6),
                "young_modulus_pa": round(float(fab.get("stretch_warp", 1200.0)) / max(thick_m, 1e-4), 2),
                "bend_stiffness_nm": float(fab.get("bend_warp", 0.02)),
                "strain_limit_eps": eps_lim,
                "friction": float(fab.get("friction_dynamic", 0.25)),
            }
        )

    config: dict[str, Any] = {
        "schema": "zozo_ppf_contact_config_v1",
        "solver_backend": "ppf-contact-solver",
        "garment_name": spec_v2.get("name", "unnamed"),
        "vertex_count": int(positions.shape[0]),
        "triangle_count": int(triangles.shape[0]),
        "contact": {
            "barrier_type": "cubic_log_barrier",
            "contact_offset_m": round(float(np.median(thicknesses_m)) if thicknesses_m else 0.001, 6),
            "contact_ghat_m": round(float(np.max(thicknesses_m)) * 1.5 if thicknesses_m else 0.0015, 6),
            "strain_limit_eps": round(float(np.min(strain_limits)) if strain_limits else 0.08, 4),
            "ccd_enabled": True,
        },
        "time_integration": {
            "dt_s": 1.0 / 60.0,
            "substeps": int((spec_v2.get("solver") or {}).get("substeps", 4)),
            "gravity": [0.0, -9.81, 0.0],
        },
        "per_panel_materials": per_panel_materials,
        "diagnostics_baseline": dict(pipeline_result["diagnostics"]),
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        obj_path = out_dir / f"{config['garment_name']}_draped.obj"
        cfg_path = out_dir / "zozo_ppf_scene.json"
        lines = [f"# ZOZO ppf-contact-solver export for {config['garment_name']}"]
        for v in positions:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for t in triangles:
            lines.append(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}")
        obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        config["exported_obj"] = str(obj_path)
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        config["exported_config"] = str(cfg_path)

    return config
