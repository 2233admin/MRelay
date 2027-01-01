"""End-to-end thin pipeline runner: Schema Validation -> Wearability Gate -> Rust Core (XPBD / AVBD-Schur-PAA) -> Newton/ZOZO Export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from .adapters.newton_adapter import export_to_newton_dict
from .adapters.zozo_adapter import export_to_zozo_ppf_config
from .blocks import BodyMeasurements, build_procedural_avatar, wearability_check
from .native import run_pipeline

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "ir"


def validate_garment_spec_v2(spec: dict[str, Any]) -> None:
    schema_path = SCHEMA_DIR / "garment_spec_v2.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=spec, schema=schema)


def build_pipeline_request(
    spec: dict[str, Any],
    avatar_verts: list[list[float]] | None = None,
    avatar_tris: list[list[int]] | None = None,
    body: BodyMeasurements | None = None,
    pinned_vertices: list[int] | None = None,
) -> dict[str, Any]:
    """Assemble the exact JSON `PipelineRequest` expected by Rust `mrelay_garment_run_pipeline_json` / `garment_solver_create`."""
    profile = spec.get("profile", "womens_bunka")
    if avatar_verts is None or avatar_tris is None:
        avatar_verts, avatar_tris = build_procedural_avatar(profile=profile, body=body)

    solver_cfg = dict(spec.get("solver") or {})
    frames = int(solver_cfg.pop("frames", 10))
    two_stage_weld = bool(solver_cfg.pop("two_stage_weld", True))

    return {
        "fabrics": spec.get("fabrics") or {},
        "panels": spec["panels"],
        "seams": spec.get("seams") or [],
        "elastics": spec.get("elastics") or [],
        "trims": spec.get("trims") or [],
        "pressure_zones": spec.get("pressure_zones") or [],
        "avatar_verts": avatar_verts,
        "avatar_tris": avatar_tris,
        "pinned_vertices": list(pinned_vertices) if pinned_vertices is not None else [],
        "frames": frames,
        "two_stage_weld": two_stage_weld,
        "solver_params": solver_cfg if solver_cfg else None,
        "solver_v3": spec.get("solver_v3"),
    }


def execute_garment_pipeline(
    spec: dict[str, Any],
    avatar_verts: list[list[float]] | None = None,
    avatar_tris: list[list[int]] | None = None,
    body: BodyMeasurements | None = None,
    run_wearability_gate: bool = True,
    export_newton: bool = False,
    export_zozo_ppf: bool = False,
    pinned_vertices: list[int] | None = None,
) -> dict[str, Any]:
    """Validate IR v2, run geometric wearability gate, invoke Rust 2024 engine, and optionally export Newton/ZOZO buffers."""
    validate_garment_spec_v2(spec)
    profile = spec.get("profile", "womens_bunka")
    wearability = (
        wearability_check(spec, body=body, profile=profile)
        if run_wearability_gate
        else {"passed": True, "issue_count": 0, "issues": []}
    )

    req = build_pipeline_request(
        spec,
        avatar_verts=avatar_verts,
        avatar_tris=avatar_tris,
        body=body,
        pinned_vertices=pinned_vertices,
    )
    rust_res = run_pipeline(req)
    out: dict[str, Any] = {
        "wearability": wearability,
        "result": rust_res,
    }
    if export_newton:
        out["newton"] = export_to_newton_dict(spec, rust_res)
    if export_zozo_ppf:
        out["zozo_ppf"] = export_to_zozo_ppf_config(spec, rust_res)
    return out
