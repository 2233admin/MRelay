"""Machine-readable diagnostic verifier returning compact structured feedback for agents."""

from __future__ import annotations

from typing import Any


def verify_garment_state(
    wearability: dict[str, Any],
    rust_result: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize compact agent-facing verification payload (<< raw mesh vertex dumps)."""
    diag = rust_result["diagnostics"]
    rep = rust_result["report"]
    issues = list(rep.get("issues", []))

    for wi in wearability.get("issues", []):
        issues.append(
            {
                "code": wi["code"],
                "severity": wi["severity"],
                "count": 1,
                "metric": wi.get("metric", 0.0),
                "threshold": wi.get("threshold", 0.0),
                "fix_operator": "edit_panel",
                "fix_hint": wi["message"],
            }
        )

    passed = (
        bool(wearability.get("passed", True))
        and bool(rep.get("passed", False))
        and int(diag.get("layer_inversions", 0)) == 0
        and int(diag.get("contact_overflow_count", 0)) == 0
    )

    return {
        "passed": passed,
        "summary": {
            "panels": len(rust_result["panel_meshes"]),
            "vertices": len(rust_result["positions_3d"]),
            "triangles": len(rust_result["triangles"]),
            "max_penetration_mm": round(float(diag["max_penetration_mm"]), 3),
            "penetrating_verts": int(diag["penetrating_verts"]),
            "max_seam_gap_mm": round(float(diag["max_seam_gap_mm"]), 3),
            "layer_inversions": int(diag["layer_inversions"]),
            "max_strain_pct": round(float(diag["max_strain_pct"]), 2),
            "mean_stress_kpa": round(float(diag["mean_stress_kpa"]), 3),
            "max_stress_kpa": round(float(diag["max_stress_kpa"]), 3),
            "fit_tight_ratio": round(float(diag["fit_tight_ratio"]), 4),
            "contact_overflow_count": int(diag["contact_overflow_count"]),
            "multipass_retries": int(diag["multipass_retries"]),
            "solve_time_ms": round(float(diag["solve_time_ms"]), 2),
            "backend": diag["active_backend"],
        },
        "issues": issues[:12],
    }
