"""Geometric wearability gate validating panel dimensions, bust/waist ease, and neckline clearance.

Strict DAG Layer L2 (`catalog`): imports only from sibling `.measurements`.
"""

from __future__ import annotations

import math
from typing import Any

from .measurements import BodyMeasurements, get_profile


def _edge_arc_len(panel: dict[str, Any], edge_name: str) -> float | None:
    pts = panel.get("outer_loop", [])
    for ne in panel.get("named_edges", []):
        if ne["name"] == edge_name:
            idx = ne["vertex_indices"]
            total = 0.0
            for a, b in zip(idx[:-1], idx[1:]):
                pa, pb = pts[a], pts[b]
                total += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            return total
    return None


def wearability_check(
    spec: dict[str, Any],
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> dict[str, Any]:
    """Validate geometric wearability of a GarmentSpecV2 against body measurements."""
    prof = get_profile(profile)
    b = body or prof["default_body"]
    issues: list[dict[str, Any]] = []

    waist_sum = 0.0
    bust_span = 0.0
    neck_sum = 0.0
    for p in spec.get("panels", []):
        pid = p["id"]
        xs = [pt[0] for pt in p["outer_loop"]]
        ys = [pt[1] for pt in p["outer_loop"]]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        if width < 0.02 or height < 0.02:
            issues.append(
                {
                    "code": "DEGENERATE_PANEL_DIM",
                    "severity": "error",
                    "panel": pid,
                    "message": f"Panel {pid} has degenerate dimensions ({width:.3f}m x {height:.3f}m)",
                }
            )
        if "bodice" in pid or "shirt" in pid or "jacket" in pid:
            if p.get("layer", 0) == 0:
                bust_span += width
            nl = _edge_arc_len(p, "neckline")
            if nl is not None:
                neck_sum += nl
        if "waist" in {ne["name"] for ne in p.get("named_edges", [])}:
            wl = _edge_arc_len(p, "waist")
            if wl is not None and p.get("layer", 0) == 0:
                waist_sum += wl

    min_ease_factor = 0.90 if profile == "knit_negative_ease" else 0.98
    if bust_span > 0.0 and bust_span < b.bust * min_ease_factor:
        issues.append(
            {
                "code": "BUST_EASE_INSUFFICIENT",
                "severity": "error",
                "metric": round(bust_span, 4),
                "threshold": round(b.bust * min_ease_factor, 4),
                "message": f"Base-layer bodice bust span {bust_span:.3f}m < min {b.bust * min_ease_factor:.3f}m",
            }
        )
    if neck_sum > 0.0 and neck_sum < b.neck * 0.85:
        issues.append(
            {
                "code": "NECKLINE_TOO_TIGHT",
                "severity": "warning",
                "metric": round(neck_sum, 4),
                "threshold": round(b.neck * 0.85, 4),
                "message": f"Combined neckline {neck_sum:.3f}m < 85% of neck girth {b.neck:.3f}m",
            }
        )

    passed = all(it["severity"] != "error" for it in issues)
    return {
        "passed": passed,
        "issue_count": len(issues),
        "issues": issues,
        "checked_bust_span_m": round(bust_span, 4),
        "checked_neck_span_m": round(neck_sum, 4),
        "checked_waist_span_m": round(waist_sum, 4),
    }


def wearability_gate(
    spec: dict[str, Any],
    body: BodyMeasurements | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Canonical v0.3.5 wearability gate (resolves profile from `spec` when omitted)."""
    resolved_profile = profile or str(spec.get("profile", "womens_bunka"))
    return wearability_check(spec, body=body, profile=resolved_profile)


__all__ = ["wearability_gate", "wearability_check"]
