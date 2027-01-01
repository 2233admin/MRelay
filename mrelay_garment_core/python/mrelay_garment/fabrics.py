"""Calibrated 15-parameter MD/Vellum fabric library backed by Rust `garment-ir`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .native import get_bridge


class FabricLibrary:
    """Thin view over the 10 calibrated Rust `FabricPhysicsV2` presets."""

    def __init__(self) -> None:
        self._presets: dict[str, dict[str, Any]] = {
            p["name"]: p for p in get_bridge().presets()
        }

    def names(self) -> list[str]:
        return sorted(self._presets.keys())

    def get(self, name: str) -> dict[str, Any]:
        if name not in self._presets:
            raise KeyError(
                f"Unknown fabric preset '{name}'. Available: {self.names()}"
            )
        return dict(self._presets[name])

    def all(self) -> dict[str, dict[str, Any]]:
        return {k: dict(v) for k, v in self._presets.items()}

    def with_overrides(self, name: str, **overrides: Any) -> dict[str, Any]:
        fab = self.get(name)
        fab.update(overrides)
        return fab


def legacy_cloth_v1_to_v2(
    legacy: dict[str, Any],
    name: str = "legacy_v1_mapped",
) -> dict[str, Any]:
    """Deterministic compatibility adapter mapping MRelay legacy ClothParams -> Rust FabricPhysicsV2."""
    stretch = float(legacy.get("stretch_stiffness", 100.0))
    shear = float(legacy.get("shear_stiffness", 40.0))
    bend = float(legacy.get("bend_stiffness", 0.015))
    density = float(legacy.get("density", 0.18))
    damping = float(legacy.get("damping", 0.08))
    thickness_m = float(legacy.get("thickness", 0.0005))
    mu_s = max(0.05, min(1.5, float(legacy.get("friction", 0.35))))

    return {
        "name": name,
        "density_gsm": max(20.0, density * 1000.0 if density < 5.0 else density),
        "thickness_collision_mm": max(0.8, thickness_m * 1000.0 * 3.0),
        "thickness_render_mm": max(0.1, thickness_m * 1000.0),
        "skin_offset_mm": 2.0,
        "stretch_warp": max(50.0, stretch * 12.0),
        "stretch_weft": max(40.0, stretch * 10.0),
        "shear": max(15.0, shear * 4.5),
        "poisson_ratio": 0.25,
        "compression_stiffness": 0.25,
        "strain_limit_warp": 0.12,
        "strain_limit_weft": 0.12,
        "bend_warp": max(1e-4, bend),
        "bend_weft": max(1e-4, bend * 0.9),
        "buckling_ratio": 0.45,
        "buckling_stiffness": 0.30,
        "internal_damping": max(0.0, min(0.95, damping)),
        "friction_static": mu_s,
        "friction_dynamic": mu_s * 0.85,
        "shrinkage_warp": 100.0,
        "shrinkage_weft": 100.0,
        "plasticity_threshold_deg": 180.0,
        "plasticity_rate": 0.0,
        "plasticity_hardening": 0.0,
        "grain_deg": 0.0,
    }


def export_presets_json(out_path: str | Path) -> Path:
    """Export the canonical 10 calibrated Rust fabric presets to disk."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lib = FabricLibrary()
    payload = {
        "schema_version": "2.0",
        "source": "rust:garment_ir::calibrated_presets",
        "count": len(lib.names()),
        "presets": lib.all(),
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
