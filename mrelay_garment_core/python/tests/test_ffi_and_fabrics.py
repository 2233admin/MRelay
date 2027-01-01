"""Tier-3 Tests: Rust FFI bridge, 10 calibrated fabric presets, and fail-fast negative tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mrelay_garment.fabrics import FabricLibrary, export_presets_json, legacy_cloth_v1_to_v2
from mrelay_garment.native import GarmentFfiError, check_finite, get_bridge, mesh_panel


def test_ffi_version_and_zero_copy_check_finite() -> None:
    bridge = get_bridge()
    ver = bridge.version()
    assert "rust2024" in ver

    good = np.array([0.0, 1.5, -2.25, 1e-6], dtype=np.float32)
    assert check_finite(good) is True

    bad_nan = np.array([0.0, float("nan"), 1.0], dtype=np.float32)
    assert check_finite(bad_nan) is False

    bad_inf = np.array([0.0, float("inf"), 1.0], dtype=np.float32)
    assert check_finite(bad_inf) is False


def test_ten_calibrated_fabric_presets_and_export(tmp_path: Path) -> None:
    lib = FabricLibrary()
    names = lib.names()
    assert len(names) == 10
    expected_subset = {"cotton_poplin", "silk_satin", "denim_12oz", "wool_melton", "jersey_knit"}
    assert expected_subset.issubset(set(names))

    # Orthotropic & physical ordering sanity: denim denser/stiffer than silk satin
    denim = lib.get("denim_12oz")
    silk = lib.get("silk_satin")
    assert denim["density_gsm"] > silk["density_gsm"] * 2.5
    assert denim["bend_warp"] > silk["bend_warp"] * 5.0
    assert denim["stretch_warp"] != denim["stretch_weft"]

    # Export canonical JSON
    out = export_presets_json(tmp_path / "fabrics_v2.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["count"] == 10
    assert "cotton_poplin" in data["presets"]


def test_legacy_cloth_v1_mapping() -> None:
    mapped = legacy_cloth_v1_to_v2(
        {"stretch_stiffness": 120.0, "shear_stiffness": 50.0, "bend_stiffness": 0.02, "density": 0.22},
        name="legacy_white",
    )
    assert mapped["name"] == "legacy_white"
    assert mapped["stretch_warp"] > mapped["stretch_weft"] > 0.0
    assert mapped["density_gsm"] == pytest.approx(220.0, rel=1e-3)


def test_ffi_negative_cases_raise_explicit_errors() -> None:
    # Self-intersecting bowtie loop MUST fail fast with MeshError (code 4)
    bowtie = {
        "id": "bowtie_bad",
        "fabric": "cotton_poplin",
        "layer": 0,
        "grain_deg": 0.0,
        "particle_distance_mm": 25.0,
        "mesh_mode": "tri",
        "outer_loop": [[0.0, 0.0], [0.2, 0.2], [0.2, 0.0], [0.0, 0.2]],
        "named_edges": [],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": None,
    }
    with pytest.raises(GarmentFfiError) as exc_info:
        mesh_panel(bowtie)
    assert exc_info.value.code == 4  # MeshError

    # Unknown fabric preset in FabricLibrary fails explicitly
    lib = FabricLibrary()
    with pytest.raises(KeyError):
        lib.get("unobtainium_fabric")
