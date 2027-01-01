"""Tier-4 Tests: TailorCraft-Harness v1 bounded 8-tool API, bit-exact rollback, SoM rendering, and payload ablation."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from mrelay_garment.harness import ALLOWED_ACTIONS, TailorCraftEnv, validate_action

ASSETS_DIR = Path("/home/sandbox/workspace/mrelay_garment_core/assets")


def test_harness_action_schema_bounded_and_rejects_invalid() -> None:
    assert len(ALLOWED_ACTIONS) == 8

    # Valid action passes
    validate_action({"action": "draft_garment", "params": {"template": "tailored_jacket_shirt"}})

    # Unknown tool rejected
    with pytest.raises(jsonschema.ValidationError):
        validate_action({"action": "arbitrary_python_exec", "params": {}})

    # Out-of-bounds substeps rejected
    with pytest.raises(jsonschema.ValidationError):
        validate_action({"action": "simulate_and_verify", "params": {"substeps": 999}})


def test_harness_e2e_bit_exact_rollback_som_and_token_ablation(tmp_path: Path) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    env = TailorCraftEnv(work_dir=ASSETS_DIR)

    # 1. Draft multi-layer tailored jacket + shirt
    r1 = env.step(
        {
            "action": "draft_garment",
            "params": {
                "template": "tailored_jacket_shirt",
                "profile": "womens_bunka",
                "size": "M",
                "overrides": {"particle_distance_mm": 42.0},
            },
        }
    )
    assert r1["ok"] is True
    assert r1["observation"]["wearability"]["passed"] is True

    # 2. Snapshot baseline state
    snap = env.step({"action": "snapshot_or_rollback", "params": {"op": "snapshot", "label": "baseline"}})
    baseline_hash = env.state_hash()
    assert snap["observation"]["label"] == "baseline"

    # 3. Edit panel + fabric + seam
    env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "jacket_front",
                "op": "scale_ease",
                "args": {"sx": 1.04, "sy": 1.0},
            },
        }
    )
    env.step(
        {
            "action": "set_fabric",
            "params": {"panel_id": "jacket_front", "preset_or_params": "denim_12oz"},
        }
    )
    env.step(
        {
            "action": "set_seam",
            "params": {"seam_id": "jacket_shoulder_right", "tape_stiffness": 90.0},
        }
    )
    assert env.state_hash() != baseline_hash

    # 4. Simulate and verify via Rust core
    r_sim = env.step(
        {
            "action": "simulate_and_verify",
            "params": {"frames": 8, "two_stage_weld": True, "substeps": 4, "layer_shock": 5.0},
        }
    )
    summary = r_sim["observation"]["summary"]
    assert summary["layer_inversions"] == 0
    assert summary["contact_overflow_count"] == 0
    assert summary["backend"] == "cpu_rayon"

    # 5. Render synchronized 2D <-> 3D Set-of-Marks (SoM) diagnostic sheet (.png + .svg)
    som_png = ASSETS_DIR / "som_tailored_jacket_shirt_fit.png"
    r_som = env.step(
        {
            "action": "inspect_diagnostic",
            "params": {"mode": "fit", "output_png": str(som_png)},
        }
    )
    assert Path(r_som["observation"]["png"]).exists()
    assert Path(r_som["observation"]["png"]).stat().st_size > 10_000
    assert Path(r_som["observation"]["svg"]).exists()

    # 6. Token / Payload Ablation: compact Harness observation vs raw mesh vertex+triangle JSON
    compact_bytes = len(json.dumps(r_sim).encode("utf-8"))
    raw_mesh_bytes = len(json.dumps(env.last_pipeline_out["result"]).encode("utf-8"))
    compression_ratio = raw_mesh_bytes / max(compact_bytes, 1)
    assert compression_ratio > 25.0, (
        f"Expected >= 25x agent payload reduction, got {compression_ratio:.1f}x "
        f"(compact={compact_bytes}B vs raw={raw_mesh_bytes}B)"
    )

    # 7. Bit-exact Rollback to `baseline`
    r_rb = env.step({"action": "snapshot_or_rollback", "params": {"op": "rollback", "label": "baseline"}})
    assert env.state_hash() == baseline_hash
    assert r_rb["observation"]["restored_hash"] == baseline_hash[:16]
