# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit & Adversarial Anti-Hacking Verification Suite for HairCraft-Harness v3."""

from __future__ import annotations

import ast
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from haircraft_harness.blender_compiler import compile_to_blender_py
from haircraft_harness.env import HairCraftEnv, OpenAICompatVLMPolicy
from haircraft_harness.geometry_engine import compile_program_to_mesh, export_compiled_obj
from haircraft_harness.schema import (
    ALLOWED_PROFILES,
    ClumpSpec,
    HairCraftProgram,
    SkullFrame,
    ToolAction,
    apply_action,
    validate_action,
)
from haircraft_harness.som_renderer import rasterize_model_view, render_som_diagnostic_panel
from haircraft_harness.verifier import audit_mesh_topology, audit_skull_penetration, verify_program_stage


def _make_synthetic_views(skull: SkullFrame) -> Dict[str, Dict[str, Any]]:
    """Build deterministic 4-view synthetic orthographic cameras + reference masks."""
    c = list(skull.center_m)
    cams = {
        "front_0deg": {
            "view_name": "front_0deg", "center_xyz_m": c, "width_px": 128, "height_px": 128,
            "px_per_m": 320.0, "right_vec": [1.0, 0.0, 0.0], "up_vec": [0.0, 0.0, 1.0], "forward_vec": [0.0, 1.0, 0.0],
        },
        "left_90deg": {
            "view_name": "left_90deg", "center_xyz_m": c, "width_px": 128, "height_px": 128,
            "px_per_m": 320.0, "right_vec": [0.0, 1.0, 0.0], "up_vec": [0.0, 0.0, 1.0], "forward_vec": [-1.0, 0.0, 0.0],
        },
        "right_270deg": {
            "view_name": "right_270deg", "center_xyz_m": c, "width_px": 128, "height_px": 128,
            "px_per_m": 320.0, "right_vec": [0.0, -1.0, 0.0], "up_vec": [0.0, 0.0, 1.0], "forward_vec": [1.0, 0.0, 0.0],
        },
        "back_180deg": {
            "view_name": "back_180deg", "center_xyz_m": c, "width_px": 128, "height_px": 128,
            "px_per_m": 320.0, "right_vec": [-1.0, 0.0, 0.0], "up_vec": [0.0, 0.0, 1.0], "forward_vec": [0.0, -1.0, 0.0],
        },
    }
    # Render a clean reference hairstyle as target 2D masks
    ref_prog = HairCraftProgram(character_id="synth_ref", stage="macro", skull=skull)
    for az, cid, prof in [
        (0.0, "Bangs_C", "diamond_ridge"),
        (25.0, "Bangs_L", "m_ridge"),
        (-25.0, "Bangs_R", "m_ridge"),
        (65.0, "Side_L", "crescent_arch"),
        (-65.0, "Side_R", "crescent_arch"),
        (135.0, "Back_L", "thick_prism"),
        (-135.0, "Back_R", "thick_prism"),
        (180.0, "Back_C", "thick_prism"),
    ]:
        ref_prog.clumps.append(ClumpSpec(id=cid, root_az_deg=az, length_mm=160.0, width_mm=34.0, thickness_mm=13.0, profile=prof))
    ref_model = compile_program_to_mesh(ref_prog)
    views_obs = {}
    for vname, cam in cams.items():
        ren = rasterize_model_view(ref_model, cam)
        views_obs[vname] = {"camera": cam, "hair_mask": ren["mask"], "rgb": ren["cel_rgb"]}
    return views_obs


def test_all_five_bevel_profiles_watertight_and_zero_skull_penetration():
    skull = SkullFrame()
    for prof in ALLOWED_PROFILES:
        prog = HairCraftProgram(character_id=f"prof_{prof}", stage="primary", skull=skull)
        prog.base_volume.enabled = False
        prog.clumps.append(
            ClumpSpec(
                id=f"Lock_{prof}",
                root_az_deg=15.0,
                root_el_deg=72.0,
                length_mm=180.0,
                sweep_deg=12.0,
                loft_mm=15.0,
                flare_mm=10.0,
                curl_end=-0.3,
                profile=prof,
                width_mm=28.0,
                thickness_mm=12.0,
            )
        )
        model = compile_program_to_mesh(prog)
        v, f, _ = model.combined_mesh(include_base=False)
        topo = audit_mesh_topology(v, f)
        assert topo["passed"], f"Profile {prof} failed topology: {topo}"
        assert topo["n_non_manifold_edges"] == 0
        assert topo["n_degenerate"] == 0
        pen_pct, pen_cnt, _ = audit_skull_penetration(model)
        assert pen_cnt == 0 and pen_pct == 0.0, f"Profile {prof} penetrated skull: {pen_cnt}"


def test_all_dsl_verbs_and_exact_transactional_rollback(tmp_path: Path):
    skull = SkullFrame()
    views = _make_synthetic_views(skull)
    log_path = tmp_path / "episode.jsonl"
    env = HairCraftEnv(max_steps=40, render_som_every_step=False, log_jsonl_path=log_path)
    obs0 = env.reset("unit_test_char", skull, views)
    assert obs0["stage"] == "blueprint"

    # 1. set_blueprint -> stage macro
    obs, _, _, info = env.step({"verb": "set_blueprint", "params": {"archetype": "short_bob", "parting_type": "center"}})
    assert info["action_applied"] and obs["stage"] == "macro"

    # 2. set_base_volume
    obs, _, _, info = env.step({"verb": "set_base_volume", "params": {"puff_mm": 8.5}})
    assert info["action_applied"]

    # 3. add_clump + mirror_clump
    obs, _, _, info = env.step({"verb": "add_clump", "params": {"id": "Bangs_L1", "zone": "bangs", "root_az_deg": 22.0, "length_mm": 120.0, "width_mm": 32.0}})
    assert info["action_applied"]
    h_before_mirror = obs["state_hash"]

    obs, _, _, info = env.step({"verb": "mirror_clump", "params": {"source_id": "Bangs_L1", "target_id": "Bangs_R1"}})
    assert info["action_applied"] and "Bangs_R1" in [c["id"] for c in obs["program"]["clumps"]]
    assert obs["state_hash"] != h_before_mirror

    # 4. rollback must restore exact state hash
    obs, _, _, info = env.step({"verb": "rollback", "params": {"steps": 1}})
    assert info["rolled_back"]
    assert obs["state_hash"] == h_before_mirror
    assert "Bangs_R1" not in [c["id"] for c in obs["program"]["clumps"]]

    # 5. split_clump + edit_clump + remove_clump
    obs, _, _, info = env.step({"verb": "split_clump", "params": {"source_id": "Bangs_L1", "n_splits": 2}})
    assert info["action_applied"]
    ids = [c["id"] for c in obs["program"]["clumps"]]
    assert "Bangs_L1_a" in ids and "Bangs_L1_b" in ids

    obs, _, _, info = env.step({"verb": "edit_clump", "params": {"id": "Bangs_L1_a", "delta_length_mm": 15.0}})
    assert info["action_applied"]

    obs, _, _, info = env.step({"verb": "remove_clump", "params": {"id": "Bangs_L1_b"}})
    assert info["action_applied"]

    # 6. add_wisp is forbidden during macro stage!
    obs, _, _, info = env.step({"verb": "add_wisp", "params": {"id": "Wisp_1", "parent_id": "Bangs_L1_a"}})
    assert not info["action_applied"] and "locked" in (info["error"] or "")

    # 7. set_normal_proxy
    obs, _, _, info = env.step({"verb": "set_normal_proxy", "params": {"proxy_mode": "spherical_head", "blend_weight": 0.7}})
    assert info["action_applied"]
    assert log_path.exists() and len(log_path.read_text(encoding="utf-8").strip().splitlines()) >= 8


def test_anti_hacking_adversarial_detectors():
    skull = SkullFrame()
    views = _make_synthetic_views(skull)

    # Adversary 1: Monolithic helmet clump (1 giant clump + 3 tiny ones)
    p_helmet = HairCraftProgram(character_id="adv_helmet", stage="primary", skull=skull)
    p_helmet.clumps = [
        ClumpSpec(id="Giant_Helmet", root_az_deg=180.0, length_mm=340.0, width_mm=118.0, thickness_mm=45.0, profile="thick_prism"),
        ClumpSpec(id="Tiny_1", root_az_deg=0.0, length_mm=50.0, width_mm=8.0, thickness_mm=3.0),
        ClumpSpec(id="Tiny_2", root_az_deg=30.0, length_mm=50.0, width_mm=8.0, thickness_mm=3.0),
        ClumpSpec(id="Tiny_3", root_az_deg=-30.0, length_mm=50.0, width_mm=8.0, thickness_mm=3.0),
    ]
    r_helmet = verify_program_stage(compile_program_to_mesh(p_helmet), views)
    codes_h = {i.code for i in r_helmet.issues}
    assert "MONOLITHIC_HELMET_CLUMP" in codes_h and not r_helmet.passed

    # Adversary 2: Micro-strip point-cloud patch regression (50 skinny strips in primary stage)
    p_strip = HairCraftProgram(character_id="adv_strips", stage="primary", skull=skull)
    for k in range(50):
        az = -170.0 + k * (340.0 / 50.0)
        p_strip.clumps.append(ClumpSpec(id=f"Strip_{k}", root_az_deg=az, length_mm=150.0, width_mm=7.0, thickness_mm=2.5))
    r_strip = verify_program_stage(compile_program_to_mesh(p_strip), views)
    codes_s = {i.code for i in r_strip.issues}
    assert "STRIP_EXPLOSION_HACK" in codes_s and "THIN_STRIP_DEGENERATION" in codes_s and not r_strip.passed

    # Adversary 3: Severe inter-clump clash (12 identical overlapping clumps at same coords/layer)
    p_clash = HairCraftProgram(character_id="adv_clash", stage="primary", skull=skull)
    for k in range(12):
        p_clash.clumps.append(ClumpSpec(id=f"Clash_{k}", root_az_deg=0.0 + k * 0.2, length_mm=140.0, width_mm=24.0, layer_rank="mid"))
    r_clash = verify_program_stage(compile_program_to_mesh(p_clash), views)
    codes_c = {i.code for i in r_clash.issues}
    assert "INTER_CLUMP_CLASH" in codes_c and not r_clash.passed


def test_blender_compiler_ast_and_som_panel_and_obj_export(tmp_path: Path):
    skull = SkullFrame()
    views = _make_synthetic_views(skull)
    prog = HairCraftProgram(character_id="blender_check", stage="detail", skull=skull)
    prog.clumps = [
        ClumpSpec(id="Bangs_C1", zone="bangs", root_az_deg=0.0, length_mm=115.0, width_mm=28.0, profile="diamond_ridge"),
        ClumpSpec(id="Side_L1", zone="side_L", root_az_deg=55.0, length_mm=175.0, width_mm=34.0, profile="m_ridge"),
        ClumpSpec(id="Back_C1", zone="back", root_az_deg=180.0, length_mm=210.0, width_mm=44.0, profile="thick_prism"),
    ]
    bpy_path = tmp_path / "export_hair.py"
    src = compile_to_blender_py(prog, output_path=bpy_path, convert_to_mesh_for_normals=True)
    tree = ast.parse(src)
    assert tree is not None and bpy_path.exists()
    assert "DATA_TRANSFER" in src and "bevel_object" in src and "Bangs_C1" in src

    model = compile_program_to_mesh(prog)
    obj_path = export_compiled_obj(model, tmp_path / "hair.obj")
    obj_txt = obj_path.read_text(encoding="utf-8")
    assert "o Bangs_C1" in obj_txt and "vn " in obj_txt

    som_path = tmp_path / "som.png"
    panel, _ = render_som_diagnostic_panel(model, views, save_path=som_path)
    assert som_path.exists() and panel.ndim == 3 and panel.shape[2] == 3


def test_openai_compat_vlm_policy_mock_server_and_retry():
    """Verify OpenAICompatVLMPolicy handles multimodal base64 payload + invalid-action auto-retry."""
    call_counter = {"n": 0}

    class _MockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            req_json = json.loads(raw_body)
            assert "messages" in req_json
            call_counter["n"] += 1
            # First call deliberately returns an invalid verb to verify automatic retry!
            if call_counter["n"] == 1:
                content = json.dumps({"verb": "invalid_magic_verb", "params": {}})
            else:
                content = json.dumps(
                    {
                        "verb": "set_blueprint",
                        "params": {"archetype": "short_bob", "parting_type": "center"},
                        "rationale": "Recovered with valid DSL verb.",
                    }
                )
            resp = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        skull = SkullFrame()
        views = _make_synthetic_views(skull)
        env = HairCraftEnv(render_som_every_step=True)
        obs = env.reset("mock_vlm_char", skull, views)

        policy = OpenAICompatVLMPolicy(base_url=f"http://127.0.0.1:{port}/v1", model="mock-qwen-vl", max_parse_retries=2)
        act = policy.select_action(obs)
        assert act.verb == "set_blueprint"
        assert call_counter["n"] == 2  # confirmed 1 invalid + 1 successful auto-retry!
    finally:
        server.shutdown()
        server.server_close()
