"""Comprehensive end-to-end verification for v0.4.0 Wave 2C:
- Deep Dual-Mode Image-to-Pattern Reconstruction (Mode A `pattern_sheet` & Mode B `garment_photo`)
- Pluggable multimodal `vision_analyzer` hook + bilingual CN/EN prompt fusion
- Iterative 128x128 Silhouette IoU refinement & Rust 3D drape QA
- Expanded 20 Semantic Agent Tools + `AgentToolRegistry` + Draft 2020-12 JSON Schema
- Bilingual CN/EN Marvelous Designer NL drafting (`GarmentCopilot.run_prompt` / `run_turn`)
- Live REST `POST /api/image-to-pattern` HTTP 200 integration test
- Strict Layer L3 (`agent/`) AST DAG import purity audit
"""

from __future__ import annotations

import ast
import base64
import io
import json
import threading
import urllib.request
from pathlib import Path

import jsonschema
import pytest
from PIL import Image, ImageDraw

from mrelay_garment.agent import (
    AGENT_TOOL_MAP,
    AGENT_TOOL_SPECS,
    AgentToolRegistry,
    CopilotTurnResult,
    DesignIntent,
    GarmentCopilot,
    GarmentVisualFeatures,
    ImageToPatternEngine,
    ImageToPatternResult,
    compile_intent,
    dispatch_tool_call,
    get_tool_definitions,
    parse_nl_prompt,
    reconstruct_pattern_from_image,
)
from mrelay_garment.document import CommandBus, GarmentProject

ROOT_DIR = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT_DIR / "python" / "mrelay_garment" / "agent"
SCHEMA_PATH = ROOT_DIR / "ir" / "agent_tools_v1.schema.json"


# ---------------------------------------------------------------------------
# Synthetic Fashion Flat & Pattern Sheet Generators (Offline Pillow Only)
# ---------------------------------------------------------------------------


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_data_uri(img: Image.Image) -> str:
    b64 = base64.b64encode(_pil_to_png_bytes(img)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_flared_skirt_image() -> Image.Image:
    """Synthetic technical flat of an A-line flared pleated skirt on light studio background."""
    img = Image.new("RGB", (320, 360), (246, 246, 248))
    draw = ImageDraw.Draw(img)
    # Waist at y=55 (width 110px: x=105..215), flared hem at y=305 (width 224px: x=48..272)
    poly = [(105, 55), (215, 55), (272, 305), (48, 305)]
    draw.polygon(poly, fill=(132, 54, 78))
    # Subtle vertical pleat crease shading lines
    for x_top, x_bot in [(125, 86), (145, 122), (160, 160), (175, 198), (195, 234)]:
        draw.line([(x_top, 60), (x_bot, 300)], fill=(92, 32, 52), width=2)
    return img


def _make_long_sleeve_crewneck_top_image() -> Image.Image:
    """Synthetic technical flat of a long-sleeve crewneck top on studio background."""
    img = Image.new("RGB", (380, 340), (248, 248, 250))
    draw = ImageDraw.Draw(img)
    fill = (42, 86, 138)
    # Torso: x=122..258 (width 136), y=56..276 (height 220)
    draw.polygon(
        [
            (132, 58),
            (164, 56),
            (176, 74),
            (190, 80),
            (204, 74),
            (216, 56),
            (248, 58),
            (256, 132),
            (252, 276),
            (128, 276),
            (124, 132),
        ],
        fill=fill,
    )
    # Left long sleeve angled outward & downward
    draw.polygon([(132, 58), (124, 126), (56, 252), (24, 234)], fill=fill)
    # Right long sleeve angled outward & downward
    draw.polygon([(248, 58), (356, 234), (324, 252), (256, 126)], fill=fill)
    return img


def _make_trousers_image() -> Image.Image:
    """Synthetic technical flat of tailored trousers with clean bottom-center crotch split."""
    img = Image.new("RGB", (300, 420), (247, 247, 249))
    draw = ImageDraw.Draw(img)
    fill = (58, 66, 76)
    # Waistband & hip block: x=86..214, y=36..164; left & right legs split cleanly below y=164
    poly = [
        (92, 36),
        (208, 36),
        (220, 146),
        (208, 386),
        (164, 386),
        (152, 168),  # crotch apex at y=168 (~66% inseam ratio)
        (148, 168),
        (136, 386),
        (92, 386),
        (80, 146),
    ]
    draw.polygon(poly, fill=fill)
    return img


def _make_pattern_sheet_image() -> Image.Image:
    """Synthetic 2D flat pattern sheet with 10x10 cm calibration square + 2 cleanly separated panels."""
    img = Image.new("RGB", (520, 420), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    # 10x10 cm calibration square: 50x50 px => 0.5 px/mm (5 px/cm)
    draw.rectangle([28, 28, 78, 78], fill=(25, 25, 25))
    # Panel 1 (front-like rectangle/trapezoid): ~32cm x 52cm -> 160x260 px
    draw.polygon([(120, 90), (260, 90), (275, 350), (105, 350)], fill=(40, 70, 115))
    # Panel 2 (back-like panel): ~32cm x 52cm -> 160x260 px
    draw.polygon([(330, 90), (470, 90), (485, 350), (315, 350)], fill=(40, 70, 115))
    return img


def _make_minimal_avatar_obj() -> str:
    """Build a valid closed watertight low-poly humanoid torso-height prism OBJ mesh (Y in [0, 1.65] m)."""
    lines = ["# Minimal test avatar mesh"]
    rings = [
        (0.00, 0.14, 0.10),
        (0.85, 0.17, 0.12),
        (1.05, 0.13, 0.10),
        (1.25, 0.16, 0.12),
        (1.45, 0.18, 0.11),
        (1.65, 0.08, 0.08),
    ]
    n_seg = 12
    import math

    for y, rx, rz in rings:
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            lines.append(f"v {rx * math.cos(ang):.5f} {y:.5f} {rz * math.sin(ang):.5f}")
    # Bottom and top center vertices
    lines.append("v 0.00000 0.00000 0.00000")
    lines.append("v 0.00000 1.65000 0.00000")
    bot_c = len(rings) * n_seg + 1
    top_c = len(rings) * n_seg + 2

    for r in range(len(rings) - 1):
        base0 = r * n_seg + 1
        base1 = (r + 1) * n_seg + 1
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            v00 = base0 + k
            v01 = base0 + kn
            v10 = base1 + k
            v11 = base1 + kn
            lines.append(f"f {v00} {v01} {v11}")
            lines.append(f"f {v00} {v11} {v10}")

    for k in range(n_seg):
        kn = (k + 1) % n_seg
        lines.append(f"f {bot_c} {1 + kn} {1 + k}")
        top_ring = (len(rings) - 1) * n_seg + 1
        lines.append(f"f {top_c} {top_ring + k} {top_ring + kn}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Mode B: Garment Photo Reconstruction + Silhouette IoU Refinement + Rust Drape
# ---------------------------------------------------------------------------


def test_mode_b_flared_skirt_reconstruction_and_drape():
    img = _make_flared_skirt_image()
    engine = ImageToPatternEngine()
    res = engine.reconstruct(img, mode="auto", refine_silhouette=True, auto_drape=True)

    assert isinstance(res, ImageToPatternResult)
    assert res.ok is True
    assert res.detected_mode == "garment_photo"
    assert res.visual_features is not None
    assert res.visual_features.garment_category in ("skirt", "pleated_skirt", "dress")
    assert res.visual_features.hem_to_waist_ratio > 1.25
    assert res.visual_features.analyzer_source == "deterministic_cv"
    assert res.initial_iou is not None and res.refined_iou is not None
    assert res.refined_iou >= res.initial_iou
    assert res.refined_iou > 0.55
    assert res.drape_qa is not None
    assert res.drape_qa["ok"] is True
    assert res.drape_qa["max_penetration_mm"] == 0.0
    assert res.drape_qa["layer_inversions"] == 0


def test_mode_b_long_sleeve_top_reconstruction_and_drape():
    img = _make_long_sleeve_crewneck_top_image()
    res = reconstruct_pattern_from_image(
        _pil_to_png_bytes(img),
        mode="auto",
        refine_silhouette=True,
        auto_drape=True,
    )

    assert res.ok is True
    assert res.detected_mode == "garment_photo"
    assert res.visual_features is not None
    assert res.visual_features.sleeve_length_class == "long"
    assert res.visual_features.sleeve_span_ratio > 1.5
    assert res.visual_features.garment_category in ("tshirt", "shirt", "hoodie")
    assert any("sleeve" in pid for pid in res.project.panel_ids())
    assert res.initial_iou is not None and res.refined_iou is not None
    assert res.refined_iou >= res.initial_iou
    assert res.refined_iou > 0.55
    assert res.drape_qa is not None
    assert res.drape_qa["max_penetration_mm"] == 0.0
    assert res.drape_qa["layer_inversions"] == 0


def test_mode_b_trousers_crotch_split_reconstruction(tmp_path: Path):
    img = _make_trousers_image()
    img_path = tmp_path / "trousers_flat.png"
    img.save(img_path)

    res = reconstruct_pattern_from_image(
        str(img_path),
        mode="auto",
        refine_silhouette=True,
        auto_drape=True,
    )

    assert res.ok is True
    assert res.detected_mode == "garment_photo"
    assert res.visual_features is not None
    assert res.visual_features.crotch_split_detected is True
    assert res.visual_features.inseam_ratio >= 0.35
    assert res.visual_features.garment_category == "trousers"
    assert res.template_used == "trousers"
    assert res.initial_iou is not None and res.refined_iou is not None
    assert res.refined_iou >= res.initial_iou
    assert res.refined_iou > 0.55
    assert res.drape_qa is not None
    assert res.drape_qa["ok"] is True
    assert res.drape_qa["layer_inversions"] == 0


# ---------------------------------------------------------------------------
# 2. Pluggable Multimodal `vision_analyzer` Hook + Chinese Prompt Fusion
# ---------------------------------------------------------------------------


def test_vision_analyzer_hook_and_chinese_prompt_fusion():
    img = _make_long_sleeve_crewneck_top_image()
    captured_calls: list[tuple[tuple[int, int], str]] = []

    def mock_vision_llm(pil_img: Image.Image, prompt: str) -> dict:
        captured_calls.append((pil_img.size, prompt))
        return {
            "garment_category": "jacket",
            "sleeve_length": "long",
            "fabric": "wool_melton",
            "fit": "fitted",
            "confidence": 0.95,
        }

    prompt = "把领口改成V领，前中加拉链并拉开50%"
    res = reconstruct_pattern_from_image(
        _pil_to_data_uri(img),
        mode="garment_photo",
        prompt=prompt,
        vision_analyzer=mock_vision_llm,
        refine_silhouette=True,
        auto_drape=True,
    )

    assert len(captured_calls) == 1
    assert captured_calls[0][1] == prompt
    assert res.ok is True
    assert res.visual_features is not None
    assert res.visual_features.analyzer_source == "vision_llm+cv"
    assert res.visual_features.garment_category == "jacket"
    assert res.visual_features.neckline_type == "v_neck"
    assert res.template_used == "tailored_jacket"

    zippers = res.project.spec.get("zippers") or []
    assert len(zippers) >= 1
    assert abs(float(zippers[0].get("open_ratio", -1.0)) - 0.5) < 1e-6
    assert any(pid.endswith("_left") for pid in res.project.panel_ids())
    assert any(pid.endswith("_right") for pid in res.project.panel_ids())
    assert res.drape_qa is not None
    assert res.drape_qa["ok"] is True


# ---------------------------------------------------------------------------
# 3. Mode A: 2D Pattern Sheet Auto-Routing & Calibrated Raster Ingest
# ---------------------------------------------------------------------------


def test_mode_a_pattern_sheet_auto_routing_and_ingest():
    sheet_img = _make_pattern_sheet_image()
    b64_raw = base64.b64encode(_pil_to_png_bytes(sheet_img)).decode("ascii")

    res = reconstruct_pattern_from_image(
        b64_raw,
        mode="auto",
        calibration_square_cm=10.0,
        auto_drape=False,
    )

    assert res.ok is True
    assert res.detected_mode == "pattern_sheet"
    assert "calibration_square" in res.routing_reason or "separated" in res.routing_reason
    assert res.heal_report is not None
    assert len(res.project.panel_ids()) >= 2
    assert isinstance(res.project.spec.get("seams"), list)


# ---------------------------------------------------------------------------
# 4. Expanded 20 Semantic Agent Tools + AgentToolRegistry + JSON Schema
# ---------------------------------------------------------------------------


def test_20_agent_tools_registry_and_schema_validation():
    registry = AgentToolRegistry()
    assert len(AGENT_TOOL_SPECS) == 20
    assert len(AGENT_TOOL_MAP) == 20
    assert len(registry) == 20

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["tool_count"] == 20

    spec_names = [s["name"] for s in AGENT_TOOL_SPECS]
    assert schema["properties"]["tool"]["enum"] == spec_names
    assert [t["name"] for t in schema["x-tools"]] == spec_names
    assert len(schema["allOf"]) == 20

    for fmt in ("json_schema", "openai", "mcp"):
        defs = get_tool_definitions(format=fmt)
        assert len(defs) == 20

    expected_new = {
        "reconstruct_from_image",
        "ingest_raw_pattern",
        "set_panel_physics_state",
        "add_garment_hardware_or_detail",
        "import_custom_avatar",
        "export_3d_production_asset",
    }
    assert expected_new.issubset(set(spec_names))

    validator = jsonschema.Draft202012Validator(schema)
    sample_calls = [
        {"tool": "reconstruct_from_image", "arguments": {"image_source": "data:image/png;base64,AAAA", "mode": "auto"}},
        {"tool": "ingest_raw_pattern", "arguments": {"source": "<svg/>", "format": "svg", "auto_sew": True}},
        {"tool": "set_panel_physics_state", "arguments": {"action": "freeze", "panel_ids": ["bodice_front"]}},
        {"tool": "add_garment_hardware_or_detail", "arguments": {"kind": "zipper", "panel_a": "a", "edge_a": "cut_edge", "panel_b": "b", "edge_b": "cut_edge", "open_ratio": 0.5}},
        {"tool": "import_custom_avatar", "arguments": {"obj_text": "v 0 0 0\n", "auto_fit_bv": True}},
        {"tool": "export_3d_production_asset", "arguments": {"format": "usda", "pack_uvs": True}},
    ]
    for call in sample_calls:
        validator.validate(call)


def test_dispatch_all_6_new_tools_end_to_end(tmp_path: Path):
    proj = GarmentProject.from_template("bodice_shirt", size="M")
    bus = CommandBus()
    reg = AgentToolRegistry()

    # 15. reconstruct_from_image
    r_img = reg.dispatch(
        proj,
        "reconstruct_from_image",
        {
            "image_source": _pil_to_data_uri(_make_long_sleeve_crewneck_top_image()),
            "mode": "garment_photo",
            "auto_drape": False,
            "refine_silhouette": True,
        },
        bus=bus,
    )
    assert r_img.ok is True
    assert r_img.data["detected_mode"] == "garment_photo"
    assert r_img.data["refined_iou"] > 0.55

    # 17. set_panel_physics_state
    for action, extra in [
        ("freeze", {}),
        ("unfreeze", {}),
        ("strengthen", {"strengthen_scale": 5.0}),
        ("unstrengthen", {}),
        ("solidify", {"solidify_strength": 0.7}),
        ("press", {}),
        ("deactivate", {}),
        ("activate", {}),
        ("shrinkage", {"shrinkage_warp": 0.92, "shrinkage_weft": 0.96}),
        ("thickness", {"thickness_mm": 1.8}),
    ]:
        r_sim = dispatch_tool_call(
            proj,
            "set_panel_physics_state",
            {"action": action, "panel_ids": ["bodice_front"], **extra},
            bus=bus,
        )
        assert r_sim.ok is True

    # 18. add_garment_hardware_or_detail (all 9 hardware/detail kinds)
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "pin", "panel_id": "bodice_front", "uv": [0.25, 0.9]}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "tack", "tack_kind": "panel_to_panel", "panel_a": "bodice_front", "uv_a": [0.8, 0.5], "panel_b": "bodice_back", "uv_b": [0.8, 0.5]}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "zipper", "panel_a": "bodice_front", "edge_a": "side_right", "panel_b": "bodice_back", "edge_b": "side_right", "open_ratio": 0.35}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "topstitch", "panel_id": "bodice_front", "edge_name": "waist", "rows": 2}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "puckering", "amplitude_mm": 2.0, "wavelength_mm": 16.0}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "seam_tape", "panel_id": "bodice_front", "edge_name": "shoulder_left", "width_mm": 10.0}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "steam_zone", "panel_id": "bodice_front", "center_uv": [0.5, 0.5], "radius_mm": 50.0, "shrinkage": 0.9}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "internal_fold", "panel_id": "bodice_front", "fold_angle_deg": 135.0, "fold_strength": 20.0}, bus=bus).ok
    assert dispatch_tool_call(proj, "add_garment_hardware_or_detail", {"kind": "layer_clone", "panel_id": "bodice_back", "direction": "under", "sew_perimeter": True}, bus=bus).ok

    # 19. import_custom_avatar
    avatar_file = tmp_path / "custom_avatar.obj"
    avatar_file.write_text(_make_minimal_avatar_obj(), encoding="utf-8")
    r_av = dispatch_tool_call(
        proj,
        "import_custom_avatar",
        {"obj_path": str(avatar_file), "auto_fit_bv": True, "auto_drape": False},
        bus=bus,
    )
    assert r_av.ok is True

    # 20. export_3d_production_asset (usda, obj_thick, obj_thin, uv_svg)
    proj_exp = GarmentProject.from_template("bodice_shirt", size="M")
    bus.execute(proj_exp, {"type": "simulate_drape", "steps": 6, "substeps": 3, "particle_distance_mm": 40.0})
    for fmt, marker in [
        ("usda", "#usda 1.0"),
        ("obj_thick", "v "),
        ("obj_thin", "v "),
        ("uv_svg", "<svg"),
    ]:
        out_file = tmp_path / f"out_{fmt}.txt"
        r_exp = dispatch_tool_call(
            proj_exp,
            "export_3d_production_asset",
            {"format": fmt, "pack_uvs": True, "output_path": str(out_file)},
            bus=bus,
        )
        assert r_exp.ok is True
        assert out_file.exists() and out_file.stat().st_size > 100
        assert marker in out_file.read_text(encoding="utf-8")

    # 16. ingest_raw_pattern (SVG)
    svg_raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="500mm" height="500mm" viewBox="0 0 500 500">'
        '<polygon id="front" points="20,20 220,20 220,380 20,380" />'
        '<polygon id="back" points="260,20 460,20 460,380 260,380" />'
        "</svg>"
    )
    proj_ing = GarmentProject.from_template("bodice_shirt", size="M")
    r_ing = dispatch_tool_call(
        proj_ing,
        "ingest_raw_pattern",
        {"source": svg_raw, "format": "svg", "unit_override": "mm", "auto_sew": True},
        bus=bus,
    )
    assert r_ing.ok is True
    assert len(proj_ing.panel_ids()) == 2


# ---------------------------------------------------------------------------
# 5. Bilingual CN & EN MD Natural-Language Parsing & Copilot Execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt,expected_cmds",
    [
        ("冻结前片", {"set_panel_sim_state"}),
        ("解冻前片", {"set_panel_sim_state"}),
        ("freeze front_bodice", {"set_panel_sim_state"}),
        ("硬化领子，固化袖子", {"set_panel_sim_state"}),
        ("把侧缝熨烫成180度折边", {"set_panel_sim_state"}),
        ("停用袖子", {"set_panel_sim_state"}),
        ("用大头针固定肩点，假缝固定", {"manage_pin", "manage_tack"}),
        ("前中加拉链并拉开50%", {"edit_panel", "arrange_panel", "manage_zipper"}),
        ("add zipper open 40%", {"edit_panel", "arrange_panel", "manage_zipper"}),
        ("设置折角120度", {"set_internal_fold"}),
        ("fold angle 150", {"set_internal_fold"}),
        ("经向缩水10%，局部蒸汽收缩", {"set_panel_sim_state", "manage_steam_zone"}),
        ("加防拉伸贴条，双针明线，缝线抽皱", {"manage_seam_tape", "manage_topstitch", "manage_puckering"}),
        ("复制内衬层", {"layer_clone"}),
        ("自动缝合", {"auto_sew"}),
        ("打包UV并导出 OpenUSD (.usda) 和带厚度OBJ", {"pack_uvs", "export_3d_asset"}),
        ("pack uvs and export uv svg", {"pack_uvs", "export_3d_asset"}),
    ],
)
def test_bilingual_md_nl_parsing_and_copilot_execution(prompt: str, expected_cmds: set[str]):
    copilot = GarmentCopilot(project=GarmentProject.from_template("tailored_jacket", size="M"))
    # Pre-drape once for 3D export prompts
    if any(k in prompt.lower() for k in ("usda", "obj", "uv")):
        copilot.bus.execute(
            copilot.project,
            {"type": "simulate_drape", "steps": 4, "substeps": 2, "particle_distance_mm": 45.0},
        )
    turn = copilot.run_turn(prompt)
    assert isinstance(turn, CopilotTurnResult)
    assert turn.ok is True, f"Prompt failed: {prompt!r} -> {turn.reply}"
    executed_types = {s.command for s in turn.steps}
    assert expected_cmds.issubset(executed_types), f"Missing {expected_cmds - executed_types} in {executed_types}"


# ---------------------------------------------------------------------------
# 6. Live REST `POST /api/image-to-pattern` HTTP 200 Integration Test
# ---------------------------------------------------------------------------


def test_rest_api_image_to_pattern_http_200():
    from mrelay_garment.server import create_server

    server = create_server(
        host="127.0.0.1",
        port=0,
        initial_template="bodice_shirt",
        initial_size="M",
        quiet=True,
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        payload = {
            "image": _pil_to_data_uri(_make_flared_skirt_image()),
            "prompt": "A-line pleated skirt",
            "mode": "auto",
            "size": "M",
            "auto_drape": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/image-to-pattern",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))

        assert body["ok"] is True
        assert body["turn"]["ok"] is True
        assert body["turn"]["detected_mode"] == "garment_photo"
        assert body["turn"]["metadata"]["refined_iou"] > 0.55
        assert body["turn"]["metadata"]["drape_qa"]["max_penetration_mm"] == 0.0
        assert body["summary"]["panel_count"] >= 2
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


# ---------------------------------------------------------------------------
# 7. Layer L3 AST DAG Purity Audit
# ---------------------------------------------------------------------------


def test_agent_layer_l3_dag_purity_ast():
    forbidden = {"server", "studio", "harness", "blocks"}
    py_files = sorted(AGENT_DIR.glob("*.py"))
    assert len(py_files) == 6
    assert "image_to_pattern.py" in {p.name for p in py_files}

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"Forbidden import '{alias.name}' in {py_file.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                assert not (parts & forbidden), f"Forbidden from-import '{mod}' in {py_file.name}"
                for alias in node.names:
                    assert alias.name not in forbidden, f"Forbidden imported name '{alias.name}' in {py_file.name}"
