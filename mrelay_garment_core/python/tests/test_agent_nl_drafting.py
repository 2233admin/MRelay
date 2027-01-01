"""End-to-end tests for Agent-First Natural-Language Pattern Drafting (mrelay_garment v0.3.5).

Covers:
- Bilingual CN/EN `parse_nl_prompt` & pluggable `llm_parser`
- Landmark-resolving `compile_intent` across MD/CLO Stages 1-7
- 9 realistic CN/EN NL prompts executed end-to-end through Rust FFI
- All 14 semantic Agent tools (`json_schema` / `openai` / `mcp`) validated against `ir/agent_tools_v1.schema.json` and dispatched
- Turn-level `undo_last_turn()`, NL undo/redo, `quick_prompts()`, and actionable fit coaching
- Strict DAG L3 import audit (zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from mrelay_garment.agent import (
    AGENT_TOOL_MAP,
    AGENT_TOOL_SPECS,
    CANONICAL_FABRIC_PRESETS,
    CompiledPlan,
    CopilotTurnResult,
    DesignIntent,
    GarmentCopilot,
    compile_intent,
    dispatch_tool_call,
    get_tool_definitions,
    parse_nl_prompt,
)
from mrelay_garment.catalog.garments import OUTFIT_TEMPLATES
from mrelay_garment.catalog.measurements import DRAFTING_PROFILES
from mrelay_garment.document import GarmentProject
from mrelay_garment.document.commands import SUPPORTED_EDIT_PANEL_OPS
from mrelay_garment.fabrics import FabricLibrary

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "ir" / "agent_tools_v1.schema.json"
AGENT_DIR = REPO_ROOT / "python" / "mrelay_garment" / "agent"


# ---------------------------------------------------------------------------
# 1. NL Parser & Fabric/Template Parity Tests
# ---------------------------------------------------------------------------


def test_fabric_presets_exact_match_rust_library() -> None:
    lib_names = sorted(FabricLibrary().names())
    assert sorted(CANONICAL_FABRIC_PRESETS) == lib_names

    samples = [
        ("换成羊毛呢", "wool_melton"),
        ("switch to cotton poplin", "cotton_poplin"),
        ("用斜纹棉做", "cotton_twill"),
        ("switch to denim", "denim_12oz"),
        ("换成真丝缎面", "silk_satin"),
        ("use silk chiffon", "silk_chiffon"),
        ("换成针织汗布", "jersey_knit"),
        ("use rib knit", "rib_knit"),
        ("换成欧根纱", "organza"),
        ("use interlining canvas", "interlining_canvas"),
    ]
    for text, expected in samples:
        intent = parse_nl_prompt(text)
        assert intent.fabric == expected, f"Expected {expected} for '{text}', got {intent.fabric}"


def test_pluggable_llm_parser_hook() -> None:
    def fake_llm_dict(prompt: str, context: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "language": "en",
            "template": "trousers",
            "profile": "mens",
            "size_code": "180/96A",
            "fabric": "denim_12oz",
            "seam_allowance_mm": 15.0,
        }

    intent = parse_nl_prompt("anything custom", llm_parser=fake_llm_dict)
    assert intent.template == "trousers"
    assert intent.profile == "mens"
    assert intent.size_code == "180/96A"
    assert intent.fabric == "denim_12oz"
    assert intent.seam_allowance_mm == 15.0
    assert intent.raw_prompt == "anything custom"

    def fake_llm_obj(prompt: str, context: dict[str, Any] | None) -> DesignIntent:
        return DesignIntent(language="zh", template="a_line_dress", fabric="silk_satin")

    intent2 = parse_nl_prompt("自定义指令", llm_parser=fake_llm_obj)
    assert intent2.template == "a_line_dress"
    assert intent2.raw_prompt == "自定义指令"


def test_parse_complex_chinese_jacket_prompt() -> None:
    prompt = "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加一个 11×13cm 贴袋，放 10mm 缝份，换成羊毛呢，做 S/M/L 三码并 3D 试穿"
    intent = parse_nl_prompt(prompt)
    d = intent.to_dict()
    assert d["language"] == "zh"
    assert d["profile"] == "womens_bunka"
    assert d["size_code"] == "165/84A"
    assert d["template"] == "tailored_jacket"
    assert d["fit_adjustments"]["waist_delta_cm"] == pytest.approx(-2.0)
    assert len(d["components"]) == 1
    pkt = d["components"][0]
    assert pkt["component"] == "patch_pocket"
    assert pkt["side"] == "left"
    assert pkt["landmark"] == "chest_left"
    assert pkt["width_cm"] == pytest.approx(11.0)
    assert pkt["height_cm"] == pytest.approx(13.0)
    assert d["seam_allowance_mm"] == pytest.approx(10.0)
    assert d["fabric"] == "wool_melton"
    assert d["grade_sizes"] == ["S", "M", "L"]
    assert d["run_drape"] is True


# ---------------------------------------------------------------------------
# 2. Eight+ Realistic CN & EN Prompts End-to-End Through Rust FFI
# ---------------------------------------------------------------------------


def test_e2e_prompt_1_zh_tailored_jacket_full_workflow(tmp_path: Path) -> None:
    copilot = GarmentCopilot()
    prompt = "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加一个 11×13cm 贴袋，放 10mm 缝份，换成羊毛呢，做 S/M/L 三码并 3D 试穿"
    turn = copilot.run_prompt(prompt, output_dir=str(tmp_path))

    assert isinstance(turn, CopilotTurnResult)
    assert turn.ok is True, f"Failed steps: {[s.to_dict() for s in turn.steps if not s.ok]}"
    assert set([1, 2, 3, 5, 7]).issubset(set(turn.stages_touched))
    assert copilot.project.profile == "womens_bunka"
    assert copilot.project.spec["size"] == "165/84A"
    assert "jacket_front_left_pocket" in copilot.project.panel_ids()

    # Check pocket internal lines & 3 seams wired cleanly
    jf = copilot.project.get_panel("jacket_front")
    pkt_lines = [ln["id"] for ln in jf.get("internal_lines", []) if "jacket_front_left_pocket" in ln["id"]]
    assert len(pkt_lines) == 3

    # Check 10mm seam allowance generated cut_loop
    assert jf.get("seam_allowance_default_mm") == pytest.approx(10.0)
    assert len(jf.get("cut_loop") or []) >= len(jf["outer_loop"])

    # Check fabric & drape result
    assert all(p["fabric"] == "wool_melton" for p in copilot.project.spec["panels"])
    scene3d = copilot.project.get_3d_scene()
    assert scene3d is not None and len(scene3d["vertices"]) > 100

    # Check S/M/L DXF + RUL files exported
    dxf_files = list(tmp_path.glob("*.dxf"))
    rul_files = list(tmp_path.glob("*.rul"))
    assert len(dxf_files) == 3
    assert len(rul_files) >= 7
    assert all(f.stat().st_size > 100 for f in dxf_files + rul_files)

    # Check serializable to_dict
    payload = turn.to_dict()
    assert payload["ok"] is True
    assert len(payload["plan"]["commands"]) == len(payload["plan"]["stages"]) == len(payload["plan"]["explanations"])


def test_e2e_prompt_2_en_mens_tailored_shirt_and_drape() -> None:
    copilot = GarmentCopilot()
    prompt = "Draft a men's tailored shirt size 175/92A, lengthen hem by 4cm, widen chest 3cm, add 12mm seam allowance, switch to cotton poplin, and drape"
    turn = copilot.run_prompt(prompt)

    assert turn.ok is True
    assert turn.plan.intent.template == "bodice_shirt"
    assert turn.plan.intent.profile == "mens"
    assert turn.plan.intent.size_code == "175/92A"
    assert copilot.project.profile == "mens"
    assert copilot.project.spec["size"] == "175/92A"
    assert set([1, 2, 3, 5]).issubset(set(turn.stages_touched))

    front = copilot.project.get_panel("bodice_front")
    assert front["fabric"] == "cotton_poplin"
    assert front.get("seam_allowance_default_mm") == pytest.approx(12.0)
    # 175/92A front_length is 0.442m; +4cm lengthen => ~0.482m
    ys = [pt[1] for pt in front["outer_loop"]]
    assert (max(ys) - min(ys)) > 0.47
    assert copilot.project.last_drape is not None
    assert len(turn.suggestions) >= 1


def test_e2e_prompt_3_zh_pleated_skirt_silk_diagnostics_export(tmp_path: Path) -> None:
    copilot = GarmentCopilot()
    prompt = "在裙子上加 6 个工字褶，换成真丝缎面，做合体诊断并导出 DXF 和 RUL"
    turn = copilot.run_prompt(prompt, output_dir=str(tmp_path))

    assert turn.ok is True
    assert "skirt_front" in copilot.project.panel_ids()
    assert set([2, 3, 5, 6, 7]).issubset(set(turn.stages_touched))

    sf = copilot.project.get_panel("skirt_front")
    assert sf["fabric"] == "silk_satin"
    # Initial 4 box pleats (7 lines) + 6 added box pleats (11 lines) = 18 lines
    assert len(sf.get("internal_lines", [])) >= 11

    assert turn.diagnostics is not None
    assert "mesh_quality" in turn.diagnostics
    assert "wearability" in turn.diagnostics

    assert len(list(tmp_path.glob("*.dxf"))) >= 1
    assert len(list(tmp_path.glob("*.rul"))) >= 2

    # Second turn on the already-active skirt should modify in place (template=None)
    turn2 = copilot.run_prompt("在裙子上加 2 个刀褶")
    assert turn2.ok is True
    assert turn2.plan.intent.template is None


def test_e2e_prompt_4_zh_collar_and_walk_edges() -> None:
    copilot = GarmentCopilot(project=GarmentProject.from_template("bodice_shirt"))
    prompt = "给前衣片加领口翻领，做滚边验长"
    turn = copilot.run_prompt(prompt)

    assert turn.ok is True
    assert "collar_lapel" in copilot.project.panel_ids()
    assert any(s.command == "add_component" for s in turn.steps)
    walk_steps = [s for s in turn.steps if s.command == "walk_edges"]
    assert len(walk_steps) == 1
    assert walk_steps[0].data["panel_a"] == "bodice_front"
    assert walk_steps[0].data["edge_a"] == "neckline"
    assert walk_steps[0].data["panel_b"] == "collar_lapel"
    assert walk_steps[0].data["edge_b"] == "neck_attach"
    assert "arc_length_diff_mm" in walk_steps[0].data["walk_frame"]


def test_e2e_prompt_5_en_trousers_fit_wool_drape_diagnostics() -> None:
    copilot = GarmentCopilot()
    prompt = (
        "Draft women's tailored trousers size 165/88A, tighten waist 2cm, "
        "lengthen hem by 3cm, add 10mm seam allowance, switch to wool melton, "
        "drape and run fit diagnostics"
    )
    turn = copilot.run_prompt(prompt)

    assert turn.ok is True
    assert set(copilot.project.panel_ids()) == {
        "trouser_front_left",
        "trouser_back_left",
        "trouser_front_right",
        "trouser_back_right",
    }
    assert all(p["fabric"] == "wool_melton" for p in copilot.project.spec["panels"])
    assert copilot.project.last_drape is not None
    assert turn.diagnostics is not None
    assert turn.diagnostics["drape"] is not None
    assert set([1, 2, 3, 5, 6]).issubset(set(turn.stages_touched))


def test_e2e_prompt_6_zh_dress_slash_spread_silk_chiffon_export(tmp_path: Path) -> None:
    copilot = GarmentCopilot()
    prompt = "按 M 码做一条A字连衣裙，剪开扩摆 15 度，换成真丝雪纺，导出 OBJ 和 MRPROJ"
    turn = copilot.run_prompt(prompt, output_dir=str(tmp_path))

    assert turn.ok is True
    assert "skirt_front" in copilot.project.panel_ids()
    assert "bodice_front" in copilot.project.panel_ids()
    assert any(s.command == "edit_panel" and s.data.get("op") == "slash_and_spread" for s in turn.steps)
    assert all(p["fabric"] == "silk_chiffon" for p in copilot.project.spec["panels"])

    obj_files = list(tmp_path.glob("*.obj"))
    mrproj_files = list(tmp_path.glob("*.mrproj"))
    assert len(obj_files) == 1 and obj_files[0].stat().st_size > 200
    assert len(mrproj_files) == 1
    reloaded = GarmentProject.load_mrproj(mrproj_files[0])
    assert reloaded.panel_ids() == copilot.project.panel_ids()


def test_e2e_prompt_7_zh_princess_seam_notch_denim() -> None:
    copilot = GarmentCopilot()
    prompt = "做一件衬衫，前衣片加公主线破缝，腰围加V型剪口，换成牛仔布"
    turn = copilot.run_prompt(prompt)

    assert turn.ok is True
    assert "bodice_front_a" in copilot.project.panel_ids()
    assert "bodice_front_b" in copilot.project.panel_ids()
    assert any(s.command == "edit_panel" and s.data.get("op") == "cut_and_sew" for s in turn.steps)
    assert any(s.command == "add_notch" for s in turn.steps)
    assert all(p["fabric"] == "denim_12oz" for p in copilot.project.spec["panels"])


def test_e2e_prompt_8_en_custom_measurements_auto_drape() -> None:
    copilot = GarmentCopilot()
    prompt = "Create a jacket and shirt with bust 92cm, waist 70cm, hip 96cm, switch to cotton twill"
    turn = copilot.run_prompt(prompt, auto_drape=True)

    assert turn.ok is True
    assert copilot.project.body.bust == pytest.approx(0.92, abs=1e-4)
    assert copilot.project.body.waist == pytest.approx(0.70, abs=1e-4)
    assert copilot.project.body.hip == pytest.approx(0.96, abs=1e-4)
    assert all(p["fabric"] == "cotton_twill" for p in copilot.project.spec["panels"])
    assert copilot.project.last_drape is not None


def test_e2e_prompt_9_undo_redo_and_atomic_undo_last_turn() -> None:
    copilot = GarmentCopilot(project=GarmentProject.from_template("bodice_shirt"))
    initial_hash = copilot.project.state_hash()

    # Multi-step turn (fit + pocket + seam allowance + fabric)
    turn1 = copilot.run_prompt("腰围收紧 2cm，左胸加一个 10×12cm 贴袋，放 10mm 缝份，换成羊毛呢")
    assert turn1.ok is True
    assert len(turn1.steps) == 4
    after_turn1_hash = copilot.project.state_hash()
    assert after_turn1_hash != initial_hash

    # Natural-language single-step undo & redo
    u_turn = copilot.run_prompt("撤销上一步")
    assert u_turn.ok is True
    assert u_turn.steps[0].command == "undo"
    assert copilot.project.state_hash() != after_turn1_hash

    r_turn = copilot.run_prompt("redo")
    assert r_turn.ok is True
    assert r_turn.steps[0].command == "redo"
    assert copilot.project.state_hash() == after_turn1_hash

    # Atomic turn-level rollback restores exact initial hash across all 4 steps
    rb_res = copilot.undo_last_turn()
    assert rb_res.ok is True
    assert copilot.project.state_hash() == initial_hash


# ---------------------------------------------------------------------------
# 3. 14 Agent Tools Schema Validation (OpenAI / MCP / Draft 2020-12) & Dispatch
# ---------------------------------------------------------------------------


def test_agent_tools_schema_v1_contract_and_formats() -> None:
    assert SCHEMA_PATH.exists()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    expected_tools = [
        "set_avatar_measurements",
        "create_garment_from_template",
        "import_pattern_file",
        "adjust_garment_fit",
        "edit_panel_geometry",
        "add_garment_component",
        "set_seam_allowance_and_notches",
        "walk_and_true_edges",
        "manage_seams_and_trims",
        "assign_fabric_and_zones",
        "simulate_drape",
        "inspect_fit_diagnostics",
        "undo_or_rollback",
        "grade_and_export_deliverables",
    ]
    assert len(AGENT_TOOL_SPECS) >= 14
    all_tool_names = [s["name"] for s in AGENT_TOOL_SPECS]
    assert all_tool_names[:14] == expected_tools
    assert schema["properties"]["tool"]["enum"] == all_tool_names
    assert [t["name"] for t in schema["x-tools"]] == all_tool_names

    # Verify exact enum parity with disk definitions
    assert set(schema["$defs"]["GarmentTemplate"]["enum"]) == set(OUTFIT_TEMPLATES)
    assert set(schema["$defs"]["DraftingProfile"]["enum"]) == set(DRAFTING_PROFILES.keys())
    assert set(schema["$defs"]["FabricPreset"]["enum"]) == set(FabricLibrary().names())
    assert set(schema["$defs"]["EditPanelOp"]["enum"]) == set(SUPPORTED_EDIT_PANEL_OPS)

    # Verify all 7 stages are represented in x-md-clo-stages
    stages_meta = schema["x-md-clo-stages"]
    assert set(stages_meta.keys()) == {"1", "2", "3", "4", "5", "6", "7"}
    flattened_stage_tools = [t for st in stages_meta.values() for t in st["tools"]]
    assert set(expected_tools).issubset(set(flattened_stage_tools))
    assert set(flattened_stage_tools) == set(all_tool_names)

    # Verify json_schema, openai, and mcp tool definitions
    js_defs = get_tool_definitions("json_schema")
    oai_defs = get_tool_definitions("openai")
    mcp_defs = get_tool_definitions("mcp")
    assert len(js_defs) == len(oai_defs) == len(mcp_defs) == len(AGENT_TOOL_SPECS)
    for js, oai, mcp in zip(js_defs, oai_defs, mcp_defs):
        assert oai["type"] == "function"
        assert oai["function"]["name"] == js["name"]
        assert oai["function"]["parameters"] == js["parameters"]
        assert mcp["name"] == js["name"]
        assert mcp["inputSchema"] == js["parameters"]
        assert mcp["annotations"]["stage"] == js["stage"]


def test_all_14_tools_validated_and_dispatched_end_to_end(tmp_path: Path) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = None
    try:
        import jsonschema

        validator = jsonschema.Draft202012Validator(schema)
    except ImportError:  # pragma: no cover
        validator = None

    copilot = GarmentCopilot()
    project = copilot.project
    dispatched: list[str] = []

    def invoke(tool_name: str, arguments: dict[str, Any]) -> Any:
        if validator is not None:
            validator.validate({"tool": tool_name, "arguments": arguments})
        res = copilot.run_tool(tool_name, arguments)
        assert res.ok is True, f"Tool {tool_name} failed: {res.summary}"
        dispatched.append(tool_name)
        return res

    # 1. Stage 1: set_avatar_measurements
    invoke("set_avatar_measurements", {"profile": "womens_bunka", "size": "165/84A", "measurements": {"waist": 67}})

    # 2. Stage 2: create_garment_from_template
    invoke("create_garment_from_template", {"template": "bodice_shirt", "profile": "womens_bunka", "size": "165/84A"})

    # 3. Stage 3: adjust_garment_fit
    invoke("adjust_garment_fit", {"waist_delta_cm": -1.5, "length_delta_cm": 2.0})

    # 4. Stage 3: edit_panel_geometry
    invoke("edit_panel_geometry", {"panel_id": "bodice_front", "op": "promote_to_brep", "args": {}})

    # 5. Stage 3: add_garment_component
    invoke(
        "add_garment_component",
        {"component": "patch_pocket", "target_panel": "bodice_front", "width_m": 0.11, "height_m": 0.13, "center_u": 0.28, "center_v": 0.64},
    )

    # 6. Stage 3: set_seam_allowance_and_notches
    invoke(
        "set_seam_allowance_and_notches",
        {
            "panel_ids": "*",
            "default_mm": 10.0,
            "notches": [{"panel_id": "bodice_front", "edge_name": "side_right", "t": 0.5, "shape": "slit", "depth_mm": 4.0}],
        },
    )

    # 7. Stage 3: walk_and_true_edges
    walk_res = invoke(
        "walk_and_true_edges",
        {"panel_a": "bodice_front", "edge_a": "side_right", "panel_b": "bodice_back", "edge_b": "side_right", "true_mobile": False},
    )
    assert "walk_frame" in walk_res.data

    # 8. Stage 4: manage_seams_and_trims (trim + sync_notches + arrange_panel)
    invoke(
        "manage_seams_and_trims",
        {
            "action": "add_trim",
            "trim": {
                "id": "neckline_piping",
                "kind": "piping",
                "panel": "bodice_front",
                "edge_or_line": "neckline",
                "radius_mm": 2.0,
            },
        },
    )
    invoke("manage_seams_and_trims", {"action": "sync_notches", "seam_id": "*"})

    # 9. Stage 5: assign_fabric_and_zones
    invoke("assign_fabric_and_zones", {"panel_ids": "*", "fabric": "cotton_poplin"})

    # 10. Stage 5: simulate_drape
    drape_res = invoke("simulate_drape", {"solver_paradigm": "avbd_schur_paa", "steps": 4, "substeps": 2})
    assert drape_res.data["vertex_count"] > 100

    # 11. Stage 6: inspect_fit_diagnostics
    diag_res = invoke("inspect_fit_diagnostics", {"include_mesh_quality": True, "include_wearability": True})
    assert "wearability" in diag_res.data

    # 12. Stage 7: grade_and_export_deliverables
    exp_res = invoke(
        "grade_and_export_deliverables",
        {"sizes": ["S", "M", "L"], "formats": ["dxf", "rul", "mrproj"], "output_dir": str(tmp_path)},
    )
    assert exp_res.data["total_files"] >= 5

    # 13. Stage 2: import_pattern_file (round-trip the exported DXF & RUL)
    dxf_path = exp_res.data["files"]["dxf"][0]["path"]
    rul_path = exp_res.data["files"]["rul"][0]["path"]
    imp_dxf = invoke("import_pattern_file", {"format": "dxf", "content_or_path": dxf_path, "fabric": "cotton_poplin"})
    assert imp_dxf.data["count"] >= 2
    imp_rul = invoke("import_pattern_file", {"format": "rul", "content_or_path": rul_path, "panel_id": "bodice_front"})
    assert imp_rul.data["rule_count"] > 0

    # 14. Stage 6: undo_or_rollback
    before_undo = project.history.cursor
    invoke("undo_or_rollback", {"action": "undo", "steps": 1})
    assert project.history.cursor == before_undo - 1
    invoke("undo_or_rollback", {"action": "redo", "steps": 1})
    assert project.history.cursor == before_undo

    assert len(set(dispatched)) == 14
    assert set(dispatched).issubset(set(AGENT_TOOL_MAP.keys()))


def test_quick_prompts_catalog() -> None:
    prompts = GarmentCopilot.quick_prompts()
    assert len(prompts) == 6
    langs = {p["language"] for p in prompts}
    assert langs == {"zh", "en"}
    for item in prompts:
        intent = parse_nl_prompt(item["prompt"])
        plan = compile_intent(intent)
        assert isinstance(plan, CompiledPlan)
        assert len(plan.commands) >= 1


# ---------------------------------------------------------------------------
# 4. Strict DAG Layer L3 Import Audit
# ---------------------------------------------------------------------------


def test_strict_dag_imports_in_agent_package() -> None:
    forbidden = {"server", "studio", "harness", "blocks"}
    py_files = sorted(AGENT_DIR.glob("*.py"))
    assert len(py_files) >= 5  # __init__, nl_parser, intent_compiler, tools, copilot, image_to_pattern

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
                    assert alias.name not in forbidden, f"Forbidden imported symbol '{alias.name}' in {py_file.name}"
