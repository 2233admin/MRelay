"""Bundled Skills: every SKILL.md parses, names only operations that exist, and sheds upstream tool names."""

import re
from pathlib import Path

from mrelay.agent.skills.parser import parse_skill_file
from mrelay.ui.catalog import MODULE_OF_PREFIX

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "mrelay"
BUNDLED = SRC / "agent" / "skills" / "bundled"
CONTRACT = REPO / "docs" / "Agent模式方案.md"

EXPECTED = {
    "addon-development",
    "ai-studio-asset-loader",
    "animation-keyframes",
    "blender-scripting-guidelines",
    "character-assets",
    "character-modeling",
    "hair-modeling",
    "hair-four-view",
    "computer-use",
    "create-agent-content",
    "create-command-set",
    "create-role",
    "create-team",
    "create-workflow",
    "delivery-check",
    "lighting-setup",
    "lookdev-turntable",
    "material-authoring",
    "mesh-editing",
    "mrelay-3d-rsi-modeling",
    "model-reveal",
    "node-graph-editing",
    "procedural-assets",
    "product-rendering",
    "render-troubleshooting",
    "scene-health-check",
    "scene-layout",
    "scene-replication",
    "shot-breakdown",
    "toon-rendering",
    "uv-and-texture-baking",
}
QUOTED_ID = re.compile(r'"([a-z][a-z0-9_]*\.[a-z][a-z0-9_]*)"')
MENTION = re.compile(r"`([a-z][a-z0-9_]*\.[a-z][a-z0-9_]*)`")
UPSTREAM = re.compile(
    r"run_python|run_command|reload_addon|list_addons|computer_(state|move)|get_[a-z_]+_summary"
    r"|edit_(mesh_objects|node_graph|keyframes)|verify_scene_contract|apply_scene_changes|get_clean_view3d"
    r"|get_screenshot|search_scene_entities|jump_to_view3d|get_blendfile|get_keyframes|\bACP\b"
)


def registered_ids() -> set[str]:
    """Operation ids written as string literals in the source tree (Operation(id=...), _op(...), node lists),
    limited to the module prefixes the catalog knows. The M7a ids come from the contract table below."""
    found: set[str] = set()
    for path in SRC.rglob("*.py"):
        for ident in QUOTED_ID.findall(path.read_text(encoding="utf-8")):
            if ident.split(".", 1)[0] in MODULE_OF_PREFIX:
                found.add(ident)
    return found


def contract_ids() -> set[str]:
    section = CONTRACT.read_text(encoding="utf-8").split("## M7 接口约定", 1)[1].split("\n## ", 1)[0]
    return set(MENTION.findall(section))


KNOWN = registered_ids() | contract_ids()


def skill_files() -> list[Path]:
    return sorted(BUNDLED.glob("*/SKILL.md"))


def test_bundled_folders_are_exactly_the_expected_skills():
    assert {path.parent.name for path in skill_files()} == EXPECTED


def test_contract_table_is_read():
    assert {"observe.scene", "verify.grounded", "checkpoint.restore", "sandbox.merge"} <= contract_ids()


def test_every_skill_parses_and_names_its_folder():
    for path in skill_files():
        definition = parse_skill_file(path, source="bundled")
        assert definition.name == path.parent.name
        assert len(definition.description) >= 20, path


def test_every_operation_a_skill_names_exists():
    for path in skill_files():
        mentioned = set(MENTION.findall(path.read_text(encoding="utf-8")))
        unknown = sorted(mentioned - KNOWN)
        assert not unknown, (path.parent.name, unknown)


def test_skills_name_at_least_one_operation_or_say_why_not():
    for path in skill_files():
        text = path.read_text(encoding="utf-8")
        assert MENTION.search(text) or "不调用 MRelay 操作" in text or "没有注册操作" in text, (
            path.parent.name
        )


def test_references_named_in_skills_exist_and_carry_no_upstream_tools():
    for path in [*skill_files(), *sorted(BUNDLED.glob("*/references/*.md"))]:
        text = path.read_text(encoding="utf-8")
        for ref in re.findall(r"references/[\w.-]+\.md", text):
            assert (path.parent / ref).is_file() or (path.parent.parent / ref).is_file(), (path, ref)
        body = "\n".join(line for line in text.splitlines() if not line.startswith("<!--"))
        assert not UPSTREAM.search(body), (path.relative_to(BUNDLED), UPSTREAM.search(body).group(0))
