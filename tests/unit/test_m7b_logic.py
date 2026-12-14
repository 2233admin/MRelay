"""M7b logic without bpy: cards, project instructions, Skills export, operation observers, menu and cues."""

import json

import pytest

from mrelay.agent import cards, instructions
from mrelay.agent.skills import export
from mrelay.core.ops import Operation, Param, Registry, Result
from mrelay.interaction import logic as cue
from mrelay.ui import logic as ui_logic

SKILL = '---\nname: {name}\ndescription: "{desc}"\nlicense: GPL-3.0-only\n---\n{body}'


def write_skill(folder, name, body="正文"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        SKILL.format(name=name, desc="用于测试的技能说明，描述足够长", body=body), encoding="utf-8"
    )


def test_card_roundtrip_and_brief(tmp_path):
    card = cards.save(
        tmp_path,
        name="布光",
        text="  给产品加三点光  ",
        skill="lighting-setup",
        op_ids="lookdev.make_environment, shots.still",
        known_ops={"lookdev.make_environment", "shots.still"},
        known_skills={"lighting-setup"},
    )
    assert card["text"] == "给产品加三点光" and card["ops"] == ["lookdev.make_environment", "shots.still"]
    assert cards.get(tmp_path, card["id"]) == card
    assert cards.brief(card).splitlines() == [
        "给产品加三点光",
        "限定使用这些操作：lookdev.make_environment, shots.still",
    ]
    removed = cards.remove(tmp_path, card["id"])
    assert removed["name"] == "布光" and cards.load(tmp_path) == []


def test_card_rejects_unknown_operation_skill_and_bad_sizes(tmp_path):
    base = dict(text="x", skill="", op_ids="", known_ops={"a.b"}, known_skills=set())
    with pytest.raises(ValueError, match="未登记"):
        cards.save(tmp_path, name="n", **{**base, "op_ids": "a.b,zz.top"})
    with pytest.raises(ValueError, match="技能未找到"):
        cards.save(tmp_path, name="n", **{**base, "skill": "missing"})
    with pytest.raises(ValueError, match="名称"):
        cards.save(tmp_path, name="", **base)
    with pytest.raises(ValueError, match="内容"):
        cards.save(tmp_path, name="n", **{**base, "text": "x" * (cards.MAX_TEXT + 1)})
    with pytest.raises(ValueError):
        cards.get(tmp_path, "nope")


def test_card_binds_only_operations_the_planner_may_use(tmp_path):
    from mrelay.agent import ops as agent_ops

    known = {op.id for op in agent_ops.REGISTRY.all() if op.agent}
    assert "plan.propose" in known and "plan.draft" not in known and "cards.send" not in known
    with pytest.raises(ValueError, match="未登记"):
        cards.save(
            tmp_path, name="n", text="x", skill="", op_ids="plan.draft", known_ops=known, known_skills=set()
        )


def test_card_file_is_only_read_when_well_formed(tmp_path):
    assert cards.load(tmp_path) == []
    (tmp_path / ".mrelay").mkdir()
    (tmp_path / ".mrelay" / "cards.json").write_text(json.dumps({"cards": 3}), encoding="utf-8")
    with pytest.raises(ValueError):
        cards.load(tmp_path)


def test_card_limit(tmp_path):
    for index in range(cards.MAX_CARDS):
        cards.save(
            tmp_path, name=f"c{index}", text="x", skill="", op_ids="", known_ops=set(), known_skills=set()
        )
    with pytest.raises(ValueError, match="最多"):
        cards.save(tmp_path, name="over", text="x", skill="", op_ids="", known_ops=set(), known_skills=set())


def test_ui_card_rows(tmp_path):
    card = cards.save(
        tmp_path, name="镜头", text="推进到主体", skill="", op_ids="", known_ops=set(), known_skills=set()
    )
    (row,) = ui_logic.cards(tmp_path)
    assert (row.title, row.detail, row.key, row.target) == ("镜头", "推进到主体", card["id"], "未绑定技能")


def test_instructions_create_read_write(tmp_path):
    assert instructions.read(tmp_path) == ""
    created = instructions.create(tmp_path)
    assert created.is_file() and instructions.read(tmp_path) == ""
    instructions.write(tmp_path, "  产品用米制。\n")
    assert instructions.read(tmp_path) == "产品用米制。"
    with pytest.raises(ValueError):
        instructions.write(tmp_path, "字" * (instructions.MAX_CHARS + 1))


def test_export_copies_bundled_and_project_skills(tmp_path):
    bundled = tmp_path / "bundled"
    write_skill(bundled / "alpha-skill", "alpha-skill", body="内置")
    project = tmp_path / "project"
    write_skill(project / ".mrelay" / "skills" / "beta-skill", "beta-skill")
    write_skill(project / ".mrelay" / "skills" / "alpha-skill", "alpha-skill", body="项目覆盖")
    broken = project / ".mrelay" / "skills" / "broken"
    broken.mkdir(parents=True)
    (broken / "SKILL.md").write_text("no frontmatter", encoding="utf-8")

    report = export.export_skills(project, bundled=bundled)
    assert sorted(report.written) == ["alpha-skill", "beta-skill"]
    assert report.invalid == ["broken"]
    target = project / ".claude" / "skills"
    assert "项目覆盖" in (target / "alpha-skill" / "SKILL.md").read_text(encoding="utf-8")
    assert (target / "beta-skill" / "SKILL.md").is_file()


def test_export_keeps_existing_unless_overwrite(tmp_path):
    bundled = tmp_path / "bundled"
    write_skill(bundled / "gamma-skill", "gamma-skill", body="v1")
    project = tmp_path / "project"
    project.mkdir()
    export.export_skills(project, bundled=bundled)
    write_skill(bundled / "gamma-skill", "gamma-skill", body="v2")
    again = export.export_skills(project, bundled=bundled)
    assert again.skipped == ["gamma-skill"] and again.written == []
    assert "v1" in (project / ".claude" / "skills" / "gamma-skill" / "SKILL.md").read_text(encoding="utf-8")
    export.export_skills(project, bundled=bundled, overwrite=True)
    assert "v2" in (project / ".claude" / "skills" / "gamma-skill" / "SKILL.md").read_text(encoding="utf-8")


def make_registry():
    registry = Registry()
    registry.add(
        Operation(
            id="test.echo",
            label="回显",
            description="echo",
            run=lambda ctx, v: Result(True, "ok", {"object": "Cube"}),
            undo=True,
        )
    )
    return registry


def test_observer_sees_every_reached_invoke_and_failures_do_not_break_it(tmp_path):
    registry = make_registry()
    seen = []
    registry.add_observer(lambda op, actor, values, result: seen.append((op.id, actor, result.ok)))
    registry.add_observer(lambda *_: 1 / 0)
    log = tmp_path / "runs.jsonl"
    result = registry.invoke("test.echo", {}, None, actor="agent", log_path=log)
    assert result.ok and result.outputs == {"object": "Cube"}
    assert seen == [("test.echo", "agent", True)]
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert record["observer_error"].startswith("ZeroDivisionError")

    registry.invoke("no.such", {}, None, actor="agent", log_path=log)
    assert len(seen) == 1


def test_observer_not_called_for_unknown_operation_and_can_be_removed():
    registry = make_registry()
    calls = []

    def watch(op, actor, values, result):
        calls.append(op.id)

    registry.add_observer(watch)
    registry.add_observer(watch)
    registry.invoke("test.echo", {}, None, actor="human")
    registry.invoke("missing.op", {}, None, actor="human")
    registry.remove_observer(watch)
    registry.invoke("test.echo", {}, None, actor="human")
    assert calls == ["test.echo"]


def test_menu_lists_only_operations_that_run_without_input():
    def op(ident, *params, undo=True):
        return Operation(id=ident, label=ident, description="", run=None, params=params, undo=undo)

    listed = ui_logic.menu_ops(
        [
            op("geometry.add_primitive", Param("shape", "enum", "形状", default="box", choices=("box",))),
            op("interaction.clear_steps"),
            op("shots.still", Param("samples", "int", "采样", default=16), undo=False),
            op("geometry.add_modifier", Param("kind", "enum", "种类", required=True, choices=("MIRROR",))),
            op("plan.draft", Param("brief", "str", "需求", required=True)),
            op("project.import_file", Param("source", "path", "文件", default="")),
            op("shots.render_mp4", Param("width", "int", "宽", default=1280), undo=False),
        ]
    )
    assert [o.id for o in listed] == ["geometry.add_primitive", "interaction.clear_steps"]


def test_selection_brief_names_objects_active_and_count():
    assert ui_logic.selection_brief([]) == "当前没有选中物体"
    assert ui_logic.selection_brief([("Cube", "MESH")], "Cube") == "选中：Cube（MESH）；活动物体：Cube"
    many = [(f"o{i}", "EMPTY") for i in range(10)]
    text = ui_logic.selection_brief(many)
    assert text.startswith("选中：o0（EMPTY）") and text.endswith("等 10 个")


def test_cue_gate_and_targets():
    assert cue.should_cue("geometry.add_primitive", "agent", True, True)
    assert cue.should_cue("shots.still", "mcp", True, True)
    assert cue.should_cue("shots.still", "schedule", True, True)
    assert not cue.should_cue("shots.still", "human", True, True)
    assert not cue.should_cue("shots.still", "agent", False, True)
    assert not cue.should_cue("shots.still", "agent", True, False)
    assert not cue.should_cue("interaction.play", "agent", True, True)

    assert cue.cue_targets({"objects": ["A", "B", "A"]}, ["Z"]) == ["A", "B"]
    assert cue.cue_targets({"object": "Lamp"}, ["Z"]) == ["Lamp"]
    assert cue.cue_targets({}, ["Cube", "Plane"]) == ["Cube", "Plane"]
    assert cue.cue_targets({"objects": "bad"}, []) == []
    many = [f"n{i}" for i in range(10)]
    assert len(cue.cue_targets({"objects": many}, [])) == cue.MAX_CUES_PER_OP
