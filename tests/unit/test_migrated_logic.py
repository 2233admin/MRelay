"""Pure-logic assertions carried over from the retired tests/test_schedule, test_conversation,
test_skills and test_crew_parts scripts. Nothing here imports bpy."""

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from mrelay.agent.skills import content, invocation, parser
from mrelay.agent.skills.models import SkillParseError
from mrelay.agent.skills.registry import SkillRegistry
from mrelay.conversation import queued_messages
from mrelay.production import display_scale
from mrelay.scheduling import calculator, models, timezone

ZONE = "Asia/Shanghai"


class Config:
    def skill_settings(self):
        return {"roots": []}


BUNDLED = {
    "scene-health-check",
    "uv-and-texture-baking",
    "animation-keyframes",
    "material-authoring",
    "mesh-editing",
    "mrelay-3d-rsi-modeling",
    "node-graph-editing",
    "procedural-assets",
    "product-rendering",
    "render-troubleshooting",
    "scene-replication",
    "ai-studio-asset-loader",
    "blender-scripting-guidelines",
    "character-assets",
    "character-modeling",
    "hair-modeling",
    "hair-four-view",
    "addon-development",
    "computer-use",
    "lighting-setup",
    "create-agent-content",
    "create-role",
    "create-command-set",
    "create-workflow",
    "create-team",
    "scene-layout",
    "lookdev-turntable",
    "shot-breakdown",
    "toon-rendering",
    "model-reveal",
    "delivery-check",
}


def test_next_fire_is_strictly_after_for_every_rule_kind():
    now = time.time()
    once = datetime.fromtimestamp(now + 3600, ZoneInfo(ZONE)).strftime("%Y-%m-%dT%H:%M")
    for rule in (
        models.DailySchedule("10:05"),
        models.WeeklySchedule((1,), "12:30"),
        models.OnceSchedule(once),
    ):
        due = calculator.next_fire_at(rule, ZONE, strictly_after=now)
        assert due is not None and due > now


def test_schedule_round_trip_and_closed_union():
    rule = models.IntervalSchedule(5, 1_800_000_000.0)
    assert models.schedule_from_dict(models.schedule_to_dict(rule)) == rule
    with pytest.raises(ValueError):
        models.schedule_from_dict({"kind": "cron", "expr": "* * * * *"})


def test_timezone_validation():
    assert timezone.validate_timezone(ZONE) == ZONE
    with pytest.raises(ValueError):
        timezone.validate_timezone("Not/AZone")


def test_queue_enqueue_and_consume_in_order():
    record = {}
    record = queued_messages.enqueue(record, "first")
    record = queued_messages.enqueue(record, "second")
    first = record["pending"][0]
    assert first["text"] == "first" and first["mode"] == "steer"
    record = queued_messages.consume(record, first["id"])
    assert [item["text"] for item in record["pending"]] == ["second"]
    with pytest.raises(ValueError):
        queued_messages.consume(record, "f" * 32)


def test_queue_caps_entries():
    record = {"pending": [dict(id="a" * 32, mode="steer", text="x", context="")] * 32}
    with pytest.raises(ValueError, match="32"):
        queued_messages.enqueue(record, "one more")


def test_bundled_skills_and_references(tmp_path):
    registry = SkillRegistry(Config(), home=tmp_path)
    names = {skill.name for skill in registry.definitions()}
    assert names == BUNDLED


def test_parser_rejects_bad_manifest(tmp_path):
    folder = tmp_path / "light-audit"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: light-audit\ndescription: Audit\n---\nReview lamps", encoding="utf8"
    )
    definition = parser.parse_skill_file(folder / "SKILL.md", source="user")
    assert definition.name == "light-audit" and definition.instructions == "Review lamps"
    (folder / "SKILL.md").write_text("no frontmatter", encoding="utf8")
    with pytest.raises(SkillParseError):
        parser.parse_skill_file(folder / "SKILL.md", source="user")


def test_explicit_invocation_only_for_enabled_skills(tmp_path):
    registry = SkillRegistry(Config(), home=tmp_path)
    found = invocation.parse_explicit_skill_invocation("/scene-health-check inspect", registry)
    assert (
        found is not None
        and found.definition.name == "scene-health-check"
        and found.remaining_text == "inspect"
    )
    assert invocation.parse_explicit_skill_invocation("/unknown-skill inspect", registry) is None


def test_content_validation_and_injected_skill_text(tmp_path):
    doc = dict(
        kind="command_set",
        id="checks",
        name="检查",
        commands=[dict(id="audit", name="审核", prompt="检查灯光", skill_ref="light-audit")],
    )
    content.validate(tmp_path, doc, known_skills={"light-audit"})
    with pytest.raises(ValueError):
        content.validate(tmp_path, doc, known_skills=set())
    with pytest.raises(ValueError):
        content.validate(tmp_path, dict(doc, id="../outside"))


def test_display_scale_defers_during_drag():
    state = display_scale.DisplayScaleState(1.0)
    assert state.update(2.0, interacting=True) is False
    assert state.update(2.0) is True
    assert display_scale.ui_unit(0.5) > 0
