import itertools
import json

import pytest

from mrelay.core import audit, tiers
from mrelay.core.ops import Operation, Param, Registry, Result

EFFECTS = tiers.EFFECTS


@pytest.mark.parametrize(
    "tier, effect, sandboxed, verdict",
    [
        ("需确认", "readonly", False, "allow"),
        ("需确认", "undoable", True, "allow"),
        ("需确认", "undoable", False, "deny"),
        ("需确认", "writes_files", False, "deny"),
        ("需确认", "writes_files", True, "allow"),
        ("需确认", "merges", True, "pending"),
        ("需确认", "destructive", True, "pending"),
        ("自动执行", "undoable", False, "allow"),
        ("自动执行", "writes_files", False, "allow"),
        ("自动执行", "merges", False, "allow"),
        ("自动执行", "destructive", False, "pending"),
        ("完全访问", "merges", False, "allow"),
        ("完全访问", "destructive", False, "allow"),
        ("完全访问", "readonly", False, "allow"),
    ],
)
def test_tier_matrix(tier, effect, sandboxed, verdict):
    assert tiers.decide(tier, effect, sandboxed) == verdict


def test_unknown_tier_or_effect_is_denied_everywhere():
    for tier, effect, sandboxed in itertools.product(
        ["需确认", "自动执行", "完全访问", "root", ""], EFFECTS, [True, False]
    ):
        if tier in tiers.TIERS and effect in EFFECTS:
            continue
        assert tiers.decide(tier, effect, sandboxed) == "deny"
    assert tiers.decide("完全访问", "network", True) == "deny"


def test_matrix_is_monotone_in_tier():
    rank = {"deny": 0, "pending": 1, "allow": 2}
    for effect, sandboxed in itertools.product(EFFECTS, [True, False]):
        values = [rank[tiers.decide(t, effect, sandboxed)] for t in tiers.TIERS]
        assert values == sorted(values), (effect, sandboxed, values)


def _registry(ran):
    reg = Registry()

    def run(ctx, v):
        ran.append(v)
        return Result(True, "ran", {"n": len(ran)})

    for ident, effect in [
        ("t.look", "readonly"),
        ("t.write", "writes_files"),
        ("t.undo", "undoable"),
        ("t.merge", "merges"),
        ("t.wipe", "destructive"),
    ]:
        reg.add(Operation(id=ident, label=ident, description=ident, params=(), run=run, effect=effect))
    reg.add(
        Operation(
            id="t.human", label="h", description="h", params=(), run=run, effect="destructive", agent=False
        )
    )
    return reg


def test_effect_must_be_known():
    with pytest.raises(ValueError):
        Operation(id="t.bad", label="b", description="b", params=(), run=None, effect="network")
    assert Operation(id="t.ok", label="o", description="o", params=(), run=None).effect == "undoable"


def test_registry_enforces_tier_and_records_pending(tmp_path):
    ran = []
    reg = _registry(ran)
    log = tmp_path / "runs.jsonl"
    common = dict(actor="mcp", log_path=log, project_root=tmp_path)

    denied = reg.invoke("t.undo", {}, None, tier="需确认", sandboxed=False, **common)
    assert denied.ok is False and "not allowed at tier" in denied.message

    waiting = reg.invoke("t.wipe", {}, None, tier="需确认", sandboxed=True, **common)
    assert waiting.ok is False and waiting.outputs == {"pending": True}
    assert "需人工确认" in waiting.message

    assert reg.invoke("t.look", {}, None, tier="需确认", sandboxed=False, **common).ok
    assert reg.invoke("t.undo", {}, None, tier="需确认", sandboxed=True, **common).ok
    assert reg.invoke("t.wipe", {}, None, tier="完全访问", sandboxed=False, **common).ok
    assert ran == [{}, {}, {}]

    rows = audit.read(log)
    pending = [r for r in rows if r.get("pending")]
    assert [r["op"] for r in pending] == ["t.wipe"]
    assert pending[0]["verdict"] == "pending" and pending[0]["ok"] is False
    denied_row = next(r for r in rows if r["op"] == "t.undo")
    assert denied_row["verdict"] == "deny" and denied_row["ok"] is False


def test_human_is_never_tier_gated_and_agents_cannot_reach_human_ops(tmp_path):
    ran = []
    reg = _registry(ran)
    assert reg.invoke("t.wipe", {}, None, actor="human", tier="需确认", sandboxed=False).ok
    refused = reg.invoke(
        "t.human", {}, None, actor="mcp", tier="完全访问", sandboxed=True, project_root=tmp_path
    )
    assert refused.ok is False and "not available to mcp" in refused.message
    assert len(ran) == 1


def test_no_tier_keeps_plan_path_unchanged(tmp_path):
    ran = []
    reg = _registry(ran)
    assert reg.invoke("t.wipe", {}, None, actor="agent", log_path=tmp_path / "l.jsonl").ok
    row = audit.read(tmp_path / "l.jsonl")[0]
    assert "tier" not in row and json.dumps(row)


def test_tier_matrix_applies_to_every_registered_agent_op():
    from mrelay.core.ops import REGISTRY

    for op in REGISTRY.all():
        assert op.effect in EFFECTS
        if not op.agent:
            continue
        assert tiers.decide("需确认", op.effect, False) in {"allow", "pending", "deny"}
        assert Param  # imported for schema checks above
