import json

import pytest

from mrelay.core import audit
from mrelay.core.ops import Operation, Param, Registry, Result


def make():
    reg = Registry()
    reg.add(
        Operation(
            id="geometry.add_cube",
            label="立方体",
            description="add a cube",
            params=(
                Param("size", "float", "尺寸", default=1.0, min=0.01, max=100),
                Param("count", "int", "数量", default=1, min=1, max=256),
                Param("axis", "enum", "轴", default="X", choices=("X", "Y", "Z")),
            ),
            run=lambda ctx, v: Result(True, "ok", {"made": v["count"]}),
        )
    )
    reg.add(
        Operation(
            id="project.secret", label="s", description="s", agent=False, run=lambda ctx, v: Result(True)
        )
    )
    return reg


def test_defaults_and_coercion():
    op = make().get("geometry.add_cube")
    assert op.validate({"size": 2}) == {"size": 2.0, "count": 1, "axis": "X"}


@pytest.mark.parametrize(
    "raw", [{"size": 0}, {"count": 257}, {"count": 1.5}, {"count": True}, {"axis": "W"}, {"extra": 1}]
)
def test_rejects(raw):
    with pytest.raises(ValueError):
        make().get("geometry.add_cube").validate(raw)


def test_bad_ids():
    with pytest.raises(ValueError):
        Operation(id="Bad", label="", description="", run=lambda c, v: Result(True))


def test_schema_only_lists_agent_ops():
    schemas = make().tool_schemas()
    assert [s["name"] for s in schemas] == ["geometry.add_cube"]
    s = schemas[0]["inputSchema"]
    assert s["additionalProperties"] is False
    assert s["properties"]["count"] == {
        "type": "integer",
        "description": "数量",
        "minimum": 1,
        "maximum": 256,
        "default": 1,
    }


def test_invoke_records_runs(tmp_path):
    reg, log = make(), tmp_path / "runs.jsonl"
    assert reg.invoke("geometry.add_cube", {"count": 3}, None, actor="agent", log_path=log).outputs == {
        "made": 3
    }
    assert not reg.invoke("geometry.add_cube", {"count": 0}, None, actor="agent", log_path=log).ok
    assert not reg.invoke("project.secret", {}, None, actor="agent", log_path=log).ok
    assert reg.invoke("project.secret", {}, None, actor="human", log_path=log).ok
    rows = audit.read(log)
    assert [r["ok"] for r in rows] == [True, False, False, True]
    assert rows[0]["actor"] == "agent" and rows[0]["params"]["count"] == 3


def test_agent_paths_confined_to_project(tmp_path):
    reg = Registry()
    reg.add(
        Operation(
            id="delivery.import_file",
            label="i",
            description="i",
            params=(Param("source", "path", "文件", required=True),),
            run=lambda ctx, v: Result(True, outputs={"source": v["source"]}),
        )
    )
    root = tmp_path / "proj"
    root.mkdir()
    outside = tmp_path / "elsewhere.usd"
    sneaky = root / ".." / "elsewhere.usd"
    assert reg.invoke("delivery.import_file", {"source": str(outside)}, None, actor="human").ok
    for actor in ("agent", "mcp", "schedule"):
        for path in (outside, sneaky):
            r = reg.invoke(
                "delivery.import_file", {"source": str(path)}, None, actor=actor, project_root=root
            )
            assert not r.ok and "outside the project" in r.message
        assert not reg.invoke("delivery.import_file", {"source": str(root / "a.usd")}, None, actor=actor).ok
        r = reg.invoke(
            "delivery.import_file", {"source": str(root / "a.usd")}, None, actor=actor, project_root=root
        )
        assert r.ok


def test_a_broken_json_argument_is_named():
    reg = Registry()
    reg.add(
        Operation(
            id="character.shape",
            label="s",
            description="s",
            params=(Param("tip", "str", "t", default="{}"), Param("locks", "str", "l", default="{}")),
            run=lambda ctx, v: Result(True, str([json.loads(v["tip"]), json.loads(v["locks"])])),
        )
    )
    result = reg.invoke("character.shape", {"locks": "blunt"}, None, actor="test")
    assert not result.ok and "locks" in result.message and "tip" not in result.message
