# SPDX-License-Identifier: GPL-3.0-only
"""The history is changed in the middle and the later steps are done again on top."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_asset_walk import pack, part, run  # noqa: E402, F401

from mrelay.asset import moments, story, story_ops  # noqa: E402
from mrelay.core.ops import REGISTRY, Operation, Param, Result  # noqa: E402

SCRIPT = """
import bpy


def hair(width=0.2, high=0.1):
    import bmesh
    for obj in [o for o in bpy.context.scene.objects if o.get("mrelay_part") == "hair_front"]:
        bpy.data.objects.remove(obj)
    mesh = bpy.data.meshes.new("Hair")
    shape = bmesh.new()
    bmesh.ops.create_cube(shape, size=1.0)
    shape.to_mesh(mesh)
    shape.free()
    obj = bpy.data.objects.new("Hair", mesh)
    obj.scale = width, 0.2, high
    obj.location = 0, 0, 1.9
    obj["mrelay_part"] = "hair_front"
    bpy.context.scene.collection.objects.link(obj)
"""


@pytest.fixture
def grow(enabled):
    """Operations of which one scales the points of a part, and one works on the active object."""

    def size(ctx, v):
        mesh = part(v["part"]).data
        at = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", at)
        mesh.vertices.foreach_set("co", at * np.float32(v["by"]))
        mesh.update()
        return Result(True, "放大了")

    def lift(ctx, v):
        ctx.view_layer.objects.active.location.z += v["far"]
        return Result(True, "抬了")

    params = Param("part", "str", "x", required=True), Param("by", "float", "x", default=1.1)
    made = [
        REGISTRY.add(Operation(id="test.size", label="放大", description="x", params=params, run=size)),
        REGISTRY.add(
            Operation(
                id="test.lift",
                label="抬",
                description="x",
                params=(Param("far", "float", "x", default=0.1, max=5),),
                run=lift,
            )
        ),
    ]
    yield
    for q in made:
        del REGISTRY._ops[q.id]


def coords(name):
    obj = part(name)
    return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])


def lean(name, far):
    """An edit by hand: the upper half of a part is pushed."""
    for v in part(name).data.vertices:
        if v.co.z > 1.7:
            v.co.y -= far


def kept(note):
    done = run("asset.keep", name="doll", note=note)
    assert done.ok, done.message


@pytest.fixture
def doll(pack, grow):  # noqa: F811
    """Six steps: covered, a head made larger, hair from a script, the hair lifted, the head pushed by
    hand, the skirt made smaller."""
    assert run("asset.cover", name="doll", pack="pack", height=2.0).ok
    kept("罩出来")
    assert run("test.size", part="head", by=1.05).ok
    kept("头放大")
    home = pack / "assets" / "doll"
    (home / "steps").mkdir()
    (home / "steps" / "hair.py").write_text(SCRIPT, "utf-8")
    space = {}
    exec(SCRIPT, space)
    said = story_ops.step("doll", "hair.py", space["hair"], {"width": 0.4})
    assert "做完" in said, said
    kept("刘海")
    bpy.context.view_layer.objects.active = part("hair_front")
    assert run("test.lift", far=0.05).ok
    kept("刘海抬高")
    lean("head", 0.1)
    kept("额头往前推")
    assert run("test.size", part="skirt", by=0.9).ok
    kept("裙子收小")
    return home


def test_a_number_in_the_middle_is_changed_and_the_rest_done_again(doll):
    rows = moments.read(doll)
    did = [[q["do"] for q in r["by"]] for r in rows]
    assert did == [
        ["op"],
        ["op"],
        ["script"],
        ["op"],
        ["hand"],
        ["op"],
    ]
    assert rows[2]["by"][0]["params"] == {"width": 0.4, "high": 0.1}
    was = {p: coords(p) for p in ("head", "skirt", "hair_front")}

    asked = run("asset.change", name="doll", step="3", set='{"width": 0.8}')
    assert not asked.ok and "def hair(width" in asked.outputs["gate"], asked.message
    assert len(moments.read(doll)) == 6 and moments.here(doll, rows)["number"] == 6  # nothing was touched

    space = {}
    exec(asked.outputs["gate"], space)  # what run_python does with it
    assert "第 3–6 步重做完，成了第 7–10 步" in space["result"], space["result"]
    now = {p: coords(p) for p in was}
    assert np.allclose(now["head"], was["head"]) and np.allclose(now["skirt"], was["skirt"])
    assert np.ptp(now["hair_front"][:, 0]) == pytest.approx(0.8)
    assert np.allclose(now["hair_front"][:, 2], was["hair_front"][:, 2])  # it was lifted again
    rows = moments.read(doll)
    assert rows[9]["parts"]["head"] == rows[5]["parts"]["head"]  # the same version: nothing new is stored
    assert moments.lines(rows)[rows[9]["line"]] == {"from": 2, "first": 7, "last": 10}

    back = run("asset.line", name="doll", to=moments.MAIN)
    assert back.ok and np.allclose(coords("hair_front"), was["hair_front"]), back.message
    found = run("asset.compare", name="doll", one=moments.MAIN, other=rows[9]["line"])
    assert found.ok and found.outputs["parts"] == ["hair_front"], found.message
    one = run("asset.back", name="doll", number=10, parts="hair_front")  # a part of the other line
    assert one.ok and np.ptp(coords("hair_front")[:, 0]) == pytest.approx(0.8)
    assert moments.line_of(moments.read(doll)[-1]) == moments.MAIN
    told = run("asset.story", name="doll").message
    assert (
        "test.size by=1.05 part=head" in told
        and "width=0.4" in told
        and "额头往前推" in told
        and "主线（1–6、11" in told
    )


def test_an_edit_by_hand_goes_on_top_of_another_shape(doll):
    plain = coords("head")
    done = run("asset.change", name="doll", step="2", set='{"by": 1.2}', call="大头")
    assert not done.ok  # the script behind it
    story_ops._have[moments.read(doll)[2]["by"][0]["text"]] = {"hair": lambda width, high: None}
    done = run("asset.change", name="doll", step="5", set='{"amount": 0.5}', call="半推")
    story_ops._have.clear()
    assert done.ok and "stopped" not in done.outputs, done.message
    half = coords("head")
    row = moments.read(doll)[3]
    before = story_ops._archived(doll, "head", row["parts"]["head"])["Cover.head"]["points"]["co"]
    assert np.allclose(half, (plain + before) / 2, atol=1e-6)


def test_it_stops_where_a_step_does_not_fit_and_keeps_what_worked(doll):
    line = run("asset.line", name="doll", at=4, call="细分")
    assert line.ok, line.message
    mesh = part("head").data
    import bmesh

    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.subdivide_edges(shape, edges=shape.edges[:], cuts=1, use_grid_fill=True)
    shape.to_mesh(mesh)
    shape.free()
    fine = len(mesh.vertices)
    done = run("asset.again", name="doll", of=moments.MAIN, after=4)
    assert "布线和当时不一样" in done.message and "停在第 5 步" in done.message, done.message
    assert len(part("head").data.vertices) == fine
    on = run("asset.again", name="doll", of=moments.MAIN, after=5)
    assert on.ok and on.outputs["moments"][0][0] == 6, on.message


def test_what_cannot_be_done_again_is_said(doll):
    assert "没有 wide" in run("asset.change", name="doll", step="2", set='{"wide": 1}').message
    assert "没有变" in run("asset.change", name="doll", step="2", set='{"by": 1.05}').message
    assert run("test.size", part="head", by=1.01).ok
    lean("head", 0.05)
    kept("命令和手改混在一起")
    assert "分不开" in run("asset.change", name="doll", step="7.1", set='{"by": 1.5}').message
    late = run("asset.change", name="doll", step="4", set='{"far": 9}')  # more than the operation allows
    assert not late.ok and "above 5" in late.message and moments.here(doll, moments.read(doll))["number"] == 7


def test_the_script_runs_as_it_was_or_as_it_is_now(doll):
    file = doll / "steps" / "hair.py"
    file.write_text(SCRIPT.replace("high=0.1", "high=0.3"), "utf-8")
    old = run("asset.change", name="doll", step="3", set='{"width": 0.5}').outputs["gate"]
    new = run("asset.change", name="doll", step="3", set='{"width": 0.5}', now=True).outputs["gate"]
    assert "high=0.1" in old and "high=0.3" in new
    (doll / story.KEPT / f"{moments.read(doll)[2]['by'][0]['text']}.py").write_text("x = 1", "utf-8")
    assert "被改过" in run("asset.change", name="doll", step="3", set='{"width": 0.5}').message


def test_a_step_done_again_gives_nobody_more_rights(doll):
    def cut(ctx, v):
        part("skirt").data.vertices[0].co.z = v["low"]
        return Result(True, "剪了")

    params = (Param("low", "float", "x", default=0.0),)
    op = Operation(id="test.cut", label="剪", description="x", params=params, run=cut, effect="destructive")
    REGISTRY.add(op)
    try:
        assert REGISTRY.invoke("test.cut", {}, bpy.context, actor="human").ok
        kept("剪")
        values = {"name": "doll", "step": "7", "set": '{"low": 0.2}'}
        done = REGISTRY.invoke("asset.change", values, bpy.context, actor="agent", tier="自动执行")
        assert not done.ok and "需人工确认" in done.message, done.message
        assert run("asset.change", name="doll", step="7", set='{"low": 0.2}').ok
    finally:
        del REGISTRY._ops["test.cut"]


def test_an_old_history_without_steps_is_read_as_changes_by_hand(doll):
    path = doll / "moments" / "moments.jsonl"
    old = [{k: q for k, q in r.items() if k not in ("by", "came", "line")} for r in moments.read(doll)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old), "utf-8")
    was = coords("skirt")
    done = run("asset.change", name="doll", step="5", set='{"amount": 1.5}')
    assert done.ok and "stopped" not in done.outputs, done.message
    assert np.allclose(coords("skirt"), was) and done.outputs["parts"] == ["head"]


def test_a_round_says_what_it_moved_and_what_the_person_wants(doll):
    from mrelay.asset import loop

    row = moments.read(doll)[4]
    top = coords("head")[:, 2]
    assert row["moved"]["head"]["most"] == pytest.approx(0.1 / (0.13 * 2), rel=0.05), (
        row["moved"],
        np.ptp(top),
    )
    loop.say(doll, "头再小一点")
    first = run("asset.story", name="doll")
    assert first.outputs["person"] == ["头再小一点"] and "头再小一点" in first.message
    again = run("asset.story", name="doll")
    assert "person" not in again.outputs and "还没回" in again.message
    lean("head", 0.0001)
    done = run("asset.keep", name="doll", note="试", aim="head", reply="收一圈")
    assert "几乎没动" in done.outputs["aim"] and "还没回" not in done.message, done.message
    assert loop.notes(doll)[0]["reply"] == "收一圈"
    assert "stop" not in run("asset.walk", name="doll", rounds=1).outputs
    looked = run("asset.walk", name="doll", aim="skirt")
    assert "1 轮用完" in looked.outputs["stop"] and "skirt" in looked.outputs["aim"], looked.message
    loop.say(doll, "再说一句")
    human = REGISTRY.invoke("asset.story", {"name": "doll"}, bpy.context, actor="human")
    assert "再说一句" not in human.message


def test_older_moments_are_measured_again_when_the_checks_change(doll, monkeypatch):
    from mrelay.asset import checks, moments_ops

    state = json.loads((doll / "walk.json").read_text("utf-8"))
    path = doll / "moments" / "moments.jsonl"
    rows = [
        r | {"checks": {"MESH_QUADS/head": 0.1}, "set": "older", "step": "head"} for r in moments.read(doll)
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    here = len(bpy.data.user_map())
    assert moments_ops.measure_again(doll, state, 6) == 0
    rows = moments.read(doll)
    assert {r["set"] for r in rows} == {checks.version()} and rows[0]["checks"]["MESH_QUADS/head"] == 1
    assert len(bpy.data.user_map()) == here
    assert moments_ops.measure_again(doll, state, 6, seconds=-1) == 0  # nothing is left to do
