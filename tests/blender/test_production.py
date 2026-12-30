"""An approved plan run to its end, with and without the Rust server: what is checked, and when it stops."""

import json
import time

import bmesh
import bpy
import pytest

pytestmark = pytest.mark.timeout(300)

BOX = {
    "shape": "box",
    "position": [0, 0, 0],
    "rotation": [0, 0, 0],
    "size": [1, 2, 3],
    "color": [0.1, 0.2, 0.3],
}
SHAPES = ("box", "sphere", "cone", "cylinder", "torus")
PARTS = [
    dict(BOX, shape=s, position=[4 * i + 0.1, -300, 0.37], rotation=[0, 20 * i, 15])
    for i, s in enumerate(SHAPES)
]


def plan(parts=(), light="keep", motion="keep", **more):
    return {
        "model": {"source": "create" if parts else "selection", "parts": list(parts)},
        "camera": {"lens": 50, "motion": motion, "frames": 24, "direction": "forward"},
        "light": {"lighting": light},
        "review": {"decision": "ready", "reason": ""},
        **more,
    }


@pytest.fixture
def production(enabled, tmp_path):
    from mrelay.infheart.native import automation

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    enabled.project_root = bpy.context.window_manager.mrelay.root = str(tmp_path)
    cfg = bpy.context.window_manager.mr_run
    cfg.usd = cfg.preview = cfg.isolated = cfg.rust_launch = cfg.mesh_gate = False
    bpy.context.scene.cursor.location = (7.3, -2.1, 400.03)
    yield automation
    if automation.active:
        automation.stop(bpy.context, "测试结束")


@pytest.fixture
def rust(production, monkeypatch):
    from mrelay.agent import rust_host
    from mrelay.infheart.native import mcp

    if not rust_host.available():
        pytest.skip("no Rust build for this platform")
    bridge = rust_host.start(headless=True)
    monkeypatch.setattr(rust_host, "_launched", True)  # it may build, not only look
    rust_host.refresh()
    bpy.context.window_manager.mr_run.rust_launch = True
    yield bridge
    mcp.shutdown()
    rust_host.stop()


def finish(production, asked, bridge=None, before_review=None):
    """Run a plan as the timer does. Gives the job and what the user reads at the end."""
    job = production.start(bpy.context, asked, animate=False)
    until = time.monotonic() + 100
    while production.active:
        if before_review and job["steps"][job["index"]] == "复核":
            before_review(job)
            before_review = None
        production.tick()
        if bridge:
            bridge.tick()
            time.sleep(0.002)
        assert time.monotonic() < until, bpy.context.window_manager.mr_run.status
    return job, bpy.context.window_manager.mr_run


def contract(job):
    return job["verification"]["contract"]


# ---------------------------------------------------------------- what the review checks
def test_what_the_plan_asked_for_is_checked(production):
    job, told = finish(production, plan(PARTS, light="soft", motion="orbit"))
    assert job["outcome"] == "finished", told.status
    for name in ("件数", "位置和大小", "灯光", "当前相机", "网格不为空"):
        assert name in told.receipt
    assert "没查：网格错误" in told.receipt  # neither Rust nor the gate looked at the mesh
    assert contract(job)["status"] == "passed"
    assert json.loads((job["folder"] / "run.json").read_text(encoding="utf8"))["verification"]


def _moved(job):
    job["objects"][1].location.x += 0.01


def _bigger(job):
    job["objects"][2].scale.z = 1.01


def _lost(job):
    bpy.data.objects.remove(job["objects"].pop())


def _dark(job):
    bpy.data.objects.remove(next(o for o in bpy.context.scene.objects if o.type == "LIGHT"))


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (_moved, "位置和大小：4，应为 5"),
        (_bigger, "位置和大小：4，应为 5"),
        (_lost, "件数：4，应为 5"),
        (_dark, "灯光：2，应为 3"),
    ],
)
def test_what_is_not_as_planned_does_not_pass(production, spoil, said):
    def change(job):
        spoil(job)
        bpy.context.view_layer.update()

    job, told = finish(production, plan(PARTS, light="soft"), before_review=change)
    assert job["outcome"] == "stopped" and said in told.status
    assert contract(job)["status"] == "failed"


def test_a_crew_with_many_parts_passes(production):
    """One criterion for every box was more than a contract holds, and a good model was turned away."""
    parts = [dict(BOX, position=[2 * i, 0, 0]) for i in range(80)]
    row = {"task_name": "一半", "status": "completed", "result": "", "offset": 0}
    rows = [
        dict(row, agent_name=f"建模{i + 1}", agent_id=f"model-{i + 1}", start=40 * i, end=40 * i + 40)
        for i in range(2)
    ]
    job, told = finish(production, plan(parts, team=True, assignments=rows))
    assert job["outcome"] == "finished", told.status
    assert "件数、位置和大小" in told.receipt


def test_the_mesh_is_judged_as_it_is_seen(production):
    """Faces may come from a modifier alone, or be gone with one."""
    mesh = bpy.data.meshes.new("骨架")
    mesh.from_pydata([(0, 0, 0), (0, 0, 1), (0, 1, 1)], [(0, 1), (1, 2)], [])
    wire = bpy.data.objects.new("骨架", mesh)
    bpy.context.scene.collection.objects.link(wire)
    wire.modifiers.new("皮", "SKIN")
    wire.select_set(True)
    bpy.context.view_layer.objects.active = wire
    bpy.context.view_layer.update()
    job, told = finish(production, plan())
    assert job["outcome"] == "finished", told.status

    bpy.ops.mesh.primitive_cube_add(location=(5, 0, 0))
    gone = bpy.context.object
    gone.vertex_groups.new(name="空")
    gone.modifiers.new("遮", "MASK").vertex_group = "空"
    wire.select_set(True)
    bpy.context.view_layer.update()
    job, told = finish(production, plan())
    assert job["outcome"] == "stopped" and "网格不为空：1，应为 2" in told.status


# ---------------------------------------------------------------- with Rust
def test_good_models_run_to_the_end_with_rust(production, rust):
    job, told = finish(production, plan(PARTS), rust)
    assert job["outcome"] == "finished", told.status
    assert "fallback" not in job and "0 错误" in told.receipt
    assert "网格没有错误" in told.receipt and "没查" not in told.receipt

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    add = bpy.ops.mesh
    add.primitive_monkey_add()  # open at the eyes, more than one piece
    add.primitive_plane_add(location=(4, 0, 0))
    add.primitive_cube_add(location=(8, 0, 0))
    bpy.context.object.scale.x = -1
    add.primitive_plane_add(location=(12, 0, 0))
    bpy.context.object.modifiers.new("厚", "SOLIDIFY")
    bpy.ops.object.text_add(location=(16, 0, 0))
    for o in bpy.context.scene.objects:
        o.select_set(True)
    bpy.context.view_layer.update()
    job, told = finish(production, plan(), rust)
    assert job["outcome"] == "finished", told.status


def _inside_out(net):
    bmesh.ops.reverse_faces(net, faces=net.faces)


def _one_turned(net):
    net.faces.ensure_lookup_table()
    net.faces[2].normal_flip()


def _fin(net):
    edge = next(iter(net.edges))
    net.faces.new([*edge.verts, net.verts.new((3, 3, 3))])


@pytest.mark.parametrize(
    ("spoil", "said"),
    [(_inside_out, "里外翻了"), (_one_turned, "相邻的面朝向相反"), (_fin, "三个以上的面共用一条边")],
)
def test_a_broken_mesh_stops_the_run(production, rust, spoil, said):
    bpy.ops.mesh.primitive_cube_add(location=(4, 0, 0))
    bpy.ops.mesh.primitive_cube_add()
    bad = bpy.context.object
    bad.name = "坏的"
    net = bmesh.new()
    net.from_mesh(bad.data)
    spoil(net)
    net.to_mesh(bad.data)
    net.free()
    bpy.data.objects["Cube"].select_set(True)
    bpy.context.view_layer.update()
    bpy.context.window_manager.mr_run.usd = True
    job, told = finish(production, plan(), rust)
    assert job["outcome"] == "stopped"
    assert said in told.status and "坏的" in told.status
    assert not job["files"]  # nothing was exported or handed over

    from mrelay.infheart.native.mcp.studio_tools import production_result

    result = production_result(told)
    assert result.is_error and "坏的:" in result.text and "ERROR" in result.text


def test_a_mesh_check_without_an_answer_is_no_pass(production):
    from mrelay.infheart.native.automation import native

    with pytest.raises(ValueError, match="没有给出结果"):
        native.stop_on_errors({}, "[0] measure: ok\n  Cube: min (0, 0, 0) max (1, 1, 1)")
