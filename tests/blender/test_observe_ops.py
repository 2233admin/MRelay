"""observe / verify / checkpoint / sandbox against a real Blender session (background mode)."""

import json
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.agent.observe import ops as obs  # noqa: E402
from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402

WORK = "Scene"


def work():
    return bpy.data.scenes[WORK]


def run(ident, raw=None, *, actor="agent", tier=None):
    """Mirror the MCP host: agents work in the active sandbox; the tier applies to non-human callers."""
    scene = work() if actor == "human" else obs.agent_scene(work())
    ctx = SimpleNamespace(scene=scene, window=None)
    gated = tier is not None
    return REGISTRY.invoke(
        ident,
        raw or {},
        ctx,
        actor=actor,
        log_path=prefs.project_root() / ".mrelay" / "runs.jsonl",
        project_root=prefs.project_root(),
        tier=tier,
        sandboxed=bool(scene.get(obs.SANDBOX)) if gated else False,
    )


def copy_of(scene, source):
    return next(o for o in scene.objects if o.get(obs.SOURCE) == source)


@pytest.fixture(autouse=True)
def factory_scene(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    yield


@pytest.fixture
def cube_at_floor():
    cube = work().objects["Cube"]
    cube.location = (0.0, 0.0, 1.0)
    work().view_layers[0].update()
    return cube


def test_scene_snapshot_has_contract_fields(cube_at_floor):
    out = run("observe.scene").outputs
    assert set(out) >= {"objects", "cameras", "lights", "frame_range", "unit_scale"}
    names = {o["name"] for o in out["objects"]}
    assert {"Cube", "Light", "Camera"} <= names
    cube = next(o for o in out["objects"] if o["name"] == "Cube")
    assert cube["bbox_min"] == pytest.approx([-1, -1, 0], abs=1e-6)
    assert cube["bbox_max"] == pytest.approx([1, 1, 2], abs=1e-6)
    assert {"name", "type", "parent", "location", "rotation", "scale", "materials", "visible"} <= set(cube)
    assert out["cameras"] and out["cameras"][0]["type"] in ("PERSP", "ORTHO")


def test_scene_scope_collection_missing_is_error(cube_at_floor):
    result = run("observe.scene", {"scope": "COLLECTION", "collection": "nope"})
    assert result.ok is False and "没有集合" in result.message


def test_verify_grounded_and_naming(cube_at_floor):
    assert run("verify.grounded", {"objects": "Cube"}).ok is True
    cube_at_floor.location.z = 1.5
    bad = run("verify.grounded", {"objects": "Cube", "tolerance": 0.001})
    assert bad.ok is False and bad.outputs["failures"][0]["name"] == "Cube"
    cube_at_floor.location.z = 1.0
    named = run("verify.naming", {"pattern": "Cube|Light|Camera"})
    assert named.ok is True
    assert run("verify.naming", {"pattern": "Cu.*x"}).outputs["bad"] == ["Camera", "Cube", "Light"]


def test_verify_in_frame_uses_scene_camera(cube_at_floor):
    scene = work()
    camera = scene.camera
    camera.location = (0.0, -12.0, 1.0)
    camera.rotation_euler = (1.5707963, 0.0, 0.0)
    camera.data.sensor_fit = "AUTO"
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    centred = run("verify.in_frame", {"objects": "Cube", "margin": 0.0})
    assert centred.ok is True, centred.outputs
    cube_at_floor.location.x = 40.0
    work().view_layers[0].update()
    away = run("verify.in_frame", {"objects": "Cube", "margin": 0.0})
    assert away.ok is False and away.outputs["failures"][0]["name"] == "Cube"


def test_verify_no_overlap_on_selection(cube_at_floor):
    other = bpy.data.objects.new("Twin", cube_at_floor.data)
    work().collection.objects.link(other)
    other.location = (0.5, 0.0, 1.0)
    work().view_layers[0].update()
    out = run("verify.no_overlap", {"objects": "Cube,Twin"})
    assert out.ok is False and out.outputs["pairs"] == [["Cube", "Twin"]]


def test_exposure_reads_project_image(tmp_path):
    root = prefs.project_root()
    image = bpy.data.images.new("expo", 8, 8, alpha=True)
    image.pixels = [0.5, 0.5, 0.5, 1.0] * 64
    rel = "expo_test.png"
    image.filepath_raw = str(root / rel)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    out = run("verify.exposure", {"path": rel})
    assert out.ok is True and out.outputs["mean"] == pytest.approx(0.5, abs=0.01)
    outside = run("verify.exposure", {"path": str(tmp_path.parent / "elsewhere.png")})
    assert outside.ok is False and "outside the project" in outside.message


def test_checkpoint_round_trip_and_diff(cube_at_floor):
    made = run("checkpoint.create", {"label": "start"})
    assert made.ok
    cid = made.outputs["checkpoint"]
    root = prefs.project_root() / ".mrelay" / "checkpoints"
    assert (root / f"{cid}.blend").is_file() and (root / f"{cid}.json").is_file()

    cube_at_floor.location.x = 3.0
    work().view_layers[0].update()
    changed = run("observe.diff", {"checkpoint": cid}).outputs
    assert changed["changed"] == [{"name": "Cube", "fields": ["location", "bbox_min", "bbox_max"]}]

    before = sorted(o.name for o in work().objects)
    restored = run("checkpoint.restore", {"checkpoint": cid}, tier="完全访问")
    assert restored.ok, restored.message
    assert sorted(o.name for o in work().objects) == before
    assert tuple(bpy.data.objects["Cube"].location) == pytest.approx((0.0, 0.0, 1.0))
    assert run("observe.diff", {"checkpoint": cid}).outputs["changed"] == []


def test_checkpoint_id_is_validated():
    assert run("observe.diff", {"checkpoint": "../../x"}).ok is False
    assert run("checkpoint.restore", {"checkpoint": "nothex"}).ok is False


def test_sandbox_open_work_merge_keeps_names_and_removes_scene(cube_at_floor):
    opened = run("sandbox.open", {"name": "Sandbox"}, actor="human")
    assert opened.ok, opened.message
    assert bpy.data.scenes["Sandbox"].get(obs.SANDBOX) and work().get(obs.ACTIVE) == "Sandbox"
    assert work().objects["Cube"].get(obs.SOURCE) is None

    sandbox = bpy.data.scenes["Sandbox"]
    agent = obs.agent_scene(work())
    assert agent is sandbox
    extra = bpy.data.objects.new("Pillar", bpy.data.meshes.new("PillarMesh"))
    sandbox.collection.objects.link(extra)
    cube = copy_of(sandbox, "Cube")
    cube.location.x = 2.0
    work().view_layers[0].update()

    merged = run("sandbox.merge", {"name": "Sandbox"}, tier="需确认")
    assert merged.ok is False and merged.outputs == {"pending": True}
    merged = run("sandbox.merge", {"name": "Sandbox"}, actor="human")
    assert merged.ok, merged.message
    assert "Sandbox" not in bpy.data.scenes
    assert "Pillar" in work().objects
    assert tuple(work().objects["Cube"].location) == pytest.approx((2.0, 0.0, 1.0))
    assert work().get(obs.ACTIVE) is None


def test_sandbox_discard_leaves_working_scene(cube_at_floor):
    assert run("sandbox.open", {"name": "Scratch"}, actor="human").ok
    sandbox = bpy.data.scenes["Scratch"]
    copy_of(sandbox, "Cube").location.x = 9.0
    before = tuple(bpy.data.scenes["Scene"].objects["Cube"].location)
    assert run("sandbox.discard", {}, tier="需确认").outputs == {"pending": True}
    assert run("sandbox.discard", {}, actor="human").ok
    assert "Scratch" not in bpy.data.scenes
    assert tuple(bpy.data.scenes["Scene"].objects["Cube"].location) == before
    assert bpy.data.scenes["Scene"].get(obs.ACTIVE) is None


def test_sandbox_open_refused_for_agents_and_twice(cube_at_floor):
    assert run("sandbox.open", {"name": "x"}, actor="mcp").ok is False
    assert run("sandbox.open", {"name": "First"}, actor="human").ok
    assert run("sandbox.open", {"name": "Second"}, actor="human").ok is False
    run("sandbox.discard", {}, actor="human")


def test_render_preview_restores_settings(cube_at_floor):
    scene = work()
    before = (
        scene.render.engine,
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.render.filepath,
    )
    out = run("observe.render", {"size": 128})
    if not out.ok:
        pytest.skip(f"no render backend in this environment: {out.message}")
    target = prefs.project_root() / out.outputs["path"]
    assert target.is_file() and target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (
        scene.render.engine,
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.render.filepath,
    ) == before


def test_mcp_tool_schema_has_effects_and_no_human_ops():
    ids = {t["name"] for t in REGISTRY.tool_schemas()}
    assert {"observe.scene", "verify.grounded", "checkpoint.create", "sandbox.merge"} <= ids
    assert "sandbox.open" not in ids and "mcp.start" not in ids and "mcp.stop" not in ids
    assert REGISTRY.get("sandbox.merge").effect == "merges"
    assert REGISTRY.get("checkpoint.restore").effect == "destructive"
    assert json.dumps(REGISTRY.tool_schemas())


def test_checkpoint_restore_keeps_nested_collections():
    scene = work()
    sets = bpy.data.collections.new("Set")
    scene.collection.children.link(sets)
    props = bpy.data.collections.new("Props")
    sets.children.link(props)
    cube = scene.objects["Cube"]
    for coll in list(cube.users_collection):
        coll.objects.unlink(cube)
    props.objects.link(cube)
    camera = scene.objects["Camera"]
    for coll in list(camera.users_collection):
        coll.objects.unlink(camera)
    sets.objects.link(camera)
    cid = run("checkpoint.create", {"label": "nested"}).outputs["checkpoint"]

    for coll in list(scene.collection.children):
        scene.collection.children.unlink(coll)
    scene.collection.objects.link(cube)
    assert run("checkpoint.restore", {"checkpoint": cid}, tier="完全访问").ok

    restored_sets = bpy.data.collections["Set"]
    restored_props = bpy.data.collections["Props"]
    assert "Set" in scene.collection.children
    assert "Props" in restored_sets.children
    assert "Cube" in restored_props.objects and "Cube" not in scene.collection.objects
    assert "Camera" in restored_sets.objects and "Camera" not in scene.collection.objects
    assert "Light" in bpy.data.collections["Collection"].objects
    assert "Collection" in scene.collection.children
    assert sorted(o.name for o in scene.objects) == ["Camera", "Cube", "Light"]
