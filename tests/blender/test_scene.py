from pathlib import Path

import bpy
import pytest

from mrelay.core.ops import REGISTRY


def make_png(path: Path, size=(32, 16)):
    image = bpy.data.images.new("Test", width=size[0], height=size[1])
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def test_scene_ops_are_registered():
    ids = {op.id for op in REGISTRY.all()}
    assert {
        "scene.new",
        "scene.duplicate",
        "scene.rename",
        "scene.switch",
        "scene.link_origin",
        "scene.link_selected",
        "scene.open_map",
        "scene.sync_map",
        "scene.save_card",
        "sheet.new",
        "sheet.arrange",
        "geometry.add_primitive",
        "geometry.add_modifier",
        "geometry.layout",
        "project.import_result",
    } <= ids


def test_new_rename_switch_and_origin(enabled):
    base = bpy.context.scene
    assert bpy.ops.mrelay.scene_new(name="镜头A") == {"FINISHED"}
    child = bpy.data.scenes["镜头A"]
    assert bpy.ops.mrelay.scene_rename(scene="镜头A", new_name="镜头B") == {"FINISHED"}
    assert bpy.ops.mrelay.scene_switch(scene="镜头B") == {"FINISHED"}
    assert bpy.context.window.scene == child
    assert bpy.ops.mrelay.scene_switch(scene=base.name) == {"FINISHED"}
    assert bpy.ops.mrelay.scene_link_origin(child="镜头B", parent=base.name) == {"FINISHED"}
    assert child.get("mr_flow") == base
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.scene_link_origin(child=base.name, parent="镜头B")
    assert bpy.ops.mrelay.scene_link_origin(child="镜头B", parent="") == {"FINISHED"}
    assert "mr_flow" not in child


def test_duplicate_scene(enabled):
    assert bpy.ops.mrelay.scene_duplicate(scene=bpy.context.scene.name) == {"FINISHED"}
    assert len(bpy.data.scenes) >= 2


def test_cards_persist_through_blend(enabled, tmp_path):
    scene = bpy.context.scene
    assert bpy.ops.mrelay.scene_save_card(text="茶杯") == {"FINISHED"}
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.scene_save_card(text="  ")
    assert scene.mrelay_board.cards[0].body == "茶杯"
    assert scene.mrelay_board.cards[0].title == "茶杯"
    file = str(tmp_path / "test.blend")
    bpy.ops.wm.save_as_mainfile(filepath=file, copy=True)
    bpy.ops.wm.open_mainfile(filepath=file, load_ui=False)
    assert bpy.context.scene.mrelay_board.cards[0].body == "茶杯"
    assert bpy.ops.mrelay.scene_remove_card(index=0) == {"FINISHED"}
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.scene_remove_card(index=0)


def test_sheet_from_project_image_and_arrange(enabled):
    root = Path(enabled.project_root)
    make_png(root / "ref.png")
    before = bpy.context.scene
    assert bpy.ops.mrelay.sheet_new(image=str(root / "ref.png"), columns=3) == {"FINISHED"}
    sheet = bpy.context.scene
    assert sheet != before and sheet.get("mr_flow") == before
    assert sheet.render.resolution_x == 32
    assert sheet.camera.data.type == "ORTHO"
    assert bpy.ops.mrelay.sheet_add_image(scene=sheet.name, image=str(root / "ref.png"), columns=3) == {
        "FINISHED"
    }
    assert bpy.ops.mrelay.sheet_arrange(scene=sheet.name, columns=2) == {"FINISHED"}
    pictures = [o for o in sheet.objects if o.get("mrelay_picture")]
    assert len(pictures) == 2
    assert sheet.camera.data.type == "ORTHO"
    assert len({round(o.location.x, 4) for o in pictures}) == 2


def test_sheet_copies_picked_image_into_project(enabled, tmp_path):
    outside = tmp_path / "picked.png"
    make_png(outside)
    assert bpy.ops.mrelay.sheet_new(image=str(outside), columns=1) == {"FINISHED"}
    copies = list((Path(enabled.project_root) / "jobs").glob("*/input.png"))
    assert len(copies) == 1 and copies[0].is_file()


def test_agent_sheet_outside_project_is_confined(enabled, tmp_path):
    outside = tmp_path / "agent.png"
    make_png(outside)
    before = len(bpy.data.scenes)
    result = REGISTRY.invoke(
        "sheet.new",
        {"image": str(outside)},
        bpy.context,
        actor="agent",
        project_root=Path(enabled.project_root),
    )
    assert not result.ok and "outside the project folder" in result.message
    assert len(bpy.data.scenes) == before


def test_link_origin_cycle_rejected_in_logic():
    from mrelay.scene import logic

    with pytest.raises(ValueError):
        logic.set_origin({"A": None, "B": "A"}, "A", "B")


def test_link_selected_shares_the_object_and_sets_origin(enabled):
    base = bpy.context.scene
    assert bpy.ops.mrelay.scene_new(name="链接目标") == {"FINISHED"}
    target = bpy.data.scenes["链接目标"]
    obj = bpy.data.objects.new("链接立方", bpy.data.meshes.new("链接立方"))
    base.collection.objects.link(obj)
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    assert bpy.ops.mrelay.scene_link_selected(target="链接目标") == {"FINISHED"}
    assert target.objects.get("链接立方") == obj
    assert target.objects.get("链接立方").data == obj.data
    assert target.get("mr_flow") == base
    assert bpy.ops.mrelay.scene_link_selected(target="链接目标") == {"FINISHED"}
    assert len(target.collection.objects) == 1
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.scene_link_selected(target=base.name)


def test_link_selected_needs_a_selection(enabled):
    assert bpy.ops.mrelay.scene_new(name="空选目标") == {"FINISHED"}
    for other in bpy.context.view_layer.objects:
        other.select_set(False)
    with pytest.raises(RuntimeError):
        bpy.ops.mrelay.scene_link_selected(target="空选目标")


def _has_flow(tree, source, target):
    return any(link.from_node == source and link.to_node == target for link in tree.links)


def test_space_map_sync_keeps_positions_and_planning_links_inert(enabled):
    from mrelay.scene import space_map

    base = bpy.context.scene
    assert bpy.ops.mrelay.scene_new(name="地图子场景") == {"FINISHED"}
    child = bpy.data.scenes["地图子场景"]
    assert bpy.ops.mrelay.scene_link_origin(child=child.name, parent=base.name) == {"FINISHED"}
    result = REGISTRY.invoke("scene.sync_map", {}, bpy.context, actor="human")
    assert result.ok, result.message
    tree = next(t for t in bpy.data.node_groups if t.bl_idname == space_map.TREE)
    assert tree.use_fake_user
    nodes = {n.scene_ref.name: n for n in tree.nodes if n.bl_idname == space_map.NODE}
    assert set(nodes) == {s.name for s in bpy.data.scenes}
    assert _has_flow(tree, nodes[base.name], nodes[child.name])
    nodes[base.name].location = (123, 45)
    tree.links.new(nodes[child.name].outputs[1], nodes[base.name].inputs[1])
    before = len(bpy.data.scenes)
    again = REGISTRY.invoke("scene.sync_map", {}, bpy.context, actor="human")
    assert again.ok
    assert len(bpy.data.scenes) == before
    assert tuple(nodes[base.name].location) == (123, 45)
    assert any(link.to_socket == nodes[base.name].inputs[1] for link in tree.links)
    assert _has_flow(tree, nodes[base.name], nodes[child.name])


def test_open_map_needs_a_window_area(enabled):
    assert not REGISTRY.invoke("scene.open_map", {}, bpy.context, actor="human").ok
