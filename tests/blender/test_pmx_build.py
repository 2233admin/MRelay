# SPDX-License-Identifier: GPL-3.0-only
"""tools/pmx_build.py on a small made-up character written here byte by byte."""

import importlib.util
import math
import struct
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("pmx_build", ROOT / "tools" / "pmx_build.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def _text(value):
    raw = value.encode("utf-16-le")
    return struct.pack("<i", len(raw)) + raw


def _names(value):
    return _text(value) + _text("")


def _sheet(x):
    """Two triangles in MMD's axes, split along the diagonal as at a UV seam."""
    a, b, c, d = (x, 10, 0), (x + 5, 10, 0), (x + 5, 20, 0), (x, 20, 0)
    return [a, c, b, a, d, c]  # clockwise from the front, as MMD has it


def _write(path, cut=False):
    """A face and a lace collar, a hidden third; bones for an arm, one that copies it, one with IK."""
    out = b"PMX " + struct.pack("<f9B", 2.0, 8, 0, 1, 1, 1, 1, 1, 1, 1)
    out += b"".join(map(_text, ("人形", "doll", "", "")))
    points = _sheet(0) + _sheet(6) + _sheet(12)
    out += struct.pack("<i", len(points))
    for k, (x, y, z) in enumerate(points):
        out += struct.pack("<8f", x, y, z, 0, 0, -1, (x % 6) / 5, (y - 10) / 10) + bytes(16)
        kind = k % 4
        if kind == 0:
            out += struct.pack("<Bb", 0, 1)
        elif kind == 1:
            out += struct.pack("<B2bf", 1, 1, 0, 0.75)
        elif kind == 2:
            out += struct.pack("<B4b4f", 2, 0, 1, -1, -1, 0.5, 0.5, 0, 0)
        else:
            out += struct.pack("<B2bf9f", 3, 0, 1, 1.0, *[0] * 9)
        out += struct.pack("<f", 1)
    out += struct.pack("<i", len(points)) + bytes(range(len(points)))
    out += struct.pack("<i", 1) + _text("tex\\a.png")
    out += struct.pack("<i", 3)
    for name, alpha, picture in (("顏", 1, -1), ("襟", 1, 0), ("顏+", 0, -1)):
        out += _names(name) + struct.pack("<4f7f", 0.8, 0.5, 0.4, alpha, *[0] * 7)
        out += struct.pack("<B5fbbBBB", 1, *[0] * 5, picture, -1, 0, 1, 0) + _text("") + struct.pack("<i", 6)
    bones = (
        ("腰", (0, 10, 0), -1),
        ("腕", (0, 20, 0), 0),
        ("腕捩", (0, 20, 0), 0),
        ("足ＩＫ", (0, 0, 0), -1),
    )
    out += struct.pack("<i", len(bones))
    for name, place, parent in bones:
        turn, solver = name == "腕捩", name == "足ＩＫ"
        flags = 0x100 * turn | 0x20 * solver
        out += _names(name) + struct.pack("<3fbiH3f", *place, parent, 0, flags, 0, 5, 0)
        out += struct.pack("<bf", 1, 0.5) if turn else b""
        # One link with limits and one without: they differ in length.
        out += struct.pack("<bifibB6fbB", 0, 9, 1.0, 2, 1, 1, *[0] * 6, 0, 0) if solver else b""
    out += struct.pack("<i", 3)
    out += _names("笑い") + struct.pack("<BBiB3fB3f", 1, 1, 2, 0, 0, 1, 0, 3, 0, 1, 0)
    out += _names("変色") + struct.pack("<BBibB28f", 1, 8, 1, 0, 0, *[0] * 28)
    out += _names("大笑い") + struct.pack("<BBibf", 1, 0, 1, 0, 2.0)
    out += struct.pack("<i", 1) + _names("表情") + struct.pack("<BiBb", 1, 1, 1, 0)
    out += struct.pack("<i", 7)
    path.write_bytes(out[: len(out) // 2] if cut else out)


@pytest.fixture
def figure(tmp_path):
    (tmp_path / "tex").mkdir()
    image = bpy.data.images.new("a", 8, 8, alpha=True)
    pixels = np.ones((8, 8, 4), np.float32)
    pixels[:, :4, 3] = 0
    image.pixels.foreach_set(pixels.ravel())
    image.file_format, image.filepath_raw = "PNG", str(tmp_path / "tex/a.png")
    image.save()
    bpy.data.images.remove(image)
    _write(tmp_path / "doll.pmx")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    return tmp_path / "doll.pmx"


def _spot(obj, k):
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return shown.matrix_world @ shown.data.vertices[k].co


def test_a_figure_stands_up_with_its_bones_and_seams_closed(enabled, figure):
    rig, objects, notes = tool.build(figure, "plain")
    assert [o.name for o in objects] == ["顏", "襟"]
    assert any("顏+" in n for n in notes) and any("反向动力学 1" in n for n in notes)
    assert any("骨骼和材质表情 1" in n for n in notes) and any("物理刚体 7" in n for n in notes)
    face = objects[0]
    assert len(face.data.vertices) == 4 and len(face.data.polygons) == 2  # six points, two of them twice
    assert face.data.polygons[0].normal.y == pytest.approx(-1)  # looks at the viewer
    assert max(v.co.z for v in face.data.vertices) == pytest.approx(1.6)
    for vertex in face.data.vertices:
        assert sum(g.weight for g in vertex.groups) == pytest.approx(1, abs=1e-3)
    assert rig.data.bones["腕"].parent.name == "腰"


def test_bones_hand_on_their_turn_and_sliders_move_the_face(enabled, figure):
    rig, objects, _ = tool.build(figure, "plain")
    face = objects[0]
    low = min(range(4), key=lambda k: face.data.vertices[k].co.xz.length)
    before = _spot(face, low).z
    rig["笑い"] = 1.0
    rig.update_tag()
    bpy.context.view_layer.update()
    assert _spot(face, low).z == pytest.approx(before + 0.08, abs=1e-4)
    rig["笑い"], rig["大笑い"] = 0.0, 1.0  # made of the other one, twice as strong
    rig.update_tag()
    bpy.context.view_layer.update()
    assert _spot(face, low).z == pytest.approx(before + 0.16, abs=1e-4)
    arm, twist = rig.pose.bones["腕"], rig.pose.bones["腕捩"]
    arm.rotation_mode = "XYZ"
    arm.rotation_euler.z = 1.0
    bpy.context.view_layer.update()
    turned = twist.matrix.to_3x3() @ twist.bone.matrix_local.to_3x3().inverted()
    assert turned.to_quaternion().angle == pytest.approx(0.5, abs=0.02)


def test_toon_knows_the_parts_and_the_line_leaves_the_lace_open(enabled, figure):
    from mrelay.lookdev import toon_ops

    _, objects, notes = tool.build(figure, "toon", parts={"襟": "cloth"})
    assert [o.name for o in objects] == ["脸·顏", "衣服·襟"]
    parts = notes[-1]
    assert "脸·顏=face" in parts and "衣服·襟=cloth" in parts
    for obj, open_ in zip(objects, (False, True), strict=True):
        tree = toon_ops._modifier_values(obj, toon_ops.OUTLINE)["Material"].node_tree
        assert any(n.type == "TEX_IMAGE" for n in tree.nodes) == open_
        assert obj.modifiers[0].type == "ARMATURE"  # the line follows the pose


def test_a_figure_goes_to_the_library_whole(enabled, figure, tmp_path):
    rig, objects, _ = tool.build(figure, "plain")
    tool.shelve(rig, tool.shoot(objects, tmp_path / "a.png", size=(48, 64)), tmp_path)
    whole = rig.users_collection[0]
    assert set(whole.objects) == {rig, *objects} and whole.asset_data and whole.preview.image_size[0] == 192
    assert whole.asset_data.catalog_id in (tmp_path / "blender_assets.cats.txt").read_text(encoding="utf-8")
    assert all(i.packed_file for i in bpy.data.images if i.source == "FILE" and i.users)


def test_names_games_and_mmd_use(enabled):
    names = ["MI_X_Body01", "MI_X_Skin01", "MI_X_Cornea01", "髪", "髮飾", "目影", "白目", "目", "Hat"]
    told = [n.split("·")[0] for n in tool.telling(names)]
    assert told == ["衣服", "MI_X_Skin01", "眼角膜", "头发", "饰品", "眉", "眼白", "眼珠", "Hat"]
    assert tool.telling(["MI_X_Body01"]) == ["MI_X_Body01"]  # no skin apart: it is the skin
    with pytest.raises(ValueError, match="不存在"):
        tool.telling(["a"], {"b": "face"})


def test_cloth_with_an_inside_stays_two_layers():
    points, normals = np.zeros((3, 3), np.float32), np.array([(0, 1, 0), (0, -1, 0), (0, 1, 0)], np.float32)
    assert tool.welded(points, normals, np.arange(3)) == {0: 0, 1: 1, 2: 0}


def test_a_broken_file_is_refused(enabled, figure):
    _write(figure, cut=True)
    with pytest.raises(ValueError):
        tool.build(figure, "plain")
    figure.write_bytes(b"something else entirely")
    with pytest.raises(ValueError, match="不是 PMX"):
        tool.build(figure, "plain")
    assert math.isclose(tool.SCALE, 0.08)
