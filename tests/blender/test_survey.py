import json
import struct

import bpy
import numpy as np
import pytest

BONES = {
    "頭": (0, 0.0, 4.65), "首": (0, 0.0, 4.25), "上半身": (0, 0, 3.2), "下半身": (0, 0, 3.0),
    "左腕": (0.56, 0, 3.98), "左ひじ": (1.3, 0, 3.98), "左手首": (1.9, 0, 3.98), "左中指1": (2.2, 0, 3.98),
    "左足": (0.3, 0, 2.3), "左ひざ": (0.29, 0, 1.28), "左足首": (0.29, 0, 0.4),
    "左つま先": (0.29, -0.4, 0.05), "右": (-0.3, 0, 2.3),
}  # fmt: skip


def region(p):
    x, _, z = p
    if x < -0.01 and (z < 2.3 or (z > 3.6 and x < -0.55)):
        return "右"
    if z > 3.65 and x > 0.55:
        return "左腕" if x < 1.3 else "左ひじ" if x < 1.88 else "左手首" if x < 2.1 else "左中指1"
    if z < 2.3:
        return "左足" if z > 1.28 else "左ひざ" if z > 0.4 else "左足首" if z > 0.2 else "左つま先"
    return "首" if z > 4.22 else "上半身" if z > 3.1 else "下半身"


def write_pmx(path, points, owner, faces, materials=0):
    """Smallest valid PMX: utf-16, 4-byte indices, one skin bone per point."""
    text = lambda s: struct.pack("<i", len(b := s.encode("utf-16-le"))) + b  # noqa: E731
    names = list(BONES)
    out = b"PMX " + struct.pack("<f9B", 2.0, 8, 0, 0, 4, 1, 1, 4, 1, 1) + text("t") * 4
    out += struct.pack("<i", len(points))
    for (x, y, z), who in zip(points, owner, strict=True):
        out += struct.pack("<3f3f2fBif", x, z, y, 0, 0, 1, 0, 0, 0, names.index(who), 1.0)
    out += struct.pack("<i", faces.size) + faces.astype("<i4").tobytes() + struct.pack("<ii", 0, materials)
    for _ in range(materials):
        out += text("skin") * 2 + bytes(65) + struct.pack("<bbbBb", -1, -1, 0, 0, -1)
        out += text("") + struct.pack("<i", faces.size)
    out += struct.pack("<i", len(names))
    for name in names:
        x, y, z = BONES[name]
        out += text(name) * 2 + struct.pack("<3fiiH3f", x, z, y, -1, 0, 0, 0, 0, 0)
    path.write_bytes(out)


@pytest.fixture
def run(tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.core.ops import REGISTRY

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    return lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")


def test_survey_reads_the_ratios_of_a_pmx(run, tmp_path):
    run("character.base", height=6.84)
    game = run("character.precision", level="game")
    assert game.ok, game.message
    want = run("character.measure").outputs["ratios"]
    points, owner, faces = [], [], []
    for name in ("Doll.Body", "Doll.Head"):
        mesh = bpy.data.objects[f"Game.{name}"].data
        spots = [tuple(v.co) for v in mesh.vertices]
        for f in mesh.polygons:
            v = [i + len(points) for i in f.vertices]
            faces += [[v[0], v[k], v[k + 1]] for k in range(1, len(v) - 1)]
        points += spots
        owner += ["頭" if name == "Doll.Head" else region(p) for p in spots]
    write_pmx(tmp_path / "ref.pmx", points, owner, np.array(faces))
    before = set(bpy.data.objects.keys())
    result = run("character.survey", file="ref.pmx", head_width=1 / want["head_height"])
    assert result.ok, result.message
    have = result.outputs["ratios"]
    off = {k: have[k] / want[k] - 1 for k in have}
    assert all(abs(v) < 0.12 for v in off.values()), json.dumps(off)
    assert set(bpy.data.objects.keys()) == before
    assert len(result.outputs["leg"]) == 9


def test_game_precision_fits_the_budget_and_keeps_the_shape(run):
    run("character.base", height=1.0)
    result = run("character.precision", level="game", budget=15000)
    assert result.outputs["fits"], result.message
    head, body = bpy.data.objects["Game.Doll.Head"], bpy.data.objects["Game.Doll.Body"]
    assert not head.modifiers and not body.modifiers
    assert {k.name for k in head.data.shape_keys.key_blocks} >= {"eyeBlink", "jawOpen"}
    assert min(v.co.x for v in head.data.vertices) < -0.1
    source = bpy.data.objects["Doll.Body"].evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert body.dimensions.x == pytest.approx(source.dimensions.x, rel=0.02)
    assert not any("Game" in o.name for o in bpy.data.objects if o.modifiers)


def test_a_pmx_comes_back_as_quads(run, tmp_path):
    n = 6
    points = [(x / n, 0.0, 3 + z / n) for z in range(n + 1) for x in range(n + 1)]
    faces = []
    for z in range(n):
        for x in range(n):
            a = z * (n + 1) + x
            faces += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    write_pmx(tmp_path / "net.pmx", points, ["頭"] * len(points), np.array(faces), materials=1)
    result = run("character.quads", file="net.pmx", height=1.0)
    assert result.ok, result.message
    assert result.outputs["quads"] == result.outputs["faces"] == n * n
    assert max(bpy.data.objects[result.outputs["objects"][0]].dimensions) == pytest.approx(1.0, rel=1e-3)
