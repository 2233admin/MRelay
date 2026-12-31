"""A body by its anatomy: the gauge on the doll of the add-on, and the doll led to a drawing of a doll."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import bmesh  # noqa: E402
import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import ok  # noqa: E402

from mrelay.character.ops import ASSETS  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.vision import photo  # noqa: E402

empty, folder = test_groom_author.empty, test_groom_views.folder
TALL, UNIT = 1.6, 0.002


def with_head(p, faces):
    """The body of the doll with an egg of a head on its neck, `TALL` high."""
    faces = faces[(p[faces][:, :, 2] < 4.62).all(1)]  # the neck of the doll is closed
    pairs = np.vstack([faces[:, [k, (k + 1) % 4]] for k in range(4)])
    _, back, times = np.unique(np.sort(pairs, 1), axis=0, return_inverse=True, return_counts=True)
    after = dict(pairs[times[back.ravel()] == 1].tolist())
    loop = [next(iter(after))]
    while after[loop[-1]] != loop[0]:
        loop.append(after[loop[-1]])
    rim = p[loop]
    middle, wide = rim.mean(0), np.ptp(rim[:, 0]) / 2
    turn = np.arctan2(rim[:, 1] - middle[1], rim[:, 0] - middle[0])
    points, made, last = [p], [faces], np.array(loop)
    total = len(p)
    for t in np.r_[0.02, np.linspace(0.06, 0.97, 22)]:
        size = max(wide, 0.42 * np.sqrt(1 - (2 * t - 1) ** 2))
        ring = np.stack([np.cos(turn) * size * 0.85, np.sin(turn) * size - 0.06, 0 * turn + 0.95 * t], 1)
        points.append(ring + middle)
        now = np.arange(total, total + len(loop))
        made.append(np.stack([np.roll(last, -1), last, now, np.roll(now, -1)], 1))
        last, total = now, total + len(loop)
    p, faces = np.vstack(points), np.vstack(made)
    used, faces = np.unique(faces, return_inverse=True)
    p, faces = p[used], faces.reshape(-1, 4)
    p[:, 2] -= p[:, 2].min()
    return p * TALL / p[:, 2].max(), faces


def a_pose(p, angle=48):
    """The doll stands with its arms level: let them down."""
    bend = np.radians(angle) * np.clip((np.abs(p[:, 0]) - 0.12) / 0.09, 0, 1)
    side, z = np.sign(p[:, 0]), p[:, 2] - 1.165
    x = np.abs(p[:, 0]) - 0.165
    arm = np.abs(p[:, 0]) > 0.12
    arm &= p[:, 2] > 1.0
    out = p.copy()
    out[arm, 0] = (side * (0.165 + x * np.cos(bend) + z * np.sin(bend)))[arm]
    out[arm, 2] = (1.165 - x * np.sin(bend) + z * np.cos(bend))[arm]
    return out


def painted(p, faces):
    """(picture, front, side): the body in a grey suit from the front and, facing left, from the side."""
    from mrelay.character import basefit

    tri = basefit.triangles(faces)
    a, b = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    keep = a + b <= 1
    a, b = a[keep], b[keep]
    q = (np.stack([1 - a - b, a, b], 1) @ p[tri]).reshape(-1, 3)
    skin = (np.abs(q[:, 0]) > 0.99 * np.abs(p[:, 0]).max() - 0.13) | (q[:, 2] > 1.36)
    tall, wide = int(TALL / UNIT) + 60, int(2.4 * np.abs(p[:, 0]).max() / UNIT) + 40
    sheet = np.ones((tall, wide + 400, 3))
    row = (tall - 20 - q[:, 2] / UNIT).astype(int)
    for column in (wide // 2 + q[:, 0] / UNIT, wide + 200 + q[:, 1] / UNIT):
        column = column.astype(int)
        sheet[row[~skin], column[~skin]] = [0.55, 0.55, 0.58]
        sheet[row[skin], column[skin]] = [0.95, 0.8, 0.72]
    return sheet, [0, 0, wide, tall], [wide, 0, wide + 400, tall]


@pytest.fixture
def doll(empty):
    with bpy.data.libraries.load(str(ASSETS / "doll.blend")) as (_, into):
        into.objects = ["Doll.Body"]
    (obj,) = into.objects
    p = np.array([v.co for v in obj.data.vertices], float)
    p, faces = with_head(p, np.array([f.vertices[:] for f in obj.data.polygons]))
    level, p = p, a_pose(p)
    bpy.data.objects.remove(obj)
    mesh = bpy.data.meshes.new("Base")
    mesh.from_pydata(p.tolist(), [], faces.tolist())
    obj = bpy.data.objects.new("Base", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return level, p, faces


def stand(p):
    bpy.data.meshes["Base"].vertices.foreach_set("co", p.astype(np.float32).ravel())


def test_gauge_finds_the_same_joints_in_a_and_t(doll):
    level, *_ = doll
    told = ok("character.body_gauge", object="Base").outputs
    j = told["joints"]
    assert told["pose"] == "A"
    assert j["tip"][0] > j["wrist"][0] > j["elbow"][0] > j["shoulder"][0] > 0
    assert j["shoulder"][2] > j["crotch"][2] > j["knee"][2] > j["ankle"][2] > 0
    assert "foot / shin, length" in told["odd"]  # the doll has the feet of a doll
    assert told["tape_cm"]["bust"] > told["tape_cm"]["waist"] > 40
    stand(level)
    other = ok("character.body_gauge", object="Base").outputs
    assert other["pose"] == "T" and other["arm_angle"] > 80
    print(told["ratios"], other["ratios"])
    for name in ("hand / forearm, length", "knee / thigh", "elbow / upper arm", "wrist / forearm"):
        assert other["ratios"][name] == pytest.approx(told["ratios"][name], rel=0.15)


@pytest.mark.parametrize(("drawn_as", "given_as"), [("A", "A"), ("T", "A"), ("A", "T")])
def test_the_doll_takes_the_contours_of_a_drawing(doll, folder, drawn_as, given_as):
    level, p, faces = doll

    def changed(p):
        out = p * [1, 1.08, 1]
        out[:, 0] *= 1 + 0.1 * np.exp(-(((p[:, 2] - 0.72) / 0.1) ** 2))  # wider hips
        out[:, 2] += 0.05 * np.clip(p[:, 2] / 0.65, 0, 1)  # longer legs
        return out * TALL / out[:, 2].max()

    sheet, front, side = painted(changed(level if drawn_as == "T" else p), faces)
    (folder / "sheet.png").write_bytes(photo.encode_png(sheet))
    reading = {"sheet": "sheet.png", "front": front, "side": side, "crown": 40, "height": TALL}
    (folder / "body.json").write_text(json.dumps(reading), encoding="utf-8")
    told = ok("character.body_fit", object="Base", reading="body.json", pose=given_as)
    print(told.message, told.outputs["off_mm"], told.outputs["changed"], told.outputs["joints"])
    made = bpy.data.objects[told.outputs["object"]].data
    assert len(made.vertices) == len(p) and len(made.polygons) == len(faces)
    q, want = np.array([v.co for v in made.vertices]), changed(p)
    body = (np.abs(p[:, 0]) < 0.12) & (p[:, 2] > 0.2) & (p[:, 2] < 1.0)

    def far(a):
        off = (a - want)[body]
        off[:, 1] -= off[:, 1].mean()  # the drawing does not say how far forward she stands
        return 1000 * np.linalg.norm(off, axis=1).mean()

    print("far", far(q), far(p), q[:, 2].max())
    assert q[:, 2].max() == pytest.approx(TALL, abs=0.01)
    assert far(q) < 0.4 * far(p)
    assert (np.ptp(q[:, 0]) > 1.25) == (given_as == "T")


def cut_off(name, level, above):
    """Take away what is above (or below) `level`, leave the cut open, in triangles."""
    bm = bmesh.new()
    bm.from_mesh(bpy.data.objects[name].data)
    away = [v for v in bm.verts if (v.co.z > level) == above]
    bmesh.ops.delete(bm, geom=away, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(bpy.data.objects[name].data)
    bm.free()


def test_a_body_without_a_head_takes_the_drawing_and_the_head_given_to_it(doll, folder):
    _, p, faces = doll
    sheet, front, side = painted(p * [1, 1.08, 1], faces)
    (folder / "sheet.png").write_bytes(photo.encode_png(sheet))
    reading = {"sheet": "sheet.png", "front": front, "side": side, "crown": 40, "height": TALL}
    (folder / "body.json").write_text(json.dumps(reading), encoding="utf-8")
    base = bpy.data.objects["Base"]
    head = bpy.data.objects.new("Face", base.data.copy())
    bpy.context.scene.collection.objects.link(head)
    neck = ok("character.body_gauge", object="Base").outputs["joints"]["neck"][2]
    cut_off("Base", 1.04 * neck, above=True)
    cut_off("Face", 1.02 * neck, above=False)
    values = {"object": "Base", "reading": "body.json"}
    alone = REGISTRY.invoke("character.body_fit", values, bpy.context, actor="human")
    assert not alone.ok and "没有头" in alone.message
    told = ok("character.body_fit", **values, head="Face")
    assert told.outputs["off_mm"]["front view"][0] < 2 and not told.outputs["folded"], told.message
    made = bpy.data.objects[told.outputs["object"]].data
    top = max(v.co.z for v in made.vertices)
    assert top == pytest.approx(
        min(v.co.z for v in head.data.vertices) + 0.012, abs=0.01
    )  # it ends in the head
    assert "heads tall" not in ok("character.body_gauge", object="Base").outputs["style"]
