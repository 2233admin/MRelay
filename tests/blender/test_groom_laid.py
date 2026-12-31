"""A cropped asymmetric cut on unrelated heads, built and inspected through the public operations."""

import json
from collections import Counter

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok, points  # noqa: E402
from test_groom_views import calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


@pytest.fixture
def crop(head, folder):
    calibrated(folder)
    return {
        "扫": {
            "front": [[448, 211, 2], [410, 269, 50], [385, 337, 72], [332, 420, 0]],
            "tips": [[361, 409], [377, 395]],
        },
        "短": {"front": [[449, 216, 2], [496, 272, 61], [505, 335, 42], [490, 365, 0]]},
        "细": {"front": [[412, 224, 3], [399, 275, 21], [387, 333, 25], [364, 374, 0]]},
        "底": {"front": [[415, 213, 4], [398, 276, 87], [390, 339, 95], [374, 388, 0]]},
        "耳": {"right": [[1206, 205, 2], [1225, 284, 76], [1209, 405, 101], [1169, 509, 0]]},
        "后": {"back": [[2000, 211, 3], [2030, 308, 113], [2021, 412, 129], [1975, 483, 0]]},
    }


def plan_for(strokes, **order):
    plan = {k: dict(role="定势", why="短发斜分", over=order.get(k, [])) for k in strokes}
    ok("groom.plan", locks=json.dumps(plan))


def lay(strokes, **more):
    return ok("groom.locks", locks=json.dumps(strokes), look=False, **more).outputs


def check_mesh(obj, count):
    from mrelay.character.groom import sprout, store

    x = store.read(obj)
    assert len(set(sprout.bodies(x[1], len(x[0])))) == count
    edges = Counter((a, b) for f in x[1] for a, b in zip(f, (*f[1:], f[0]), strict=True))
    assert max(edges.values()) == 1
    tips = set(x[4])
    assert all((b, a) in edges or {a, b} <= tips for a, b in edges)
    return x


def test_laid_crop_has_a_lining_independent_solids_and_a_shared_fork(crop):
    from mrelay.character.groom import block, live, under
    from mrelay.character.groom.guide import tree_of

    plan_for(crop, 扫=["底"], 细=["扫"])
    info = lay(crop)
    obj, lining = (bpy.data.objects[info[k]] for k in ("object", "lining"))
    assert lining[under.MARK] == obj.name
    assert not check_mesh(lining, 1)[4]
    x = check_mesh(obj, len(crop))
    assert info["tiers"]["底"] == 0 and info["tiers"]["扫"] == 1 and info["tiers"]["细"] == 2
    _, where, seen = block._start(bpy.context)
    net = block._read(obj, where)
    q = net.lines[net.at("底")]
    assert q.shape[0] == 3
    assert 8 <= q.shape[1] - 1 <= 11
    left, ridge, right = net.points[q]
    width = np.linalg.norm(right - left, axis=1)
    widest = np.argmax(width)
    assert max(width[0], width[-1]) < 0.1 * width[widest]
    assert np.linalg.norm((ridge - (left + right) / 2)[widest]) > 0.06 * width[widest]
    assert len(x[0]) == 2 * len(net.points)
    assert np.linalg.norm(x[0][q[1, widest]] - x[0][q[1, widest] + len(net.points)]) > 0
    a, b, c = [net.lines[i] for i in net.parts("扫")]
    for first, second in ((a, b), (b, c)):
        assert (first[-1, :5] == second[0, :5]).all()
        assert first[-1, -1] != second[0, -1]
    ends = seen["front"].pixels(net.points[[part[1, -1] for part in (a, b, c)]])
    assert np.ptp(ends[:, 0]) > 33

    # Follow a ray through the overlapping fringe, including its underside.
    vertices = where.into(obj, x[0])
    origin = seen["front"].plane([390, 320]) + seen["front"].eye * 5

    def depth(name):
        faces = [f for f, i in zip(x[1], x[5]["face"], strict=True) if i in net.parts(name)]
        hit = tree_of(vertices, faces).ray_cast(origin.tolist(), (-seen["front"].eye).tolist())
        assert hit[0] is not None, name
        return hit[3]

    assert depth("细") < depth("扫") < depth("底")
    initial = points(obj)
    ok("groom.finish", name=obj.name, denser=1, look=False)
    assert len(points(obj)) > len(initial)
    check_mesh(obj, len(crop))
    lay(dict(reversed(crop.items())))
    assert set(live.hair(bpy.context.scene)) == {obj, lining}
    np.testing.assert_allclose(points(obj), initial, atol=1e-5)


def test_long_hair_shares_a_profile_until_one_lock_has_its_own(crop):
    from mrelay.character.groom import block

    long = {"后": {"back": [[2000, 268, 4], [2000, 531, 91], [2000, 760, 110], [2000, 970, 0]]}}
    plan_for(long)
    _, where, seen = block._start(bpy.context)

    def tip(strokes, **kwargs):
        info = lay(strokes, **kwargs)
        obj = bpy.data.objects[info["object"]]
        net = block._read(obj, where)
        return seen["right"].pixels(net.points[net.lines[0][1, -1]])

    default = tip(long)
    assert 1340 < default[0] < 1440 and abs(default[1] - 970) < 2
    shared = json.dumps({"back": {"right": [[1400, 500], [1500, 970]]}})
    common = tip(long, profiles=shared)
    assert common == pytest.approx([1500, 970], abs=30)
    long["后"]["profile"] = {"right": [[1490, 521], [1580, 970]]}
    own = tip(long, profiles=shared)
    assert own[0] - common[0] == pytest.approx(80, abs=2)
    assert own[1] == pytest.approx(970, abs=2)


def test_short_hair_does_not_jump_onto_the_profile_at_the_chin(crop):
    from mrelay.character.groom import block

    head, where, seen = block._start(bpy.context)
    chin = seen["front"].pixels([0, 0, head.bottom])[1]
    plan_for({"鬓": {}})

    def bob(end):
        info = lay(
            {"鬓": {"front": [[420, 211, 3], [498, 347, 82], [530, 460, 86], [525, end, 0]]}},
            profiles=json.dumps({"front": {"right": [[1300, 370], [1420, 680]]}}),
        )
        net = block._read(bpy.data.objects[info["object"]], where)
        return seen["right"].pixels(net.points[net.lines[0][1]])

    before, after = bob(chin - 1), bob(chin + 1)
    np.testing.assert_allclose(before, after, atol=4)


def test_reject_bad_strokes_without_overwriting_an_existing_group(crop, head):
    from mrelay.character.groom import plan

    scene = bpy.context.scene
    scene.pop(plan.KEY, None)

    def reject(strokes, why, **kwargs):
        r = call("groom.locks", locks=json.dumps(strokes), look=False, **kwargs)
        assert not r.ok and why in r.message, r.message

    reject(crop, "groom.plan")
    plan_for(crop, 扫=["底"], 底=["细"], 细=["扫"])
    reject(crop, "over")
    plan_for(crop)
    reject(crop, "换个名字", name=head.name)
    reject({"多": crop["短"]}, "多")
    info = lay(crop)
    obj = bpy.data.objects[info["object"]]
    original = points(obj)
    reject({"短": {"front": [[300, 10, 0], [350, 70, -1]]}}, "宽")
    reject({"短": {"front": [[350, 70, 1], [350, 70, 3]]}}, "重合")
    reject({"短": {**crop["短"], "tips": [[490, 365]]}}, "重合")
    reject({"短": {**crop["短"], "tips": [[345, 478]] * 3}}, "tips")
    reject(crop, "标定", profiles=json.dumps({"side": {"right": [[1200, 260], [1220, 470]]}}))
    reject(crop, "平行", profiles=json.dumps({"front": {"back": [[1990, 210], [1920, 510]]}}))
    reject(crop, "从上向下", profiles=json.dumps({"front": {"right": [[1200, 412], [1280, 310]]}}))
    reject({"短": {"side": [[300, 10, 0], [350, 70, 21]]}}, "标定")
    np.testing.assert_array_equal(points(obj), original)


def test_clay_can_show_only_the_hair_and_the_lining_is_kept(crop, head):
    from mrelay.character.groom import look

    result = call("groom.look", what="CLAY", hair_only=True)
    assert not result.ok and "没有看得见" in result.message
    plan_for(crop)
    info = lay(crop)
    lining = bpy.data.objects[info["lining"]]
    before = points(lining)
    result = call("groom.under", name=info["object"], look=False)
    assert not result.ok and "头皮底" in result.message
    np.testing.assert_array_equal(points(lining), before)
    result = call("groom.look", hair_only=True)
    assert not result.ok and "CLAY" in result.message

    def picture(alone):
        result = ok(
            "groom.look",
            what="CLAY",
            views="front",
            size=300,
            box=json.dumps([100, 100, 700, 700]),
            hair_only=alone,
        )
        return look._sheet(result.outputs["picture"])[:, -300:]

    with_head, alone = picture(False), picture(True)
    background = alone[0, 0]
    assert head.visible_get()
    for row in (0, 300):
        np.testing.assert_allclose(alone[row + 239, 150], background)
        assert np.linalg.norm(with_head[row + 239, 150] - background) > 0.05
        assert np.linalg.norm(alone[row + 100, 150] - background) > 0.05


def test_braid_at_the_temple_keeps_the_drawn_width(crop, head):
    from test_groom_block import hair, sound

    from mrelay.character.groom import block, plan

    bpy.context.scene.pop(plan.KEY, None)
    ok("groom.cap", look=False)
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.3}), look=False)
    ok("groom.finish", denser=1, thick=0.05, look=False)
    _, where, seen = block._start(bpy.context)
    edge = 2000 + 0.42 * head.dimensions.x * where.scale * seen["back"].scale
    line = [[edge, 305, 48], [edge, 364, 48], [edge - 10, 432, 48], [edge - 35, 498, 48]]
    spec = {"from": "后中右", "back": line, "weave": "三股", "turns": 2}
    ok("groom.open", locks=json.dumps({"编": spec}), look=False)
    x = sound()
    v = where.into(hair(), x[0])
    for name in ("编.1", "编.2", "编.3"):
        q = np.array(x[5]["lines"][x[5]["name"].index(name)])
        q = q[:, q[0] >= 0]
        width = np.linalg.norm(v[q[0]] - v[q[2]], axis=1) * seen["back"].scale
        mid = np.median(width[2 * len(width) // 5 : 3 * len(width) // 5])
        assert mid == pytest.approx(0.36 * 48, rel=0.1)
        assert width[-2] < 0.45 * mid


def test_a_lock_drawn_from_the_side_has_a_twin_on_the_other_side(crop, head):
    plan_for(crop, 耳=["底"])
    crop["耳"]["mirror"] = True
    said = lay(crop)
    assert said["tiers"]["耳镜"] == said["tiers"]["耳"]
    from mrelay.character.groom import store

    obj = bpy.data.objects["Hair.叠束"]
    check_mesh(obj, len(crop) + 1)
    x = store.read(obj)
    names, p = x[5]["name"], np.asarray(x[0])
    own, twin = (
        p[np.unique([v for f, k in zip(x[1], x[5]["face"], strict=True) if names[k] == n for v in f])]
        for n in ("耳", "耳镜")
    )
    middle = np.mean([(head.matrix_world @ v.co).x for v in head.data.vertices])
    a, b = own.mean(0), twin.mean(0)
    assert np.allclose(a[1:], b[1:], atol=0.01) and abs(a[0] - middle + b[0] - middle) < 0.02
    assert abs(a[0] - b[0]) > 0.1


def test_steps_do_not_ask_laid_locks_to_be_one_net_or_cut(crop):
    plan_for(crop)
    lay(crop)
    rows = {s["n"]: s for s in ok("groom.steps").outputs["steps"]}
    assert rows[2]["ok"] and rows[3]["ok"], (rows[2], rows[3])
