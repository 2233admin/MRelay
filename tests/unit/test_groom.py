import numpy as np
import pytest

from mrelay.character.groom import adopt, operators

MIDDLE = np.array([0.0, 0.302, 5.589])


def tube(x=0.5, rings=8, around=6, closed=False, start=0):
    """A lock hanging down beside the head, the tip a tiny ring."""
    points, faces = [], []
    for r in range(rings):
        t = r / (rings - 1)
        size = 0.002 if r == rings - 1 else 0.12 * (1 - 0.6 * t)
        for a in range(around):
            b = 2 * np.pi * a / around
            points.append([x + size * np.cos(b), -0.9 + 0.3 * size * np.sin(b), 6.2 - 2 * t])
    for r in range(rings - 1):
        for a in range(around):
            b = (a + 1) % around
            faces.append(
                tuple(
                    start + v
                    for v in (r * around + a, r * around + b, (r + 1) * around + b, (r + 1) * around + a)
                )
            )
    if closed:
        faces += [(start, start + 1, start + 2, start + 3), (start, start + 3, start + 4, start + 5)]
    return points, faces


def pair(closed=False):
    a, b = tube(0.5, closed=closed), tube(-0.5, closed=closed, start=48)
    points, faces = np.array(a[0] + b[0]), a[1] + b[1]
    tips, meta, bad = adopt.recognise(points, faces, "刘海", MIDDLE)
    assert not bad
    return points, faces, None, {}, tips, meta


@pytest.mark.parametrize("closed", [False, True])
def test_tubes_become_locks(closed):
    points, _, _, _, tips, meta = pair(closed)
    assert meta["name"] == ["刘海1", "刘海2"] and len(tips) == 12
    for lines in meta["lines"]:
        assert {len(c) for c in lines} == {8}
        assert points[lines[0][0]][2] > points[lines[0][-1]][2]  # from the root down
        middle = points[lines[len(lines) // 2][2]]
        assert middle[1] < -0.9 + 1e-9  # the ridge is on the outer side


def test_strip_becomes_a_lock_and_other_shapes_say_why():
    points = [[x, 0, 5 - r] for r in range(5) for x in (0, 0.1, 0.2)]
    faces = [(r * 3 + c, r * 3 + c + 1, r * 3 + c + 4, r * 3 + c + 3) for r in range(4) for c in range(2)]
    _tips, meta, bad = adopt.recognise(points, faces, "发", MIDDLE)
    assert not bad and [len(c) for c in meta["lines"][0]] == [5, 5, 5]
    *_, bad = adopt.recognise([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [(0, 1, 2)], "发", MIDDLE)
    assert "四边" in bad[0][1]


NEUTRAL = {
    "长度": {"amount": 1},
    "粗细": {"root": 1, "mid": 1, "tip": 1},
    "平顺": {"times": 1},
    **{t: {"amount": 0} for t in ("重力", "卷曲", "成束", "旋转", "变化", "捋顺", "对称")},
    "绕头滑": {"root": 0, "mid": 0, "tip": 0},
}


@pytest.mark.parametrize("tool", list(operators.OPS))
def test_operator(tool):
    x = pair()
    meshes = {"h": x}
    still, _ = operators.run(meshes, {"tool": tool, **NEUTRAL[tool]})
    assert np.abs(still["h"] - x[0]).max() < 1e-9
    moved, said = operators.run(meshes, {"tool": tool, "side": "左"})
    assert said["locks"] == 1
    assert np.abs(moved["h"][48:] - x[0][48:]).max() < 1e-12  # the other side is left alone
    assert np.abs(moved["h"][:6] - x[0][:6]).max() < 1e-12  # the root is nailed down
    ring = moved["h"][42:48]
    assert np.isclose(np.ptp(ring, axis=0).max(), np.ptp(x[0][42:48], axis=0).max(), rtol=0.4)
    assert operators.wrong({"tool": tool}) is None


def test_sliding_with_the_front_held_keeps_the_depth_of_the_turn():
    x = pair()
    op = {"tool": "绕头滑", "side": "左", "from": 0.5}
    turn, _ = operators.run({"h": x}, op)
    held, _ = operators.run({"h": x}, op | {"front": 1})
    half, _ = operators.run({"h": x}, op | {"front": 0.5})
    assert not np.allclose(turn["h"][:, 0], x[0][:, 0])
    assert not np.allclose(held["h"][:, 1], x[0][:, 1])
    np.testing.assert_allclose(held["h"][:, [0, 2]], x[0][:, [0, 2]])
    np.testing.assert_allclose(held["h"][:, 1], turn["h"][:, 1])
    np.testing.assert_allclose(half["h"], (held["h"] + turn["h"]) / 2)
    np.testing.assert_allclose(held["h"][:24], x[0][:24])
    np.testing.assert_allclose(held["h"][48:], x[0][48:])


def test_wrong_values_are_refused():
    assert "幅度" in operators.wrong({"tool": "卷曲", "amount": 9})
    assert "力度" in operators.wrong({"tool": "重力", "amount": "x"})
    assert operators.wrong({"tool": "重力", "from": 2})


def test_a_lock_in_the_middle_is_its_own_other_side():
    points, faces = [], []
    for i, x in enumerate((0.5, 0.25, 0.0, -0.25, -0.5)):
        p, f = tube(x, start=48 * i)
        points, faces = points + p, faces + f
    tips, meta, _ = adopt.recognise(np.array(points), faces, "发", MIDDLE)
    hair = {"h": (np.array(points), faces, None, {}, tips, meta)}
    for to in (1, -1):
        now, said = operators.run(hair, {"tool": "对称", "to": to})
        assert np.abs(now["h"] - np.array(points)).max() < 1e-6 and not said["note"]


def test_a_sheet_that_lost_its_upper_rows_stays_where_it_is():
    x = pair()
    ring = np.asarray(x[5]["at"])[:, 2]
    keep = [n for n, f in enumerate(x[1]) if min(ring[list(f)]) >= 3]
    meta = {**x[5], "split": [(2, 2), (2, 2)], "face": [x[5]["face"][n] for n in keep]}
    cut = x[0], [x[1][n] for n in keep], None, {}, x[4], meta
    now, _ = operators.run({"h": cut}, {"tool": "长度", "amount": 1})
    assert np.abs(now["h"] - x[0]).max() < 1e-9


def test_names_of_two_objects_do_not_meet():
    points, faces = [], []
    for i in range(11):
        p, f = tube(0.3 * i, start=48 * i)
        points, faces = points + p, faces + f
    _, many, _ = adopt.recognise(points, faces, "刘海", MIDDLE)
    _, one, _ = adopt.recognise(*tube(), "刘海1", MIDDLE)
    assert "刘海11" in many["name"] and not set(many["name"]) & set(one["name"])


def test_a_broad_fringe_runs_down_and_not_sideways():
    def ends(points):
        faces = [
            (9 * r + c, 9 * r + c + 1, 9 * r + c + 10, 9 * r + c + 9) for r in range(4) for c in range(8)
        ]
        (lines,) = adopt.recognise(points, faces, "发", MIDDLE)[1]["lines"]
        return np.array(points)[[lines[0][0], lines[0][-1]]]

    root, tip = ends([(x, -1.6, 6 - z) for z in np.linspace(0, 0.8, 5) for x in np.linspace(-0.8, 0.8, 9)])
    assert root[0] == tip[0] and root[2] > tip[2]
    root, tip = ends([(x, -1.6, 6 - z) for z in np.linspace(0, 0.2, 5) for x in np.linspace(-0.8, 0.8, 9)])
    assert root[2] == tip[2]  # a long thin one that sticks out sideways


def height(points, faces, x, y):
    """How high four-sided faces that are straight boxes seen from above stand at one place."""
    for f in faces:
        q = points[list(f)]
        (x0, y0, _), (x1, y1, _) = q.min(0), q.max(0)
        if x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9:
            s, t = np.abs(q[:, 0] - x) / (x1 - x0), np.abs(q[:, 1] - y) / (y1 - y0)
            return ((1 - s) * (1 - t) * q[:, 2]).sum()
    raise AssertionError("a place without a face")


def test_fewer_faces_lie_no_further_off_than_allowed():
    from mrelay.character.groom import reduce

    luck, n, c, less = np.random.default_rng(1), 17, 7, 0
    ids = np.arange(n * c).reshape(n, c)
    faces = [
        tuple(map(int, (ids[r, q], ids[r + 1, q], ids[r + 1, q + 1], ids[r, q + 1])))
        for r in range(n - 1)
        for q in range(c - 1)
    ]
    ring = np.zeros((n * c, 3), int)
    ring[:, 2] = np.repeat(np.arange(n), c)
    u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, c), indexing="ij"))
    for _ in range(8):
        f, g, h, k = luck.uniform(0, 6, 4)
        deep = np.sin((2 + f) * u + g) + np.cos((2 + h) * v + k) + np.sin(4 * u) * np.cos(5 * v)
        points = np.stack([v, 4 * u, 0.02 * deep], 1)
        meta = {"name": ["a"], "face": [0] * len(faces), "lines": [ids.T.tolist()], "at": ring}
        now, quads, *_, report = reduce.reduce({"a": (points, faces, None, {}, [], meta)}, loss=0.01)
        off = [abs(height(now, quads, x, y) - z) for x, y, z in points]
        assert max(off) < 0.0105  # straight up is a little further than the shortest way
        assert report["loss"] <= 0.01
        less += len(quads) < len(faces)
    assert less > 4  # and it does take faces away
