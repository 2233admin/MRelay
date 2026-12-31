import numpy as np
import pytest

from mrelay.character.groom import gauge


def lock(root, end, wide=0.05, thick=0.03, rows=14):
    """A closed lock from `root` to `end`, widest in the middle and pointed."""
    root, end = np.array(root, float), np.array(end, float)
    along = (end - root) / np.linalg.norm(end - root)
    out = root * [1, 1, 0] - [0, 0, 0]
    out = out / (np.linalg.norm(out) + 1e-9)
    side = np.cross(along, out)
    side /= np.linalg.norm(side) + 1e-9
    p, t = [], []
    for k in range(rows):
        s = k / rows
        w = np.sin(np.pi * (0.15 + 0.85 * s)) ** 0.7
        c = root + (end - root) * s
        p += [c + side * wide * w, c + out * thick * w, c - side * wide * w, c - out * thick * w]
        if k:
            a = 4 * (k - 1)
            for i in range(4):
                j = (i + 1) % 4
                t += [(a + i, a + j, a + 4 + j), (a + i, a + 4 + j, a + 4 + i)]
    p.append(end)
    a = 4 * (rows - 1)
    t += [(a + i, a + (i + 1) % 4, len(p) - 1) for i in range(4)] + [(0, 1, 2), (0, 2, 3)]
    return np.array(p), np.array(t)


def head(many=16, wide=0.07):
    """`many` locks round a head whose chin is at 0 and whose crown is at 1."""
    ps, ts, n = [], [], 0
    for a in np.linspace(0, 2 * np.pi, many, endpoint=False) + 0.1:
        way = np.array([np.cos(a), np.sin(a), 0])
        p, t = lock(way * 0.12 + [0, 0, 1.0], way * 0.5 + [0, 0, 0.2], wide)
        ps.append(p)
        ts.append(t + n)
        n += len(p)
    return np.concatenate(ps), np.concatenate(ts)


def face():
    """The front of an egg, looking along -y, with a nose."""
    a, b = np.meshgrid(np.linspace(-1.3, 1.3, 15), np.linspace(-1.5, 1.2, 15))
    p = np.stack(
        [0.33 * np.sin(a) * np.cos(b), -0.4 * np.cos(a) * np.cos(b), 0.4 + 0.4 * np.sin(b)], -1
    ).reshape(-1, 3)
    i = np.arange(15 * 14).reshape(14, 15)[:, :-1].ravel()
    return p, np.concatenate([np.stack([i, i + 1, i + 16], 1), np.stack([i, i + 16, i + 15], 1)])


def body():
    p, t = lock([0.01, 0, -0.2], [0, 0, -6], 0.4, 0.3)
    return p, t


def parts(turn=None, size=1.0, move=(0, 0, 0), hair="hair", skin="face"):
    turn = np.eye(3) if turn is None else np.array(turn, float)
    return [
        (n, p @ turn.T * size + move, t, [n] * len(t))
        for n, (p, t) in ((hair, head()), (skin, face()), ("cloth", body()))
    ]


def test_counts_the_ends_of_the_locks():
    n = gauge.measure(*head(16))
    assert n["ends"] == 16 and n["pieces"] == 16


def test_a_split_file_counts_the_same():
    p, t = head()
    assert gauge.measure(p[t].reshape(-1, 3), np.arange(t.size).reshape(-1, 3))["ends"] == 16


@pytest.mark.parametrize(
    "turn",
    [
        np.eye(3),
        [[1, 0, 0], [0, 0, 1], [0, 1, 0]] @ np.diag([1, -1, 1]),  # y up
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],  # looks the other way
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],  # looks along x
    ],
)
def test_finds_hair_and_which_way_it_stands(turn):
    (p, _), (f, _), told = gauge.find(parts(turn, 7.0, (3, 4, 5)))
    straight, _, _ = gauge.find(parts())
    assert told["head"] == pytest.approx(7, rel=0.15)
    assert np.allclose(p, straight[0], atol=0.03)
    assert f[:, 1].mean() < 0  # the face is in front


def test_names_in_other_languages_and_what_is_not_hair():
    some = parts(hair="髪", skin="顔")
    some.append(("hair shadow", some[0][1] * 3, some[0][2], ["hair shadow"] * len(some[0][2])))
    some.append(("髮飾", some[0][1] * 3, some[0][2], ["髮飾"] * len(some[0][2])))
    assert gauge.find(some)[2]["hair"] == ["髪|髪"]


def test_says_what_is_missing():
    with pytest.raises(ValueError, match="hair="):
        gauge.find(parts(hair="thing"))
    with pytest.raises(ValueError, match="face="):
        gauge.find(parts(skin="thing"))


def test_a_smooth_shell_is_short_of_strokes():
    p, t = face()
    shell = np.concatenate([p, p * [1, -1, 1]]) * 1.1, np.concatenate([t, t + len(p)])
    n = gauge.measure(*shell)
    assert n["strokes"][1] < gauge.DONE["strokes by the face"][0]
    assert "strokes by the face" in [k for k, *_ in gauge.short(n)]


def test_marks_fall_with_every_kind_of_fault():
    p, t = head()
    same = gauge.alike((p, t), (p, t))
    assert same["worst"] == {"outline": 1, "found": 1, "extra": 0} and same["ends_found"] == 1
    slip = gauge.alike((p, t), (p + np.array([0.005, 0.005, 0]), t))
    assert slip["worst"]["found"] > 0.8 and slip["ends_found"] == 1
    deep = gauge.alike((p, t), (p * [1, 1.3, 1], t))  # right from the front, wrong from the side
    assert deep["views"]["front"]["outline"] > 0.95 and deep["worst"]["outline"] < 0.85
    fewer = gauge.alike((p, t), (p, t[: len(t) // 2]))
    assert fewer["ends_found"] == 0.5 and fewer["ends_extra"] == 0
    more = gauge.alike((p, t), head(29))
    assert more["ends_extra"] > 0.3
