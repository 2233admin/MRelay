import numpy as np

from mrelay.asset import even, lap, tips


def ring(around=8, along=6, big=1.0, small=0.25):
    """A closed ring, `along` rungs round it and `around` round its body."""
    u, v = np.meshgrid(
        np.arange(along) * 2 * np.pi / along, np.arange(around) * 2 * np.pi / around, indexing="ij"
    )
    wide = big + small * np.cos(v)
    points = np.stack([wide * np.cos(u), wide * np.sin(u), small * np.sin(v)], -1).reshape(-1, 3)
    at = np.arange(along * around).reshape(along, around)
    on, up = np.roll(at, -1, 0), np.roll(at, -1, 1)
    return points, np.stack([at, on, np.roll(on, -1, 1), up], -1).reshape(-1, 4)


def closed(faces):
    edges = np.sort(np.concatenate([faces[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    return (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_long_slivers_are_seen_and_come_out_square():
    points, faces = ring(around=24, along=6)
    assert not even.read(points, faces)["even"]
    new, net, _ = even.evened(points, faces, 0.2)
    now = even.read(new, net)
    assert now["even"] and now["other"] == 0 and now["middle"] < 1.5
    assert closed(net) and len(np.unique(net)) == len(new)


def test_cut_lines_follow_the_curve():
    points, faces = ring(around=8, along=8)
    at = even.chords(faces)
    new, net, _ = even.split(points, faces, at, np.full(at.max() + 1, 4), sharp={})
    body = np.hypot(np.hypot(new[:, 0], new[:, 1]) - 1, new[:, 2])
    assert abs(body - 0.25).max() < 0.03  # the straight way between would be off by 0.08
    assert closed(net)


def test_a_rim_is_never_folded_into_its_neighbour():
    points, faces = ring(around=8, along=6)
    at = even.chords(faces)
    line = {(int(a), int(b)) for a, b in np.sort(faces[faces[:, 0] % 8 == 0][:, :2], 1)}
    held = {p for e in line for p in e}
    for chord in range(at.max() + 1):
        less = even.fold(points, faces, at, chord, line, dict.fromkeys(line, 1.0))
        if less is None:
            continue
        new, _, hard = less
        kept = np.array([new[p] for e in hard for p in e])
        assert len(hard) >= len(held) - 1
        assert abs(kept[:, 2]).max() < 1e-9  # the outermost ring of the body, where the rim was


def test_the_cage_puts_the_smooth_surface_where_it_was_asked():
    points, faces = ring(around=12, along=16)
    cage = even.caged(points, faces)
    assert abs(even.limit(cage, faces) - points).max() < 1e-4
    assert abs(even.limit(points, faces) - points).max() > 1e-2


def test_what_lies_on_top_lies_on_top_along_its_whole_edge():
    faces = np.array(
        [[i + j * 6, i + 1 + j * 6, i + 7 + j * 6, i + 6 + j * 6] for j in range(3) for i in range(5)]
    )
    height = np.tile([-0.006, -0.002, 0.001, 0.004, 0.009, np.nan], 4)
    assert lap.read(height)["buried"] == 0.4
    rise = lap.lift(height, 0.002, faces)
    assert lap.read(height + rise)["clean"]
    assert rise[height > 0.005].max() < rise[0]  # and it swells there, it does not step


def lock(widths, long=0.3):
    """A flat closed lock that hangs down, as wide as told from its root to its tip."""
    n, a = len(widths), np.arange(8) * 2 * np.pi / 8
    down = np.linspace(0, -long, n)
    rows = [
        np.c_[w / 2 * np.cos(a), w / 10 * np.sin(a), np.full(8, z)] for w, z in zip(widths, down, strict=True)
    ]
    at = np.arange(8 * n).reshape(n, 8)
    faces = np.stack([at[:-1], at[1:], np.roll(at, -1, 1)[1:], np.roll(at, -1, 1)[:-1]], -1).reshape(-1, 4)
    return np.concatenate(rows), faces


def test_a_finger_is_told_from_a_lock_that_narrows():
    s = np.linspace(0, 1, 40)
    drawn = tips.read(*lock(0.05 * np.minimum(1, 1.02 - s)))
    finger = tips.read(*lock(0.05 * np.minimum(1, (1.005 - s) * 14)))
    assert not tips.blunt(drawn) and drawn
    assert tips.blunt(finger)
