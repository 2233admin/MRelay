"""Locks read off a drawing: their form, how the drawn lines judge them, how they are slid onto the lines."""

import numpy as np

from mrelay.character.groom import strands

LOCK = np.array(
    [[0, 100, 40, 6, 4, 0], [10, 95, 90, 12, 6, 0], [6, 98, 140, 9, 5, 0], [0, 100, 190, 1, 1, 0]], float
)
OTHER = np.add(LOCK, (70, 0, 0, 0, 0, 0))


def drawing(locks, view=strands.FRONT, middle=100, shape=(240, 260)):
    """Lines where the locks have their edges."""
    ink = np.zeros(shape)
    for points in locks:
        fine = strands.rings(points, steps=60)
        for p in strands.rims(fine, view)[0]:
            for dx in (-1, 0, 1):
                x, y = np.rint(np.add(p, (middle + dx, 0))).astype(int).T
                ink[y, x] = 1
    return strands.Lines(ink, middle)


def test_a_lock_goes_through_its_points_and_is_as_wide_as_told():
    r = strands.rings(LOCK, steps=5)
    assert np.allclose(r[::5].mean(1), LOCK[:, :3], atol=1e-6)
    assert np.allclose(np.ptp(r[5, :, 0]), 24, atol=0.6)
    assert np.allclose(np.ptp(r[5, :, 1]), 12, atol=0.6)


def test_the_way_it_faces_turns_the_flat_side():
    turned = LOCK.copy()
    turned[:, 5] = 90
    r = strands.rings(turned, steps=5)
    assert np.ptp(r[5, :, 1]) > 1.8 * np.ptp(r[5, :, 0])


def test_a_lock_is_closed():
    points, faces, uv = strands.tube(strands.rings(LOCK))
    edges = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1], strict=True):
            edges[min(a, b), max(a, b)] = edges.get((min(a, b), max(a, b)), 0) + 1
    assert set(edges.values()) == {2}
    assert len(points) == len(uv)


def test_a_lock_read_beside_its_lines_is_slid_onto_them():
    lines = {strands.FRONT: drawing([LOCK])}
    read = {"name": "a", "points": np.add(LOCK, (7, 0, 0, 0, 0, 0))}
    before = strands.gauge([read], lines)[0]
    points = strands.fitted([read], lines)[0]
    after = strands.gauge([read | {"points": points}], lines)[0]
    assert before[1] > 5 and after[1] < 1.5
    assert np.abs(points[:, 0] - LOCK[:, 0]).max() < 2.5


def test_a_wrong_line_does_not_make_a_lump():
    lines = {strands.FRONT: drawing([LOCK])}
    lines[strands.FRONT].ink[85:100, 124:127] = 1  # a short piece of something else beside it
    points = strands.fitted(
        [{"name": "a", "points": LOCK}], {strands.FRONT: strands.Lines(lines[0].ink, 100)}
    )[0]
    assert np.abs(points[:, :4] - LOCK[:, :4]).max() < 2.5


def test_a_lock_without_lines_stays_and_is_named():
    empty = {strands.FRONT: strands.Lines(np.zeros((240, 260)), 100)}
    lock = {"name": "a", "points": LOCK}
    assert np.array_equal(strands.fitted([lock], empty)[0], LOCK)
    assert strands.gauge([lock], empty)[0][0] == 0


def test_lines_without_a_lock_are_listed():
    lines = {strands.FRONT: drawing([LOCK, OTHER])}
    where = {strands.FRONT: np.ones((240, 260), bool)}
    lock, other = {"name": "a", "points": LOCK}, {"name": "b", "points": OTHER}
    left = strands.unread([lock], lines, where)
    assert left and all(np.mean(told, 0)[0] > 145 for _, _, told in left)
    assert not strands.unread([lock, other], lines, where)


def test_what_lies_behind_has_no_edges():
    behind = {"name": "b", "points": np.add(LOCK * [1, 1, 1, 0.5, 0.5, 1], (0, 40, 0, 0, 0, 0))}
    front = {"name": "a", "points": LOCK}
    lines = {strands.FRONT: drawing([LOCK])}
    assert strands.gauge([front, behind], lines)[1][2] < 0.35 * strands.gauge([behind], lines)[0][2]
