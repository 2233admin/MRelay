# SPDX-License-Identifier: GPL-3.0-only
"""Eyes painted here, so everything about them is known; no colour may make a difference."""

import numpy as np
import pytest

from mrelay.vision import arcs, iris, twins

SKIN, WHITE, INK = (0.99, 0.88, 0.82), (0.98, 0.98, 0.99), (0.16, 0.08, 0.1)
COLOURS = {
    "blue": (0.25, 0.4, 0.85),
    "gold": (0.85, 0.6, 0.15),
    "pink": (0.85, 0.25, 0.5),
    "green": (0.2, 0.6, 0.35),
}


def face(colour, turn=0.0, apart=90.0, pupil=True):
    """Two eyes at a distance, the head leaning; every pixel is the mean of nine. (picture, both pupils)"""
    middle, c, s = np.array([110.0, 80.0]), np.cos(turn), np.sin(turn)
    y, x = np.indices((160 * 3, 220 * 3)) / 3 + 1 / 6
    u, v = (x - middle[0]) * c + (y - middle[1]) * s, -(x - middle[0]) * s + (y - middle[1]) * c
    p = np.ones((*x.shape, 3)) * SKIN
    for side in (-1, 1):
        a, b = (u - side * apart / 2) / apart, v / apart
        lid = -0.1 + 0.5 * a**2
        low = 0.13 - 43 * a**4
        p[(b > lid) & (b < low) & (np.abs(a) < 0.27)] = WHITE
        ball = (a / 0.14) ** 2 + (b / 0.17) ** 2 < 1
        ball &= (b > lid) & (b < low - 0.005)
        p[ball] = np.array(colour) * 1.1
        p[ball & (b < -0.01)] = np.array(colour) * 0.65  # the shade of the lid
        if pupil:
            p[(a / 0.025) ** 2 + ((b - 0.02) / 0.045) ** 2 < 1] = np.array(colour) * 0.25
        p[(b <= lid) & (b > lid - 0.06 + 0.1 * a**2) & (np.abs(a) < 0.26)] = INK
        p[((a - 0.03) ** 2 + (b + 0.05) ** 2) < 0.018**2] = 1
    p = np.clip(p, 0, 1).reshape(160, 3, 220, 3, 3).mean((1, 3))
    over = np.array([c, s]) * apart / 2
    return p, np.array([middle - over, middle + over]) - 0.5  # whole numbers are the middles of pixels


@pytest.mark.parametrize("turn", [0.0, -0.35])
@pytest.mark.parametrize("name", list(COLOURS))
def test_an_eye_is_measured_whatever_its_colour(name, turn):
    rgb, at = face(COLOURS[name], turn)
    down = np.array([-np.sin(turn), np.cos(turn)])
    for spot in at:
        got, _, _, masks = iris.read(rgb, spot + np.array([2, -1.5]), turn, 90.0)
        assert abs(got["iris"]["wide"] - 0.28 * 90) < 2
        assert abs((np.array(got["iris"]["centre"]) - spot) @ [np.cos(turn), np.sin(turn)]) < 1
        assert np.hypot(*(got["pupil"]["centre"] - (spot + 0.02 * 90 * down))) < 1.5
        assert len(got["lights"]) == 1 and got["lash"] and masks["white"].any()


def test_the_place_pointed_at_may_be_off():
    rgb, at = face(COLOURS["blue"])
    ones = [iris.read(rgb, at[0] + d, 0.0, 90.0)[0]["iris"] for d in ([0, 0], [4, 0], [-3, 3], [0, -4])]
    assert np.ptp([one["wide"] for one in ones]) < 1.5
    assert np.ptp([one["centre"] for one in ones], axis=0).max() < 1


def test_an_eye_without_a_pupil_says_so():
    for colour in COLOURS.values():
        rgb, at = face(colour, pupil=False)
        assert iris.read(rgb, at[0], 0.0, 90.0)[0]["pupil"] is None


# In shares of the distance between the eyes, from the middle of an eye: a brow, a crease, two points of the
# lash that stand off its outer end.
def brow(a):
    return -0.44 + 0.45 * a**2


def crease(a):
    return -0.215 + 0.5 * a**2


TUFTS = (((0.17, -0.12), (0.22, -0.21)), ((0.215, -0.1), (0.3, -0.155)))


def over(colour, turn=0.0, apart=90.0, strand=False):
    """The same eyes with everything over them. (picture, both pupils, its axes)"""
    size = 230, 220
    down = 60  # more room above
    small, at = face(colour, turn, apart)
    p = np.ones((*size, 3)) * SKIN
    p[down : down + 160] = small
    at = at + np.array([0, down])
    axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    y, x = np.indices((size[0] * 3, size[1] * 3)) / 3 + 1 / 6 - 0.5
    q = np.stack([x, y], 2)
    big = np.repeat(np.repeat(p, 3, 0), 3, 1)
    for side, spot in zip((-1, 1), at, strict=True):
        a, b = np.moveaxis((q - spot) @ axes.T / apart, 2, 0)
        a = a * side
        big[(np.abs(b - crease(a)) < 0.008) & (np.abs(a) < 0.17)] = np.array(SKIN) * 0.72
        big[(np.abs(b - brow(a)) < 0.022) & (np.abs(a) < 0.21)] = np.array(colour) * 0.6
        for root, tip in np.array(TUFTS):
            along = tip - root
            t = ((a - root[0]) * along[0] + (b - root[1]) * along[1]) / (along @ along)
            aside = np.abs((a - root[0]) * along[1] - (b - root[1]) * along[0]) / np.hypot(*along)
            big[(t > -0.3) & (t < 1) & (aside < 0.014 * (1 - t))] = INK
        if strand:  # hair falls over a part of the brow
            big[(np.abs(a - 0.02 - 0.1 * b) < 0.03) & (b < -0.3)] = np.array(colour) * 0.8
    return big.reshape(size[0], 3, size[1], 3, 3).mean((1, 3)), at, axes


@pytest.mark.parametrize(
    ("name", "turn", "strand"),
    [("blue", 0.0, False), ("gold", -0.3, True), ("pink", 0.0, True), ("green", 0.3, False)],
)
def test_what_is_over_the_eye_can_be_built_from_its_numbers(name, turn, strand):
    rgb, at, axes = over(COLOURS[name], turn, 90.0, strand)
    for side, spot in zip((-1, 1), at, strict=True):
        got = iris.read(rgb, spot, turn, 90.0, outer=side)[0]

        def there(p, spot=spot, side=side):
            return (np.asarray(p) - spot) @ axes.T / 90.0 * [side, 1]

        for part, true, half, reach in (("brow", brow, 0.022, 0.21), ("crease", crease, 0.008, 0.17)):
            a, b = there(got[part]["line"]).T
            assert np.abs(b - true(a))[1:-1].max() * 90 < 0.8, part
            assert a[0] < 0.05 - reach and a[-1] > reach - 0.05 and (np.diff(a) > 0).all(), part
            assert abs(np.median(got[part]["thick"]) - 2 * half * 90) < 1.0, part
        # the open eye: the roots of the lashes above, the end of the white below, one corner to the other
        for part, true in (("upper", lambda a: -0.1 + 0.5 * a**2), ("lower", lambda a: 0.13 - 43 * a**4)):
            a, b = there(got[part]["line"]).T
            assert np.abs(b - true(a))[2:-2].max() * 90 < 1.5 and a[0] < -0.18 and a[-1] > 0.18, part
        assert np.allclose(got["upper"]["line"][0], got["lower"]["line"][0], atol=0.6)
        whole = got["iris"]["ellipse"]
        assert abs(whole["wide"] - 25.2) < 1.5 and abs(whole["tall"] - 30.6) < 3
        lash = got["lash"]
        assert there(lash["line"][0])[0] < there(lash["line"][-1])[0]
        # the outermost one may as well be the end of the band
        tips = there([one["tip"] for one in lash["tufts"]] + lash["line"][-1:])
        for _, tip in TUFTS:
            assert np.hypot(*(tips - tip).T).min() * 90 < 2.5


def test_a_face_without_brow_or_crease_says_so():
    rgb, at = face(COLOURS["blue"])
    got = iris.read(rgb, at[0], 0.0, 90.0)[0]
    assert got["brow"] is None and got["crease"] is None and got["lash"]["tufts"] == []


def told(side, stretch=1.0, turn=0.0, brow_seen=(0, 12), bad=0.0):
    """An eye as iris.read tells it, 25 pixels wide, `stretch` times as broad as the other one."""
    axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    spot = np.array([200.0 + 45 * side, 150.0])

    def out(p):
        p = np.asarray(p, float) * 90
        return p * [side * stretch, 1] @ axes + spot

    def band(f, reach, thick, clear=(0, 12), low=0.0):
        a = np.linspace(-reach, reach, 12)
        seen = [clear[0] <= i < clear[1] for i in range(12)]
        y = f(a) + low + np.where(seen, 0, bad)
        return {"line": out(np.stack([a, y], 1)).tolist(), "thick": [thick] * 12, "clear": seen}

    lash = band(lambda a: -0.13 + 0.5 * a**2 + 0.8 * a**3, 0.26, 5.0)
    lash["tufts"] = [
        {"root": out(r).tolist(), "tip": out(t).tolist(), "long": 9.0, "wide": 2.0} for r, t in TUFTS
    ]
    return {
        "iris": {
            "centre": spot.tolist(),
            "wide": 25.0 * stretch,
            "ellipse": {"wide": 25.0 * stretch, "tall": 30.0},
        },
        "lash": lash,
        "crease": band(crease, 0.17, 1.4),
        "brow": band(brow, 0.21, 4.0, brow_seen),
    }


@pytest.mark.parametrize(("stretch", "turn"), [(1.0, 0.0), (1.18, 0.0), (0.9, -0.3)])
def test_one_eye_makes_up_for_what_the_other_does_not_show(stretch, turn):
    # each has a different half of its brow behind hair, and what was guessed there is wrong
    eyes = [told(-1, 1.0, turn, (0, 7), 0.06), told(1, stretch, turn, (5, 12), -0.06)]
    eyes[1]["lash"]["tufts"].append({"root": [260, 130], "tip": [262, 100], "long": 9.0, "wide": 2.0})
    out, drawn = twins.one_of(eyes, turn)
    assert abs(out["narrower"] - stretch) < 0.02 and out["off"]["lash"] < 0.01
    assert len(out["tufts"]) == 2 and [one["eye"] for one in out["lone"]] == ["右"]
    axes = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    for side, wide, shapes in zip((-1, 1), (1.0, stretch), drawn, strict=True):
        for part, true in (("brow", brow), ("crease", crease)):
            p = (shapes[part] - [200 + 45 * side, 150]) @ axes.T / [90 * side * wide, 90]
            assert np.abs(p[:, 1] - true(p[:, 0])).max() * 90 < 0.7, part


def test_a_wink_is_not_averaged_with_an_open_eye():
    shut = told(1)
    line = np.array(shut["lash"]["line"])
    line[:, 1] = 2 * line[:, 1].max() - line[:, 1]  # the arc hangs the other way
    shut["lash"]["line"] = line.tolist()
    assert twins.one_of([told(-1), shut], 0.0) is None
    assert twins.one_of([told(-1)], 0.0) is None


def test_an_iris_cut_by_both_lids_is_still_a_whole_ellipse():
    a = np.linspace(0, 2 * np.pi, 400)
    p = np.stack([50 + 20 * np.cos(a), 60 + 24 * np.sin(a)], 1)
    p = p[(p[:, 1] > 48) & (p[:, 1] < 74)]
    p[::9] += [0, 6]  # a light on the rim, a lash across it
    assert np.allclose(arcs.ellipse(p, 60.0), [50, 60, 20, 24], atol=0.6)


def test_a_lid_is_one_swing_whatever_strays():
    x = np.linspace(0, 100, 60)
    y = 40 * (1 - (x / 50 - 1) ** 2)
    y[50:54] += 60  # a strand of hair
    line = arcs.swing([0, 0], [100, 0], np.stack([x, y], 1), 24, 60)
    assert np.abs(line[:, 1] - 40 * (1 - (line[:, 0] / 50 - 1) ** 2)).max() < 1.5
    turns = np.diff(np.unwrap(np.arctan2(*np.diff(line, axis=0).T[::-1])))
    assert (turns < 1e-6).all()  # it bends one way only: no spike


def test_a_brow_with_an_outline_and_a_paler_middle_is_measured_across_all_of_it():
    from mrelay.vision import lids

    y, x = np.indices((240, 400)).astype(float)
    off = np.abs(y - 100 - 0.0009 * (x - 200) ** 2)
    there = (x > 60) & (x < 340)
    light = np.full(off.shape, 0.94)
    light[there & (off < 9)] = 0.3
    light[there & (off < 6)] = 0.55  # what the outline is filled with
    low, high = np.full(400, 200.0), np.full(400, 20.0)
    brow = lids.across(light, low, high, 130, (0.035 * 130, 0.06 * 130), 0.02)
    inner = slice(1, -1)
    assert np.abs(brow["thick"][inner] - 18).max() < 4
    line = brow["line"][inner]
    assert np.abs(line[:, 1] - 100 - 0.0009 * (line[:, 0] - 200) ** 2).max() < 3
