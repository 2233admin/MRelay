# SPDX-License-Identifier: GPL-3.0-only
"""The colour sheet read off a part."""

import numpy as np

from mrelay.vision import palette


def rgb(text):
    return np.array([int(text[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def near(a, b, by=0.02):
    return np.linalg.norm(palette.lab(rgb(a)) - palette.lab(rgb(b))) < by


def painted(rows, size=300):
    layer = np.zeros((size, size, 4))
    layer[20:-20, 20:-20, 3] = 1
    y = 20
    for colour, share in rows:
        deep = round(share * (size - 40))
        layer[y : y + deep, 20:-20, :3] = rgb(colour)
        y += deep
    layer[y:, :, :3] = rgb(rows[-1][0])
    return layer


def test_a_cel_gives_back_the_colours_it_was_painted_with():
    layer = painted([("#CFE0FF", 0.1), ("#5B7FE0", 0.5), ("#3F55B0", 0.25), ("#2A3580", 0.15)])
    rim = layer[..., 3] > 0
    rim[22:-22, 22:-22] = False
    layer[rim, :3] = rgb("#141830")
    got = palette.read(layer)
    (paint,) = got["paints"]
    for tone, colour in {
        "base": "#5B7FE0",
        "shade": "#3F55B0",
        "deep": "#2A3580",
        "light": "#CFE0FF",
    }.items():
        assert near(paint[tone], colour), (tone, paint)
    assert near(got["line"], "#141830")
    assert palette.read(layer) == got


def test_two_paints_on_one_part_are_kept_apart():
    got = palette.read(painted([("#20264A", 0.85), ("#D9A25C", 0.15)]))
    assert [q["share"] > 0.5 for q in got["paints"]] == [True, False]
    assert near(got["paints"][0]["base"], "#20264A") and near(got["paints"][1]["base"], "#D9A25C")


def test_noise_makes_no_colours_and_a_gradient_is_told_from_top_to_bottom():
    noise = np.random.default_rng(3).normal(0, 0.008, (300, 300, 3))
    flat = painted([("#5B7FE0", 1.0)])
    flat[..., :3] = np.clip(flat[..., :3] + noise, 0, 1)
    got = palette.read(flat)
    assert len(got["paints"]) == 1 and set(got["paints"][0]) == {"share", "base"} and "down" not in got
    t = np.linspace(0, 1, 300)[:, None, None]
    flat[..., :3] = rgb("#2A3FA0") * (1 - t) + rgb("#8FC8FF") * t
    down = palette.read(flat)["down"]
    assert near(down[0], "#3A53AE", 0.05) and near(down[-1], "#7DB4F2", 0.05)


def test_the_sheet_shows_every_colour_it_names():
    told = palette.read(painted([("#20264A", 0.8), ("#D9A25C", 0.2)]))
    picture, texts = palette.sheet([("shoe_L", "鞋袜", told)])
    for colour in ("#20264A", "#D9A25C"):
        assert (np.abs(picture - rgb(colour)).max(2) < 0.01).sum() > 1000
        assert any(colour[1:] in q[0] for q in texts) and colour in palette.said(told)


def test_a_white_frill_is_a_paint_of_its_own_and_skin_is_one_paint():
    skirt = palette.read(painted([("#3D3E66", 0.8), ("#C9C2D7", 0.2)]))
    assert len(skirt["paints"]) == 2 and "light" not in skirt["paints"][0] and "down" not in skirt
    skin = palette.read(painted([("#FEEDE6", 0.7), ("#FBD8D0", 0.2), ("#EFC6C1", 0.1)]))
    assert len(skin["paints"]) == 1 and near(skin["paints"][0]["shade"], "#FBD8D0")


def test_the_soft_edge_between_two_paints_is_no_colour():
    mixed = palette.hexed((rgb("#3D3E66") + rgb("#F7F2F8")) / 2)
    got = palette.read(painted([("#3D3E66", 0.7), (mixed, 0.04), ("#F7F2F8", 0.26)]))
    assert [set(q) for q in got["paints"]] == [{"share", "base"}] * 2
