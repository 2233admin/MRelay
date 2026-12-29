import pytest

from mrelay.lookdev import toon, toon_mtlx


@pytest.mark.parametrize(
    ("names", "part"),
    [
        (("Doll.BrowLash.R", ""), "brow"),
        (("Doll.Iris.L", "Apricot"), "eye"),
        (("Hair.Front",), "hair"),
        (("FaceHair",), "hair"),
        (("Doll.Head",), "face"),
        (("左眼睫毛",), "brow"),
        (("刘海",), "hair"),
        (("BrownCoat",), None),
        (("Cube", "Skin.001"), "skin"),
    ],
)
def test_part_from_names(names, part):
    assert toon.detect_part(*names) == part


def test_presets_set_only_known_sockets():
    known = {*toon_mtlx.COLORS, *toon_mtlx.FLOATS}
    assert set(toon.PRESETS) == set(toon.PARTS)
    assert all(set(toon.preset(p, s)) <= known for p in toon.PARTS for s in toon.STYLES)


def test_linear_rejects_other_spellings():
    assert toon.linear("#FFFFFF") == (1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        toon.linear("red")


def test_materialx_round_trip():
    values = {**toon_mtlx.COLORS, **toon_mtlx.FLOATS, "Head Center": (0.0, 0.5, 1.25), "Rim": 0.123}
    text = toon_mtlx.build(
        [{"name": "A", "values": values, "textures": {"Normal": "textures/n.png"}}], {}, [("/A", "A")]
    )
    assert toon_mtlx.parse(text) == {"A": {"values": values, "textures": {"Normal": "textures/n.png"}}}


def test_parse_refuses_entities_and_other_files():
    for bad in ('<!DOCTYPE x [<!ENTITY a "b">]><materialx/>', "<usd/>", "<materialx"):
        with pytest.raises(ValueError):
            toon_mtlx.parse(bad)
