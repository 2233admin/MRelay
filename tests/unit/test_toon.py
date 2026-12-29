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
        (("BrownCoat",), "cloth"),
        (("Cube", "Skin.001"), "skin"),
    ],
)
def test_part_from_names(names, part):
    assert toon.detect_part(*names) == part


@pytest.mark.parametrize(
    "names, part",
    [
        (("阿芙.手套袖口", "Body01_A"), "cloth"),
        (("阿芙.头饰", "Hat01"), "cloth"),
        (("阿芙.丝袜", "Body01"), "cloth"),
        (("Hair_Ribbon",), "cloth"),
        (("阿芙.身体", "Skin01"), "skin"),
        (("手",), "skin"),
        (("金属扣",), "metal"),
    ],
)
def test_clothes_are_not_taken_for_the_body_under_them(names, part):
    assert toon.detect_part(*names) == part


def test_eye_layers_are_told_apart():
    assert toon.eye_layer("afu.Cornea01_A") == {"Clear": 1.0}
    assert "Eye Glow" in toon.eye_layer("afu.Pupil01_A") and "Eye Glow" not in toon.eye_layer("Sclera")
    assert toon.eye_layer("eye shine") == {} == toon.eye_layer("LashShadow")


def test_presets_set_only_known_sockets():
    known = {*toon_mtlx.COLORS, *toon_mtlx.FLOATS, *toon.EXTRAS, *toon.EXTRA_COLORS}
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
