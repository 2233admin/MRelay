# SPDX-License-Identifier: GPL-3.0-only
"""tools/unity_unpack.py without Unity files: axes, what channels mean, lamps, the sky and pack.json."""

import importlib.util
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("unity_unpack", ROOT / "tools" / "unity_unpack.py")
unpack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unpack)

SPOT = ((1.0, 1.0), (0.0, 0.0))


def _used(*slots):
    return {s: (k, *SPOT) for k, s in enumerate(slots)}


def _flat(*rgba):
    return np.tile(np.array(rgba, np.float32), (2, 2, 1))


def test_axes_are_a_mirror_that_keeps_faces_outward():
    a, b, c = np.array(((0, 0, 0), (0, 1, 0), (1, 0, 0)), float)  # clockwise from -z: Unity's front
    front = np.array((0, 0, -1.0))
    assert np.dot(np.cross(b - a, c - a), front) > 0  # left-handed: this is the back in a right-handed world
    p = unpack.points((a, b, c))
    i, j, k = unpack.triangles((0, 1, 2))[0]
    assert np.dot(np.cross(p[j] - p[i], p[k] - p[i]), unpack.points(front)[0]) > 0
    assert unpack.points((0, 1, 0))[0] == pytest.approx((0, 0, 1))
    assert unpack.points((0, 0, 1))[0] == pytest.approx((0, -1, 0))


def test_a_placed_point_lands_where_the_moved_axes_say():
    half = math.sin(math.pi / 4)
    here = unpack.local_matrix((1, 2, 3), (0, half, 0, half), (2, 1, 1))  # a quarter turn about up
    point = np.array((1.0, 0.5, 0.25, 1))
    assert (here @ point)[:3] == pytest.approx((1.25, 2.5, 1))
    moved = unpack.to_blender(here) @ np.append(unpack.points(point[:3])[0], 1)
    assert moved[:3] == pytest.approx(unpack.points((here @ point)[:3])[0])


def test_one_picture_holds_normal_roughness_and_occlusion():
    floats = {
        "_BaseTextureMapCount": 1,
        "_RoughnessMin": 0.2,
        "_RoughnessMax": 0.6,
        "_OcclusionStrength": 0.5,
    }
    how = unpack.recipe(
        "EndField/SceneLit", floats, {"_BaseColor": (1, 1, 1, 1)}, _used("_BaseColorMap", "_NrmMap")
    )
    out = unpack.cook(
        how, {"_BaseColorMap": _flat(0.5, 0.5, 0.5, 0.25), "_NrmMap": _flat(0.5, 1.0, 0.5, 0.4)}
    )
    assert out["metal"][0, 0] == pytest.approx(0.25)
    assert out["roughness"][0, 0] == pytest.approx(0.4)
    assert out["occlusion"][0, 0] == pytest.approx(0.7)
    assert out["normal"][0, 0] == pytest.approx((0.5, 1.0, 0.5), abs=0.01)
    assert out["base"][0, 0] == pytest.approx((0.5, 0.5, 0.5), abs=1e-3)


def test_three_pictures_keep_metal_and_roughness_apart():
    floats = {"_BaseTextureMapCount": 0, "_OcclusionStrength": 1}
    how = unpack.recipe("EndField/SceneLit", floats, {}, _used("_BaseColorMap", "_NrmMap", "_MROMap"))
    pictures = {
        "_BaseColorMap": _flat(1, 1, 1, 1),
        "_NrmMap": _flat(0.5, 0.5, 0, 1),
        "_MROMap": _flat(0.1, 0.7, 0.3, 1),
    }
    out = unpack.cook(how, pictures)
    assert [round(float(out[k][0, 0]), 3) for k in ("metal", "roughness", "occlusion")] == [0.1, 0.7, 0.3]


def test_glow_brighter_than_white_keeps_its_strength_as_a_number():
    floats = {
        "_BaseTextureMapCount": 1,
        "_EnableEmissiveMap": 1,
        "_EmissiveMaskChannel": 3,
        "_EmissionScale": 2,
    }
    how = unpack.recipe(
        "EndField/SceneLit", floats, {"_EmissiveColor": (4, 2, 0, 1)}, _used("_BaseColorMap", "_NrmMap")
    )
    out = unpack.cook(how, {"_BaseColorMap": _flat(1, 1, 1, 1), "_NrmMap": _flat(0.5, 0.5, 0.5, 1)})
    light = unpack.linear(out["emission"][0, 0]) * out["emission_strength"]
    assert light == pytest.approx((8, 4, 0), rel=0.02)


def test_unitys_standard_shader_is_read_too():
    floats = {"_GlossMapScale": 0.8, "_BumpScale": 1, "_Mode": 1, "_Cutoff": 0.3}
    how = unpack.recipe("Standard", floats, {}, _used("_MainTex", "_BumpMap", "_MetallicGlossMap"))
    # The packed form of Unity: red is white, x sits in alpha.
    pictures = {
        "_MainTex": _flat(1, 1, 1, 0.5),
        "_BumpMap": _flat(1, 0.5, 0.5, 1),
        "_MetallicGlossMap": _flat(0.9, 0, 0, 0.5),
    }
    out = unpack.cook(how, pictures)
    assert out["normal"][0, 0] == pytest.approx((1, 0.5, 0.5), abs=0.01)
    assert out["roughness"][0, 0] == pytest.approx(0.6)
    assert out["metal"][0, 0] == pytest.approx(0.9)
    assert how["cutoff"] == 0.3 and out["alpha"][0, 0] == 0.5


@pytest.mark.parametrize(
    ("floats", "blend"),
    [({"_ColorMask": 0}, "none"), ({"_DstBlend": 0}, "solid"), ({"_DstBlend": 10}, "over"),
     ({"_DstBlend": 10, "_BlendMode": 1}, "add"), ({"_DstBlend": 1}, "add")],
)  # fmt: skip
def test_how_an_effect_meets_what_is_behind_it(floats, blend):
    how = unpack.recipe("EndField/SceneVFX", floats, {}, {})
    assert how["kind"] == "effect" and how["effect"]["blend"] == blend


def _lamp(flag, **cells):
    row = np.zeros((16, 4))
    row[0], row[1], row[11] = (2, 1, 0, flag), (0, 5, 0, 0.1), (0, -1, 0, 0)
    for at, value in cells.items():
        row[int(at[1:])] = value
    return row


def test_lamps_of_a_light_table():
    spot = _lamp(0, c2=(0, 0, 0.5, 10))
    boxed = _lamp(1, c2=(0, 0, 0, 0), c8=(1, 0, 0, 0), c9=(0, 1, 0, 0), c10=(0, 0, 1, 0.5), c11=(0, -1, 0, 1))
    lamps = unpack.light_table([spot, _lamp(1, c2=(0, 0, 7, 0)), _lamp(1, c3=(0, 0, 1, 0)), boxed])
    assert [lamp["type"] for lamp in lamps] == ["spot", "tube", "point"]  # the third is switched off
    assert lamps[0]["place"] == [0, 0, 5] and lamps[0]["aim"] == [0, 0, -1] and lamps[0]["reach"] == 10
    assert lamps[0]["angle"] == pytest.approx(math.radians(120), abs=1e-3) and lamps[0]["color"] == [
        1,
        0.5,
        0,
    ]
    assert lamps[1]["length"] == 7 and "box" not in lamps[1]
    # The box is written for Blender's axes: 1 along Unity's z is -1 along y.
    assert (np.array(lamps[2]["box"]) @ (*unpack.points((0, 0, 1))[0], 1)).tolist() == [0, 0, 1.5]


def test_the_far_hills_stand_where_unity_had_them():
    sky = np.zeros((8, 8, 4), np.float32)
    hills = np.ones((4, 4, 4), np.float32)
    window = (-0.4, 0.4, -0.2, 0.2)  # about Unity's +x
    out = unpack.panorama(sky, None, (hills, hills), (1, 1, 1), (0, 0, 0), window=window, size=(64, 128))
    row, column = np.argwhere(out[..., 0] > 0.5).mean(0)
    # Blender's -X is both ends of the picture, so what lies there is spread evenly about the middle.
    assert (row, column) == pytest.approx((31.5, 63.5)) and out[32, 0, 0] > 0.5 and out[32, 64, 0] == 0


def test_the_picture_of_a_sky_ball_keeps_its_directions():
    lon, lat = (g.ravel() for g in np.meshgrid(np.linspace(-0.45, 0.45, 19), np.linspace(-0.45, 0.45, 13)))
    a, b = lon * 2 * np.pi, lat * np.pi
    ball = 800 * np.stack((np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)), -1)
    uv = np.stack(((0.25 - lon) % 1.0, 0.5 + lat), -1)
    picture = np.zeros((32, 64, 3), np.float32)
    picture[:16, :, 2] = 1  # blue above
    picture[:, 12:20, 0] = 1  # red around u = 0.25: straight along +X
    sky = unpack.dome(ball, uv, picture, (32, 64))
    assert sky[2, 5, 2] == 1 and sky[-2, 5, 2] == 0
    assert sky[10, 32, 0] == 1 and sky[10, 48, 0] == 0  # a Blender world looks along +X in its middle
    assert unpack.dome(ball * (1, 1, 0.2), uv, picture) is None


def test_numbers_of_a_scene_come_with_or_without_a_profile(tmp_path):
    file = tmp_path / "scene.json"
    file.write_text('{"a": 1, "profiles": {"hall": {"b": 2}}}', encoding="utf-8")
    assert unpack.read_mood(f"{file}:hall")["b"] == 2
    with pytest.raises(SystemExit, match="hall"):
        unpack.read_mood(str(file))
    file.write_text('{"a": 1}', encoding="utf-8")
    assert unpack.read_mood(str(file)) == {"a": 1}


def test_pack_lines_are_ones_the_toon_pack_accepts(tmp_path):
    from mrelay.lookdev import toon_pack

    how = {"metal": 0.5, "roughness": ("_NrmMap", "b", 0, 1)}
    files = {"base": "a.png", "normal": "a.png", "roughness": "a.png"}
    line = unpack.entry("M_wall", files, how, {"base": (2.0, 1.0)}, baked=True)
    (tmp_path / "a.png").write_bytes(b"x")
    pack = {"format": "mrelay-toon-pack", "version": 1, "materials": [line]}
    (tmp_path / "pack.json").write_text(json.dumps(pack), encoding="utf-8")
    entry = toon_pack.read(tmp_path)[0]
    assert entry["maps"]["roughness"][1] == "r" and entry["tile"]["base"] == [2.0, 1.0]
    assert entry["values"]["Metal"] == 0.5 and entry["values"]["Shade Tint"] == "#000000"


def test_materials_of_one_name_keep_their_own_pictures(tmp_path):
    pytest.importorskip("PIL")
    (tmp_path / "textures").mkdir()
    done = {}
    black, white = (unpack._save(np.full((2, 2, 3), v), tmp_path, "x_base", done) for v in (0.0, 1.0))
    assert black != white and len(list((tmp_path / "textures").iterdir())) == 2
    assert unpack._save(np.zeros((2, 2, 3)), tmp_path, "y_base", done) == black
    taken = set()
    assert [unpack.own_name(n, taken) for n in ("Wall", "wall", "Wall")] == ["Wall", "wall~2", "Wall~3"]


def test_a_mod_names_itself_and_a_folder_in_use_is_left_alone(tmp_path):
    mod = tmp_path / "a.zipmod"
    with zipfile.ZipFile(mod, "w") as z:
        z.writestr("manifest.xml", "<manifest><guid>x.y</guid><author>someone</author></manifest>")
        z.writestr("abdata/studio/a.unity3d", b"data")
    files, about = unpack.bundles(mod)
    assert files == [("abdata/studio/a.unity3d", b"data")] and about == {"guid": "x.y", "author": "someone"}
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("keep")
    with pytest.raises(SystemExit):
        unpack.unpack(mod, out)
    assert (out / "mine.txt").exists()
