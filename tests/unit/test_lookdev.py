import zlib

import numpy as np
import pytest

from mrelay.lookdev import logic, panorama, tiling


def _scene(width, height, seed=0):
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    noise = rng.random((height, width, 3), dtype=np.float32) * 0.2
    rgb = np.clip(0.2 + 0.6 * ramp + noise, 0, 1).astype(np.float32)
    return np.ascontiguousarray(np.broadcast_to(rgb, (height, width, 3)))


def _seam(image):
    return max(
        panorama.seam_error(image), panorama.seam_error(np.ascontiguousarray(image.transpose(1, 0, 2)))
    )


@pytest.mark.parametrize("size", [(48, 48), (40, 64)])
def test_texture_maps_keep_size_and_range(size):
    rgb = _scene(size[1], size[0])
    for kind, expected in (("tile", 1), ("pbr", 5)):
        maps = logic.texture_maps(rgb, kind)
        assert len(maps) == expected
        for name, data, _ in maps:
            assert data.shape[:2] == size, name
            assert float(data.min()) >= 0 and float(data.max()) <= 1, name


def test_tile_seams_close_on_both_axes():
    rgb = _scene(64, 64)
    before = _seam(rgb)
    after = _seam(tiling.close_seams(rgb))
    assert before > 2.0
    assert after < 2.0 and after < before


def test_environment_requires_two_to_one_and_keeps_frame():
    with pytest.raises(ValueError):
        logic.environment_maps(_scene(64, 48))
    ((name, data, color),) = logic.environment_maps(_scene(64, 32))
    assert name == "Environment.png" and color and data.shape == (32, 64, 3)
    assert _seam(data) < 2.0


def test_panorama_resize_and_frame():
    image = _scene(40, 30)
    assert panorama.resize(image, 17, 9).shape == (9, 17, 3)
    assert panorama.to_panorama_frame(image).shape == (30, 60, 3)


def test_roll_is_its_own_inverse_on_even_sizes():
    image = _scene(32, 16)
    assert np.array_equal(tiling.unroll_both(tiling.roll_both(image)), image)


@pytest.mark.parametrize("channels,color", [(4, False), (3, True), (1, False)])
def test_png_round_trip(channels, color):
    rng = np.random.default_rng(1)
    data = (
        rng.random((5, 7, channels), dtype=np.float32)
        if channels > 1
        else rng.random((5, 7), dtype=np.float32)
    )
    raw = logic.encode_png(data, color)
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    chunks, pos = {}, 8
    while pos < len(raw):
        length = int.from_bytes(raw[pos : pos + 4], "big")
        chunks.setdefault(raw[pos + 4 : pos + 8], []).append(raw[pos + 8 : pos + 8 + length])
        pos += 12 + length
    header = chunks[b"IHDR"][0]
    assert int.from_bytes(header[:4], "big") == 7 and int.from_bytes(header[4:8], "big") == 5
    assert (b"sRGB" in chunks) == color
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"][0]), np.uint8).reshape(5, -1)
    assert np.all(rows[:, 0] == 0)
    expected = np.rint(data * 255).astype(np.uint8).reshape(5, -1)
    assert np.array_equal(rows[:, 1:], expected)


@pytest.mark.parametrize("mode", logic.GRADE_MODES)
def test_grade_keeps_size_and_range(mode):
    rgba = np.concatenate((_scene(24, 20), np.full((20, 24, 1), 0.7, np.float32)), axis=2)
    out = logic.grade(rgba, mode, exposure=1.0, saturation=0.5, strength=1.0)
    assert out.shape == rgba.shape and out.dtype == np.float32
    assert float(out.min()) >= 0 and float(out.max()) <= 1


def test_grade_alpha_preserved_except_key():
    rgba = np.concatenate((_scene(24, 20), np.full((20, 24, 1), 0.7, np.float32)), axis=2)
    for mode in ("grade", "line", "gray", "invert"):
        assert np.array_equal(logic.grade(rgba, mode)[..., 3], rgba[..., 3]), mode
    mirrored = logic.grade(rgba, "mirror")
    assert np.array_equal(mirrored[..., 3], rgba[:, ::-1, 3])


def test_key_only_removes_alpha_on_green_pixels():
    rgba = np.zeros((4, 4, 4), np.float32)
    rgba[..., 3] = 1.0
    rgba[0, 0, :3] = (0.1, 0.9, 0.1)
    rgba[1, 1, :3] = (0.5, 0.5, 0.5)
    out = logic.grade(rgba, "key", strength=1.0)
    assert out[0, 0, 3] < 1.0
    assert out[1, 1, 3] == 1.0
    assert np.all(out[..., 3] <= rgba[..., 3])


def test_mirror_is_an_involution():
    rgba = np.concatenate((_scene(9, 5), np.full((5, 9, 1), 0.3, np.float32)), axis=2)
    twice = logic.grade(logic.grade(rgba, "mirror"), "mirror")
    assert np.array_equal(twice, rgba)


def test_relief_grid_indices_are_valid():
    luma = _scene(300, 200)[..., 0]
    verts, faces = logic.relief_grid(luma, 2.0)
    assert len(verts) <= logic.RELIEF_SIDE**2 * 2 and len(faces) > 0
    assert all(0 <= i < len(verts) for face in faces for i in face)


def test_relief_rejects_narrow_image():
    with pytest.raises(ValueError):
        logic.relief_grid(np.zeros((1, 8), np.float32), 1.0)


def test_texture_source_limits():
    logic.check_texture_source(16, 16, 4, False)
    for args in [(15, 64, 4, False), (64, 64, 3, False), (64, 64, 4, True)]:
        with pytest.raises(ValueError):
            logic.check_texture_source(*args)


def _rgba(height, width, seed):
    return np.random.default_rng(seed).random((height, width, 4), dtype=np.float32)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("size", [(16, 16), (24, 40), (33, 17)])
def test_replace_mask_keeps_alpha_and_outside_pixels(seed, size):
    rng = np.random.default_rng(100 + seed)
    h, w = size
    rgba = _rgba(h, w, seed)
    mask = (rng.random((h, w)) < 0.4).astype(np.float32)
    color = logic.parse_color(rng.random(3).tolist())
    out = logic.replace_region(rgba, mask, color)
    assert out.shape == rgba.shape and out.dtype == np.float32
    assert np.array_equal(out[..., 3], rgba[..., 3])
    outside = mask == 0
    assert out[outside].tobytes() == rgba[outside].tobytes()
    inside = mask == 1
    assert np.array_equal(out[inside][:, :3], np.broadcast_to(color, (int(inside.sum()), 3)))


def test_replace_soft_weight_stays_between_source_and_fill():
    rgba = _rgba(20, 20, 7)
    weight = np.linspace(0, 1, 400, dtype=np.float32).reshape(20, 20)
    fill = np.array([0.2, 0.6, 0.9], dtype=np.float32)
    out = logic.replace_region(rgba, weight, fill)
    low = np.minimum(rgba[..., :3], fill)
    high = np.maximum(rgba[..., :3], fill)
    assert (out[..., :3] >= low - 1e-6).all() and (out[..., :3] <= high + 1e-6).all()


def test_replace_image_fill_and_size_checks():
    rgba = _rgba(12, 18, 1)
    weight = np.ones((12, 18), dtype=np.float32)
    image = _rgba(12, 18, 2)[..., :3]
    assert np.array_equal(logic.replace_region(rgba, weight, image)[..., :3], image)
    with pytest.raises(ValueError, match="同尺寸"):
        logic.replace_region(rgba, np.ones((12, 17), dtype=np.float32), image)
    with pytest.raises(ValueError, match="同尺寸"):
        logic.replace_region(rgba, weight, _rgba(12, 17, 3)[..., :3])


@pytest.mark.parametrize("size", [(16, 16), (30, 50)])
def test_brush_core_is_fill_and_outside_is_untouched(size):
    h, w = size
    rgba = _rgba(h, w, 4)
    weight = logic.brush_weight(h, w, 0.4, 0.6, 0.3)
    assert weight.shape == (h, w)
    assert float(weight.min()) >= 0 and float(weight.max()) <= 1
    assert (weight == 1).any() and (weight == 0).any()
    color = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    out = logic.replace_region(rgba, weight, color)
    core, outside = weight == 1, weight == 0
    assert np.array_equal(out[core][:, :3], np.broadcast_to(color, (int(core.sum()), 3)))
    assert out[outside].tobytes() == rgba[outside].tobytes()


def test_brush_rejects_bad_geometry():
    with pytest.raises(ValueError):
        logic.brush_weight(8, 8, 1.5, 0.5, 0.2)
    with pytest.raises(ValueError):
        logic.brush_weight(8, 8, 0.5, 0.5, 0)


def test_parse_color_accepts_hex_and_unit_floats():
    assert np.allclose(logic.parse_color("#ff5214"), [1.0, 0x52 / 255, 0x14 / 255])
    assert np.allclose(logic.parse_color("0.1,0.2,0.3"), [0.1, 0.2, 0.3])
    assert np.allclose(logic.parse_color((0.0, 0.5, 1.0)), [0.0, 0.5, 1.0])
    for bad in ("#abc", "2,0,0", "red", (0.1, 0.2)):
        with pytest.raises(ValueError):
            logic.parse_color(bad)


def _layer_rgba(seed, height=6, width=5, alpha=None):
    rng = np.random.default_rng(seed)
    out = rng.random((height, width, 4), dtype=np.float32)
    if alpha is not None:
        out[..., 3] = alpha
    return out


def test_normal_opacity_zero_keeps_base_and_full_opacity_shows_top():
    base = _layer_rgba(1, alpha=0.6)
    top = _layer_rgba(2, alpha=1.0)
    kept = logic.composite(base, logic.Layer(top, opacity=0.0))
    assert np.allclose(kept, base, atol=1e-6)
    opaque_base = _layer_rgba(3, alpha=1.0)
    shown = logic.composite(opaque_base, logic.Layer(top, opacity=1.0))
    assert np.allclose(shown[..., :3], top[..., :3], atol=1e-6)
    assert np.allclose(shown[..., 3], 1.0)


def test_multiply_with_white_is_identity_on_opaque_base():
    base = _layer_rgba(4, alpha=1.0)
    white = np.ones((6, 5, 4), dtype=np.float32)
    out = logic.composite(base, logic.Layer(white, blend="multiply"))
    assert np.allclose(out, base, atol=1e-6)


def test_screen_with_black_and_overlay_stay_in_range():
    base = _layer_rgba(5, alpha=1.0)
    black = np.zeros((6, 5, 4), dtype=np.float32)
    black[..., 3] = 1.0
    assert np.allclose(
        logic.composite(base, logic.Layer(black, blend="screen"))[..., :3], base[..., :3], atol=1e-6
    )
    overlaid = logic.composite(base, logic.Layer(_layer_rgba(6, alpha=1.0), blend="overlay"))
    assert overlaid.min() >= 0 and overlaid.max() <= 1


def test_mask_zero_preserves_base_alpha_and_colour():
    base = _layer_rgba(7, alpha=0.4)
    top = _layer_rgba(8, alpha=1.0)
    out = logic.composite(base, logic.Layer(top, mask=np.zeros((6, 5), dtype=np.float32)))
    assert np.allclose(out, base, atol=1e-6)


def test_offset_places_top_and_clips_to_canvas():
    base = _layer_rgba(9, height=4, width=4, alpha=1.0)
    top = _layer_rgba(10, height=3, width=3, alpha=1.0)
    out = logic.composite(base, logic.Layer(top, dx=2, dy=-1))
    assert np.allclose(out[0:3, 0:2], base[0:3, 0:2])
    assert np.allclose(out[0:2, 2:4][..., :3], top[1:3, 0:2][..., :3])
    assert np.allclose(out[3, :], base[3, :])


def test_layer_stack_rejects_bad_inputs():
    base = _layer_rgba(11, alpha=1.0)
    with pytest.raises(ValueError):
        logic.stack([logic.Layer(base, dx=1)])
    with pytest.raises(ValueError):
        logic.composite(base, logic.Layer(base, blend="difference"))
    with pytest.raises(ValueError):
        logic.composite(base, logic.Layer(base, opacity=1.5))
    with pytest.raises(ValueError):
        logic.composite(base, logic.Layer(base, mask=np.zeros((2, 2), dtype=np.float32)))
