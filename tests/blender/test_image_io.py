"""The Studio's pictures without OpenImageIO: Blender's own reader and writer, checked against another one."""

import numpy as np
import pytest

from mrelay.infheart import image_io

own = image_io._own
RNG = np.random.default_rng(3)


@pytest.mark.parametrize("channels", [3, 4])
def test_a_png_comes_back_the_same_and_upright(tmp_path, channels):
    pixels = RNG.integers(0, 256, (7, 11, channels), np.uint8)
    path = tmp_path / "a.png"
    assert own.ImageBuf(pixels).write(str(path), own.UINT8)
    back = own.ImageBuf(str(path))
    assert back.initialized and not back.has_error
    assert (back.spec().width, back.spec().height, back.spec().nchannels) == (11, 7, channels)
    if channels == 3:
        assert (back.get_pixels(own.UINT8) == pixels).all()
    else:  # what is under full transparency need not survive
        assert (back.get_pixels(own.UINT8)[..., 3] == pixels[..., 3]).all()
    image = pytest.importorskip("PIL.Image").open(path)
    assert (np.asarray(image)[..., :3][pixels[..., -1] > 250] == pixels[..., :3][pixels[..., -1] > 250]).all()


def test_jpeg_float_and_what_cannot_be_read(tmp_path):
    grey = np.full((16, 16, 3), 0.5, np.float32)
    assert own.ImageBuf(grey).write(str(tmp_path / "a.jpg"), own.UINT8)
    assert own.ImageBuf(str(tmp_path / "a.jpg")).get_pixels(own.FLOAT) == pytest.approx(grey, abs=0.02)
    (tmp_path / "b.png").write_bytes(b"no picture")
    broken = own.ImageBuf(str(tmp_path / "b.png"))
    assert broken.has_error and not broken.initialized and broken.geterror()
    assert own.ImageInput.open(str(tmp_path / "none.png")) is None and own.geterror()


def test_resizing_keeps_the_mean_and_the_direction():
    ramp = np.repeat(np.linspace(0, 1, 40, dtype=np.float32)[None, :, None], 20, 0).repeat(3, 2)
    small = own.ImageBufAlgo.resize(own.ImageBuf(ramp), roi=own.ROI(0, 10, 0, 5, 0, 1, 0, 3))
    out = small.get_pixels(own.FLOAT)
    assert out.shape == (5, 10, 3) and out.mean() == pytest.approx(0.5, abs=1e-3)
    assert (np.diff(out[0, :, 0]) > 0).all()
    large = own.ImageBuf(own.ImageSpec(80, 40, 3, own.FLOAT))
    assert own.ImageBufAlgo.resize(large, own.ImageBuf(ramp)) and large.get_pixels(own.FLOAT).shape == (
        40,
        80,
        3,
    )
