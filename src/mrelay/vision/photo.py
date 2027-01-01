# SPDX-License-Identifier: GPL-3.0-only
"""Pictures as numbers: rows from the top, colours 0..1 as they are shown. Written, read and lettered without
a window and without any library."""

from __future__ import annotations

import struct
import zlib

import numpy as np

_KIND = {1: 0, 2: 4, 3: 2, 4: 6}  # channels -> the number PNG has for them


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def encode_png(data, color: bool = False, bits: int = 8, level: int = 3, above: bool = False) -> bytes:
    """PNG of 1 to 4 channels, 8 or 16 bits each, without view transforms; ``color`` adds an sRGB chunk.
    ``above`` stores each row as the difference from the one above it: smaller for soft shading."""
    height, width = data.shape[:2]
    channels = 1 if data.ndim == 2 else data.shape[2]
    samples = np.rint(np.clip(data, 0, 1) * (2.0**bits - 1)).astype(f">u{bits // 8}")
    samples = np.frombuffer(samples.tobytes(), np.uint8).reshape(height, -1)
    filtered = np.zeros((height, 1 + samples.shape[1]), dtype=np.uint8)
    filtered[:, 1:] = samples
    if above:
        filtered[1:, 1:] -= samples[:-1]
        filtered[:, 0] = 2
    header = struct.pack(">IIBBBBB", width, height, bits, _KIND[channels], 0, 0, 0)
    out = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
    if color:
        out += _chunk(b"sRGB", b"\x00")
    return out + _chunk(b"IDAT", zlib.compress(filtered.tobytes(), level)) + _chunk(b"IEND", b"")


def srgb(linear):
    """Linear light as it is shown."""
    a = np.maximum(np.asarray(linear, float), 0)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)


def load(path, most=80_000_000):
    """(rows, columns, 4) of a picture file. Blender hands over eight bits as they are stored and anything
    finer as linear light; here both come out as shown."""
    import bpy

    try:
        image = bpy.data.images.load(str(path), check_existing=False)
    except RuntimeError:
        raise ValueError(f"图片打不开：{path}") from None
    try:
        wide, tall = image.size
        if not wide or not tall:
            raise ValueError(f"这个文件不是图片：{path}")
        if wide * tall > most:
            raise ValueError(f"图片太大（{wide}x{tall}），先缩小")
        data = np.empty(wide * tall * 4, np.float32)
        image.pixels.foreach_get(data)
        fine = image.is_float and image.colorspace_settings.name != "Non-Color"
    finally:
        bpy.data.images.remove(image)
    rgba = data.reshape(tall, wide, 4)[::-1].astype(float)
    if fine:
        rgba[..., :3] = srgb(rgba[..., :3]).clip(0, 1)
    return rgba


def on_paper(rgba, paper=1.0):
    """The picture laid on white where one can see through it."""
    return rgba[..., :3] * rgba[..., 3:] + paper * (1 - rgba[..., 3:])


# ---------------------------------------------------------------- lettering
# five rows of three dots, each row a number of three bits
_ROWS = {
    "0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711", "5": "74717", "6": "74757",
    "7": "71122", "8": "75757", "9": "75717", "A": "25755", "B": "65656", "C": "34443", "D": "65556",
    "E": "74647", "F": "74644", "G": "34553", "H": "55755", "I": "72227", "J": "11152", "K": "55655",
    "L": "44447", "M": "57755", "N": "65555", "O": "25552", "P": "65644", "Q": "25563", "R": "65655",
    "S": "34216", "T": "72222", "U": "55557", "V": "55552", "W": "55775", "X": "55255", "Y": "55222",
    "Z": "71247", ".": "00002", "-": "00700",
}  # fmt: skip


def letters(text, size=2):
    """A number or a name in capitals as a mask; there is no font without a window. What it has no letter for
    is left out, and without any letter it is empty."""
    text = "".join(c for c in str(text).upper() if c in _ROWS)
    out = np.zeros((7, 4 * len(text) + 1), bool)
    for k, letter in enumerate(text):
        for row, bits in enumerate(_ROWS[letter]):
            out[row + 1, 4 * k + 1 : 4 * k + 4] = [bool(int(bits) >> b & 1) for b in (2, 1, 0)]
    return np.repeat(np.repeat(out, size, 0), size, 1) if text else np.zeros((0, 0), bool)


def write(picture, x, y, text, colour=(0.0, 0.0, 0.0), size=2, ground=1.0):
    """Letters into a picture, their upper left corner at x, y but never beyond the border, on a white ground
    that is solid (1) or lets the picture through."""
    mask = letters(text, size)
    h, w = mask.shape
    if not h:
        return
    y, x = int(np.clip(y, 0, max(picture.shape[0] - h, 0))), int(np.clip(x, 0, max(picture.shape[1] - w, 0)))
    part = picture[y : y + h, x : x + w]
    part[:] = (1 - ground) * part + ground
    part[mask[: part.shape[0], : part.shape[1]]] = colour
