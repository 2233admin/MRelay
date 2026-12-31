# SPDX-License-Identifier: GPL-3.0-only
"""Pictures in numbers that are not rounded: OpenEXR, scan lines, ZIP. Depth goes in as a float of 32 bits,
colour, normals and masks as halves of 16; a PNG is only for looking at.
Layers are channel names with a dot, as everybody's viewers expect them.
A depth in 8 bits has steps higher than a lock of hair is raised.

Written after the file layout at https://openexr.com/en/latest/OpenEXRFileLayout.html. numpy and zlib only."""

from __future__ import annotations

import struct
import zlib

import numpy as np

ROWS = 16  # that are packed together
KINDS = {"f2": 1, "f4": 2}


def _attribute(name, kind, value):
    return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(value)) + value


def _packed(raw):
    """Low and high bytes apart, each as the difference to the one before, then ZIP; as it was if that is
    not shorter."""
    b = np.frombuffer(raw, np.uint8)
    b = np.r_[b[::2], b[1::2]].astype(np.int16)
    b[1:] = b[1:] - b[:-1] + 128  # the right side is read before it is written
    out = zlib.compress(b.astype(np.uint8).tobytes(), 4)
    return out if len(out) < len(raw) else raw


def encode(channels, comments=""):
    """{name: (rows, columns)} as the bytes of a file. Halves stay halves, everything else is a float.
    `comments` go into its head, where every reader of the format shows them."""
    names = sorted(channels)
    if not names:
        raise ValueError("没有通道")
    if long := [n for n in names if len(n) > 31]:
        raise ValueError(f"通道名最多 31 个字符：{long[0]}")
    planes = {}
    for name in names:
        p = np.asarray(channels[name])
        planes[name] = p.astype("<f2" if p.dtype == np.float16 else "<f4")
    if len({p.shape for p in planes.values()}) != 1:
        raise ValueError("各通道要一样大")
    tall, wide = planes[names[0]].shape
    told = b"".join(
        n.encode() + b"\0" + struct.pack("<iB3xii", KINDS[planes[n].dtype.str[1:]], 0, 1, 1) for n in names
    )
    box = struct.pack("<4i", 0, 0, wide - 1, tall - 1)
    head = (
        b"\x76\x2f\x31\x01"
        + struct.pack("<i", 2)
        + b"".join(
            (
                _attribute("channels", "chlist", told + b"\0"),
                *([_attribute("comments", "string", comments.encode())] if comments else []),
                _attribute("compression", "compression", b"\3"),
                _attribute("dataWindow", "box2i", box),
                _attribute("displayWindow", "box2i", box),
                _attribute("lineOrder", "lineOrder", b"\0"),
                _attribute("pixelAspectRatio", "float", struct.pack("<f", 1)),
                _attribute("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0)),
                _attribute("screenWindowWidth", "float", struct.pack("<f", 1)),
                b"\0",
            )
        )
    )
    blocks = []
    for y in range(0, tall, ROWS):
        rows = range(y, min(y + ROWS, tall))
        body = _packed(b"".join(planes[n][r].tobytes() for r in rows for n in names))
        blocks.append(struct.pack("<ii", y, len(body)) + body)
    at, table = len(head) + 8 * len(blocks), []
    for block in blocks:
        table.append(at)
        at += len(block)
    return head + struct.pack(f"<{len(table)}Q", *table) + b"".join(blocks)


def _head(raw):
    """({name: value} of the head, where it ends)."""
    at, told = 8, {}
    while raw[at]:
        name = raw.index(b"\0", at)
        kind = raw.index(b"\0", name + 1)
        size = struct.unpack("<i", raw[kind + 1 : kind + 5])[0]
        told[raw[at:name].decode()] = raw[kind + 5 : kind + 5 + size]
        at = kind + 5 + size
    return told, at


def notes(raw):
    """The comments in the head of a file."""
    return _head(raw)[0].get("comments", b"").decode()


def decode(raw):
    """What `encode` wrote, and other plain files of the kind (scan lines, one part, ZIP or not packed)."""
    if raw[:4] != b"\x76\x2f\x31\x01" or struct.unpack("<i", raw[4:8])[0] & ~0x400 != 2:
        raise ValueError("只读单个部分、按行存的 OpenEXR")
    told, at = _head(raw)
    rows = {0: 1, 2: 1, 3: ROWS}.get(told["compression"][0])
    if rows is None:
        raise ValueError("只读没压缩或 ZIP 压缩的 OpenEXR")
    left, top, right, low = struct.unpack("<4i", told["dataWindow"])
    tall, wide = low - top + 1, right - left + 1
    if not (0 < tall * wide <= 80_000_000):
        raise ValueError("图的大小不对")
    channels, i, kinds = told["channels"], 0, {1: "<f2", 2: "<f4"}
    planes = {}
    while channels[i]:
        end = channels.index(b"\0", i)
        kind = struct.unpack("<i", channels[end + 1 : end + 5])[0]
        if kind not in kinds or struct.unpack("<ii", channels[end + 9 : end + 17]) != (1, 1):
            raise ValueError("只读浮点、不缩小的通道")
        planes[channels[i:end].decode()] = np.zeros((tall, wide), kinds[kind])
        i = end + 17
    at += 1
    count = -(-tall // rows)
    for start in struct.unpack(f"<{count}Q", raw[at : at + 8 * count]):
        y, size = struct.unpack("<ii", raw[start : start + 8])
        body, y = raw[start + 8 : start + 8 + size], y - top
        here = range(y, min(y + rows, tall))
        full = len(here) * wide * sum(p.itemsize for p in planes.values())
        if size < full:
            b = np.frombuffer(zlib.decompress(body), np.uint8).astype(np.int64)
            b[1:] -= 128
            b = np.cumsum(b).astype(np.uint8)
            mixed = np.empty(full, np.uint8)
            mixed[::2], mixed[1::2] = b[: (full + 1) // 2], b[(full + 1) // 2 :]
            body = mixed.tobytes()
        i = 0
        for r in here:
            for p in planes.values():
                p[r] = np.frombuffer(body, p.dtype, wide, i)
                i += wide * p.itemsize
    return planes


def linear(rgb):
    """Light instead of screen values: what colour is in these files."""
    rgb = np.asarray(rgb, float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float16)
