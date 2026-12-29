# SPDX-License-Identifier: GPL-3.0-only
"""A material pack: a folder of pictures and one pack.json that says which picture does what on which part.

Nothing in it is tied to one game or one artist. Pictures may have any size and depth, and one picture may
hold several masks, one per channel.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re

from ..core.ops import inside
from . import toon, toon_mtlx

FORMAT = ("mrelay-toon-pack", 1)
# Role: (input of the core, what it is, value that goes with it)
FLOATS = {
    "metal": ("Metal", None),
    "roughness": ("Roughness", None),
    "smoothness": ("Roughness", None),
    "occlusion": ("Occlusion", None),
    "shine_mask": ("Shine Mask", None),
    "strand_uv": ("Strand UV", None),
    "lines": ("Line Map", "Line Map Use"),
    "face_mask": ("Face Map Use", None),
    "alpha": ("Alpha", None),
}
COLORS = {"base": "Base Color", "emission": "Emission"}
NORMALS = {"normal": "Normal", "shine_normal": "Shine Normal"}
OTHERS = ("ramp", "shine_ramp", "table", "face_map", "matcap")
ROLES = (*COLORS, *NORMALS, *FLOATS, *OTHERS)


def split(text):
    """'mask.png:g' as the file and its channel, ':-g' for it turned round; without one, the whole picture."""
    file, colon, channels = text.rpartition(":")
    if colon and re.fullmatch("-?[rgba]|[rgba]{2}", channels):
        return file, channels
    return text, ""


def _check_values(values):
    known = {*toon_mtlx.FLOATS, *toon_mtlx.COLORS, *toon.EXTRAS, *toon.EXTRA_COLORS}
    for name, value in values.items():
        if name not in known:
            raise ValueError(f"不认识的参数 {name}")
        color = name in toon_mtlx.COLORS or name in toon.EXTRA_COLORS
        if color:
            toon.linear(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} 要写数字")


def read(path):
    """The entries of a pack, checked, with every picture as (path, channels)."""
    path = path / "pack.json" if path.is_dir() else path
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError:
        raise ValueError(f"找不到 {path}；材质包文件夹里要有 pack.json") from None
    except ValueError as error:
        raise ValueError(f"pack.json 写错了：{error}") from None
    if not isinstance(data, dict) or (data.get("format"), data.get("version")) != FORMAT:
        raise ValueError(f'pack.json 开头要有 "format": "{FORMAT[0]}", "version": {FORMAT[1]}')
    entries = data.get("materials")
    if not isinstance(entries, list) or not entries:
        raise ValueError("pack.json 里没有 materials")
    folder, out = path.parent, []
    for number, entry in enumerate(entries, 1):
        where = f"materials 第 {number} 项"
        try:
            out.append(_entry(entry, folder))
        except ValueError as error:
            raise ValueError(f"{where}：{error}") from None
        except (TypeError, AttributeError, KeyError):
            raise ValueError(f"{where}：格式不对") from None
    return out


def _entry(entry, folder):
    unknown = set(entry) - {"match", "part", "maps", "tile", "linear", "values"}
    if unknown:
        raise ValueError(f"不认识的字段 {'、'.join(sorted(unknown))}")
    match, part = entry.get("match", "*"), entry.get("part")
    if not isinstance(match, str) or (part is not None and part not in toon.PARTS):
        raise ValueError(f"部位只能是 {'、'.join(toon.PARTS)}")
    if match == "*" and part is None:
        raise ValueError("match 和 part 至少写一个")
    maps, tile = {}, entry.get("tile", {})
    for role, text in entry.get("maps", {}).items():
        if role not in ROLES:
            raise ValueError(f"不认识的贴图用途 {role}，可用：{'、'.join(ROLES)}")
        file, channels = split(text)
        found = inside(folder / file, folder)
        if not found.is_file():
            raise ValueError(f"缺少贴图 {file}")
        if role in NORMALS and len(channels) == 1:
            raise ValueError(f"{role} 要写两个通道，比如 {file}:rg，或者不写通道")
        if channels.startswith("-") and role not in FLOATS:
            raise ValueError(f"{role} 不能反转通道")
        if role in FLOATS and len(channels.lstrip("-")) != 1:
            raise ValueError(f"{role} 要写一个通道，比如 {file}:r")
        if role not in NORMALS and role not in FLOATS and role != "face_map" and channels:
            raise ValueError(f"{role} 用整张图，不写通道")
        maps[role] = (found, channels)
    for role, scale in tile.items():
        if role not in maps or role in OTHERS:
            raise ValueError(f"tile 里的 {role} 没有对应的贴图")
        if len(scale) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in scale):
            raise ValueError(f"tile 的 {role} 要写两个数字")
    linear = entry.get("linear", [])
    if not isinstance(linear, list) or not set(linear) <= {"ramp", "shine_ramp", "matcap"} & set(maps):
        raise ValueError("linear 只能写用到的 ramp、shine_ramp、matcap")
    values = entry.get("values", {})
    _check_values(values)
    return {"match": match, "part": part, "maps": maps, "tile": tile, "linear": linear, "values": values}


def pick(entries, part, names):
    """The first entry for a material: by its part and by any of its names."""
    for entry in entries:
        named = any(fnmatch.fnmatch(n.lower(), entry["match"].lower()) for n in names)
        if named and entry["part"] in (None, part):
            return entry
    return None
