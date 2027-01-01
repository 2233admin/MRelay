# SPDX-License-Identifier: GPL-3.0-only
"""Eyes and a ruler for any picture and any mesh: what a picture is made of, how large everything in it is,
how well a model fits it, how near things are, and what goes through what. None of it knows what it looks
at. Every picture is written to the project's log folder and handed back as `picture`."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from . import (
    cards,
    exr,
    eye,
    ink,
    iris,
    palette,
    parcel,
    photo,
    pixels,
    relief,
    see,
    sheaf,
    stack,
    strokes,
    touch,
    tufts,
    twins,
    view,
)

LONG = 900  # the longer side of a picture that is handed back
INK, OURS, BOTH = np.array([0.85, 0.1, 0.1]), np.array([0.1, 0.35, 0.95]), np.array([0.45, 0.75, 0.45])
CORNERS = 512  # as many points as model.step takes for an outline


# ---------------------------------------------------------------- what comes in and goes out
def _names(text, what="对象"):
    """One name, or several as JSON."""
    text = (text or "").strip()
    try:
        got = json.loads(text) if text.startswith("[") else [text]
    except json.JSONDecodeError as error:
        raise ValueError(f"{what}写成一个名字，或者 JSON 数组：{error}") from None
    if not got or not all(isinstance(n, str) and n for n in got):
        raise ValueError(f"{what}写成一个名字，或者 JSON 数组")
    return list(dict.fromkeys(got))


def _objects(context, text):
    out = []
    for name in _names(text):
        obj = context.scene.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise ValueError(f"场景里没有这个网格：{name}")
        out.append(obj)
    return out


def _mesh(context, obj):
    """(points in the world, triangles) as one sees it, with its modifiers."""
    if context.mode.startswith("EDIT"):
        obj.update_from_editmode()
    seen = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = seen.to_mesh()
    try:
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
    finally:
        seen.to_mesh_clear()
    if not len(triangles):
        raise ValueError(f"{obj.name} 没有面")
    into = np.array(seen.matrix_world, float)
    points, triangles = points.reshape(-1, 3) @ into[:3, :3].T + into[:3, 3], triangles.reshape(-1, 3)
    if np.linalg.det(into[:3, :3]) < 0:
        triangles = triangles[:, ::-1]  # mirrored by a negative scale: outside would be inside
    return points, triangles


def _colour(text):
    if not text:
        return None
    try:
        code = text.removeprefix("#")
        return [int(code[i : i + 2], 16) / 255 for i in (0, 2, 4)] if len(code) == 6 else 1 / 0
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"颜色写成 #rrggbb：{text}") from None


def _seen(p):
    """(the picture on white, where the thing is, the places of paper colour inside it)."""
    rgba = photo.load(prefs.project_file(p["picture"]))
    there, holes = see.thing(rgba[..., :3], rgba[..., 3], _colour(p["paper"]))
    if there.sum() < 16:
        raise ValueError("图里只看见底色，没有东西。底色不在边上的话用 paper 告诉它")
    if p["holes"]:
        for hole in holes:
            there = there & ~hole
    return photo.on_paper(rgba), there, holes


def _written(picture, name):

    folder = prefs.log_dir() / "vision"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(photo.encode_png(np.asarray(picture, float), color=True))
    return str(path)


def _numbers(channels, name):
    """The same for numbers that must not be rounded."""
    folder = prefs.log_dir() / "vision"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(exr.encode(channels))
    return str(path)


def _layers(rgb, there, **normals):
    """Colour as light, the mask and every normal, as halves."""
    out = dict(zip("RGB", np.moveaxis(exr.linear(rgb), 2, 0), strict=True)) | {"A": there.astype(np.float16)}
    for name, n in normals.items():
        out |= {f"{name}.{c}": n[..., i].astype(np.float16) for i, c in enumerate("XYZ")}
    return out


def _small(picture, *masks):
    """The picture small enough to be handed back, masks along with it, and by how much it shrank."""
    k = max(int(np.ceil(max(picture.shape[:2]) / LONG)), 1)
    tall, wide = (s // k * k for s in picture.shape[:2])
    cut = picture[:tall, :wide].reshape(tall // k, k, wide // k, k, -1).mean((1, 3))
    return cut, [m[k // 2 : tall : k, k // 2 : wide : k] for m in masks], k


def _box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


# ---------------------------------------------------------------- a picture
def _pieces(p):
    rgb, there, holes = _seen(p)
    number = see.pieces(rgb, there, p["apart"], most=p["most"])
    return rgb, there, holes, number


def _parts(context, p):
    rgb, there, holes, number = _pieces(p)
    told = see.told(rgb, number)
    small, (parts,), k = _small(rgb, number)
    shown = small.copy()
    line = np.zeros(parts.shape, bool)
    line[:-1] |= parts[:-1] != parts[1:]
    line[:, :-1] |= parts[:, :-1] != parts[:, 1:]
    shown[line] = INK
    for one in told:
        x, y = (int(v / k) for v in one["at"])
        photo.write(shown, x - 4, y - 6, one["part"], size=2, ground=0.7)
    empty = [{"box": _box(h), "share": round(float(h.sum() / max(there.sum(), 1)), 4)} for h in holes]
    out = {
        "size": [rgb.shape[1], rgb.shape[0]],
        "box": _box(there),
        "parts": told,
        "holes": empty,
        "picture": _written(np.concatenate([small, shown], 1), f"parts-{Path(p['picture']).stem}.png"),
    }
    more = f"；里面有 {len(holes)} 处和底色一样，当作洞" if holes and p["holes"] else ""
    return Result(True, f"拆出 {len(told)} 块，编号写在图上{more}", out)


def _outline(mask):
    """(the outer edge with no more corners than others take, how far it strays from the pixels)."""
    line, off = pixels.outlines(mask)[0], 0.5
    while len(short := pixels.simple(line, off)) > CORNERS:
        off *= 1.5
    return short, off


def _measure(context, p):
    if p["part"]:
        rgb, _, _, number = _pieces(p)
        mask = number == p["part"]
        if not mask.any():
            raise ValueError(
                f"没有第 {p['part']} 块，一共 {number.max()} 块；编号要和 vision.parts 同样的设置"
            )
    else:
        rgb, mask, _ = _seen(p)
    left, top, right, bottom = _box(mask)
    line, off = _outline(mask)
    share, axis = see.even(mask)
    k = p["height"] / (bottom - top) if p["height"] else 0
    rows = [
        {
            "at": w["at"],
            "y": w["y"],
            "spans": w["spans"],
            "width": sum(b - a for a, b in w["spans"]),
        }
        | ({"units": round(sum(b - a for a, b in w["spans"]) * k, 4)} if k else {})
        for w in see.widths(mask, p["rows"])
    ]
    out = {
        "box": [left, top, right, bottom],
        "wide_to_tall": round((right - left) / (bottom - top), 4),
        "area": int(mask.sum()),
        "even": {"share": round(share, 3), "x": axis},
        "widths": rows,
        "corners": len(line),
        "strays": round(off, 2),
    }
    said = f"宽 {right - left}、高 {bottom - top} 像素，左右对称 {share:.0%}"
    if k:
        out["view"] = {
            "image": Path(p["picture"]).name,
            "origin": "observed",
            "anchor": [axis, bottom],
            "pixels_per_unit": round(1 / k, 4),
            "outline": line.round(1).tolist(),
        }
        said += f"；高 {p['height']:g} 时宽 {(right - left) * k:.4g}。view 可以直接交给 model.step 搭大形"
    small, (m,), z = _small(rgb, mask)
    shown = small * 0.6 + 0.4
    shown[view.edge(m)] = INK
    for w in rows:
        for a, b in w["spans"]:
            shown[min(w["y"] // z, len(shown) - 1), a // z : b // z] = OURS
        photo.write(shown, 0, w["y"] // z - 5, w["width"], size=1.5)
    out["picture"] = _written(shown, f"measure-{Path(p['picture']).stem}.png")
    return Result(True, said, out)


# ---------------------------------------------------------------- a model over a picture
def _given(text):
    """The camera an earlier call has found."""
    try:
        told = {k: float(v) for k, v in json.loads(text).items()}
        return view.View(**told)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("view 写上一次结果里的 outputs.view，原样") from None


def _match(context, p):
    rgb, want, _ = _seen(p)
    corners = np.concatenate([q[t] for q, t in (_mesh(context, o) for o in _objects(context, p["objects"]))])
    tall, wide = want.shape
    others = []
    if p["view"].strip():
        at = _given(p["view"])
        turn = at.turn
    elif p["turn"].strip() in ("", "?"):
        others = view.turned(want, corners, tilt=p["tilt"])
        turn = others[0][0]
    else:
        turn = view.turn_of(p["turn"].strip())
    if not p["view"].strip():
        at, _ = view.placed(want, corners, turn, p["tilt"], 640)
    have = view.outline(at, corners, tall, wide)
    if not have.any():
        raise ValueError("模型不在画面里，view 是别的图上的")
    share, off = view.overlap(want, have), view.apart(want, have)
    height = _box(want)[3] - _box(want)[1]
    out = {
        "turn": turn,
        "view": {"turn": at.turn, "tilt": at.tilt, "scale": at.scale, "x": at.x, "y": at.y},
        "overlap": round(share, 4),
        "pixels": {k: round(off[k], 2) for k in ("mean", "most_95", "most")},
        "of_height": {k: round(off[k] / height, 4) for k in ("mean", "most_95", "most")},
        "spots": off["spots"],
        "other_turns": [[t, round(s, 4)] for t, s in others[1:]],
    }
    small, (a, b), k = _small(rgb, want, have)
    shown = small * 0.5 + 0.5
    shown[a & b] = shown[a & b] * 0.6 + BOTH * 0.4
    shown[a & ~b] = shown[a & ~b] * 0.4 + INK * 0.6
    shown[b & ~a] = shown[b & ~a] * 0.4 + OURS * 0.6
    for n, (x, y, _) in enumerate(off["spots"], 1):
        photo.write(shown, int(x / k) + 3, int(y / k) + 3, n, size=2, ground=0.7)
    out["picture"] = _written(np.concatenate([small, shown], 1), f"match-{Path(p['picture']).stem}.png")
    mean = off["mean"]
    said = [f"从 {turn:g}° 看，重合 {share:.1%}，轮廓平均差 {mean:.1f} 像素（高的 {mean / height:.1%}）"]
    if off["spots"]:
        x, y, d = off["spots"][0]
        said.append(f"最差在 ({x:g}, {y:g})，{'多出' if d > 0 else '缺了'} {abs(d):g} 像素")
    if others and view.placed(want, corners, turn + 90, p["tilt"])[1] > others[0][1] - 0.01:
        said.append("转 90° 轮廓也差不多，角度只当参考")
    elif others[1:] and others[0][1] - others[1][1] < 0.01:
        said.append(f"光看轮廓分不出是 {turn:g}° 还是 {others[1][0]:g}°，知道的话用 turn 说明")
    return Result(True, "；".join(said) + "。红：图上有、模型没有；蓝：模型多出来的", out)


def _depth(context, p):
    rgb, there, _, number = _pieces(p)
    top, left = (slice(a, b) for a, b in zip(_box(there)[1::-1], _box(there)[:1:-1], strict=True))
    near = eye.ask({"picture": rgb})["picture"]
    low, high = np.percentile(near[there], [1, 99])
    level = np.clip((near - low) / max(high - low, 1e-9), 0, 1)
    parts = [
        {"part": one["part"], "colour": one["colour"], "at": one["at"], "near": round(float(m), 3)}
        for one in see.told(rgb, number)
        for m in [np.median(level[number == one["part"]])]
    ]
    parts.sort(key=lambda one: -one["near"])
    shown = np.where(there[..., None], level[..., None] * [1, 1, 1], [0.35, 0.45, 0.6])
    small, _, k = _small(rgb)
    deep, _, _ = _small(shown)
    for one in parts:
        photo.write(deep, one["at"][0] // k - 4, one["at"][1] // k - 6, one["part"], size=2, ground=0.6)
    out = {"parts": parts, "at": [top.start, left.start]}
    out["picture"] = _written(np.concatenate([small, deep], 1), f"depth-{Path(p['picture']).stem}.png")
    out["exr"] = _numbers(
        _layers(rgb, there) | {"Z": near.astype(np.float32)}, f"depth-{Path(p['picture']).stem}.exr"
    )
    order = "、".join(str(one["part"]) for one in parts[:8])
    return Result(True, f"越白越近。由近到远：第 {order} 块。这是看图猜的，只分前后，不当尺寸用", out)


def _window(text, shape, least=16):
    """[left, top, right, bottom] in pixels as somebody wrote it, or the whole picture."""
    tall, wide = shape[:2]
    if not text:
        return 0, 0, wide, tall
    try:
        left, top, right, low = (int(v) for v in json.loads(text))
    except (TypeError, ValueError):
        raise ValueError(f"box 写成 [左, 上, 右, 下]，单位是像素：{text}") from None
    if not (0 <= left <= right - least and right <= wide and 0 <= top <= low - least and low <= tall):
        raise ValueError(f"box 要在图里面（{wide}×{tall}），每边至少 {least} 像素：{text}")
    return left, top, right, low


def _figure(context, p):
    rgba = photo.load(prefs.project_file(p["picture"]))
    rgb = photo.on_paper(rgba)
    left, top, right, low = _window(p["box"], rgb.shape)
    share = np.zeros(rgb.shape[:2])
    share[top:low, left:right] = eye.cut(rgb[top:low, left:right])
    share *= rgba[..., 3]
    share[share < 0.02] = 0
    there = share >= 0.5
    if there.mean() < 1e-4:
        raise ValueError("没认出主体。东西太小就用 box 框近一点；底色干净的图不用抠，直接用 vision.parts")
    out = {"share": round(float(there.mean()), 4), "box": _box(there)}
    stem = Path(p["picture"]).stem
    out["cut"] = _written(np.dstack([see.own_colour(rgb, share), share]), f"cut-{stem}.png")
    small, _, _ = _small(np.dstack([rgb, share]))
    y, x = np.indices(small.shape[:2]) // 12
    squares = np.where((x + y) % 2, 0.8, 0.6)[..., None]
    shown = small[..., :3] * small[..., 3:] + squares * (1 - small[..., 3:])
    out["picture"] = _written(np.concatenate([small[..., :3], shown], 1), f"cut-{stem}-shown.png")
    said = f"主体占画面 {there.mean():.0%}。outputs.cut 是透明底的图，可以直接交给别的 vision 命令"
    return Result(True, said, out)


def _at_once(work, things):
    """[work(thing)], some at the same time: only for what is numbers and files, never for Blender's data."""
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        return list(pool.map(work, things))


def _worst(mask):
    """Where the largest piece of it is; the thin rims that every edge has are left out."""
    core = pixels.shrunk(mask, max(max(mask.shape) // 400, 1))
    found = pixels.parts(core, least=max(mask.size // 20000, 4))
    if not found:
        return None
    y, x = found[0]
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def _stack(context, p, stem=""):
    try:
        given = json.loads(p["layers"])
        given = {n: q if isinstance(q, dict) else {"file": q} for n, q in given.items()}
        if not given or not all(isinstance(q["file"], str) for q in given.values()):
            raise ValueError
        for q in given.values():
            if q.get("inside") and q["inside"] not in given:
                raise ValueError
            if "box" in q:
                q["box"] = [round(v) for v in q["box"]]
                left, top, right, low = q["box"]
                if right <= left or low <= top:
                    raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError(
            'layers 写成 {"名字": "图片", …}，最前面的写在最前；从 vision.window 的小图里拆出来的写 '
            '{"名字": {"file": "图片", "box": [左, 上, 右, 下]}}。'
            '只在另一层里面露出来的（虹膜在眼白里）加 "inside": "那一层的名字"'
        ) from None
    sheet = photo.on_paper(photo.load(prefs.project_file(p["picture"])))
    laid, rows, bare = {}, {}, stack.empty(sheet)
    raw = {name: photo.load(prefs.project_file(q["file"])) for name, q in given.items()}
    windows = {tuple(q["box"]) for q in given.values() if "box" in q}
    windows = {box: stack.window(sheet, box, WINDOW) for box in windows}
    windows = {box: (near, stack.empty(near)) for box, near in windows.items()}

    # to find a place takes seconds: what was found for these very pictures before is taken again
    memory = prefs.log_dir() / "vision" / "places.json"
    try:
        found = json.loads(memory.read_text("utf-8"))
    except (OSError, ValueError):
        found = {}
    whole, keys = prefs.project_file(p["picture"]).read_bytes(), {}
    for name, q in given.items():
        own = prefs.project_file(q["file"]).read_bytes()
        keys[name] = hashlib.sha256(whole + own + repr((PLACES, q.get("box"))).encode()).hexdigest()

    def put(name):
        window = windows.get(tuple(given[name].get("box", ())), (sheet, bare))
        try:
            return stack.laid(stack.clear(raw[name]), *window, found.get(keys[name]))
        except ValueError as error:
            raise ValueError(f"{name}：{error}") from None

    for i, (name, got) in enumerate(zip(given, _at_once(put, given), strict=True)):
        q = given[name]
        laid[name], larger, down, right, meets = got
        found[keys[name]] = [float(larger), int(down), int(right), float(meets)]
        if "box" in q:
            file = _written(laid[name], f"large-{stem or Path(p['picture']).stem}-{i}.png")
            rows[name] = {"large": file, "large_box": q["box"]}
            laid[name] = stack.out_of(laid[name], q["box"], sheet.shape[:2])
        rows[name] = rows.get(name, {}) | {
            "larger": round(float(larger), 4),
            "moved": [right, down],
            "meets": round(meets, 3),
        }
    memory.parent.mkdir(parents=True, exist_ok=True)
    memory.write_text(json.dumps(found), "utf-8")
    done, told, whole, left = stack.stacked(
        laid, sheet, bare, {n: q["inside"] for n, q in given.items() if q.get("inside")}
    )
    stem, channels, bad = stem or Path(p["picture"]).stem, {}, []
    marked = sheet * 0.45 + 0.55
    marked[left] = [1.0, 0.6, 0.0]
    for i, (name, layer) in enumerate(done.items()):
        row, wrong = rows[name], told[name]["where"]
        marked[wrong] = INK
        row |= {k: round(told[name][k], 4) for k in ("seen", "wrong")} | {"wrong_at": _worst(wrong)}
        row["file"] = _written(layer, f"layer-{stem}-{i}.png")
        light = exr.linear(layer[..., :3])
        channels |= {f"{name}.{c}": light[..., k] for k, c in enumerate("RGB")}
        channels[f"{name}.A"] = layer[..., 3].astype(np.float16)
        if row["wrong_at"]:
            bad.append(f"{name} 有 {row['wrong']:.0%} 和原画不同，最大一处 {row['wrong_at']}")
    gap = _worst(left)
    if gap:
        bad.append(f"还有没拆出来的东西，最大一处 {gap}")
    out = {"passed": not bad, "layers": rows, "missing": round(float(left.mean()), 4), "missing_at": gap}
    out["exr"] = _numbers(channels, f"layers-{stem}.exr")
    shown = [_small(q)[0] for q in (sheet, whole, marked)]
    out["picture"] = _written(np.concatenate(shown, 1), f"layers-{stem}.png")
    said = "；".join(bad) if bad else "每层都和原画对得上"
    return Result(True, f"{len(done)} 层放回原位，看得见的地方换回了原画。{said}", out)


def _enlarged(context, p):
    try:
        left, top, right, low = (float(v) for v in json.loads(p["box"]))
        if right - left < 8 or low - top < 8:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("box 写成 [左, 上, 右, 下]，像素") from None
    sheet = photo.on_paper(photo.load(prefs.project_file(p["picture"])))
    ratio = min((1.0, 1.5, 1 / 1.5), key=lambda q: abs(np.log((right - left) / (low - top) / q)))
    wide = max(right - left, (low - top) * ratio)
    tall = wide / ratio
    x, y = (left + right) / 2, (top + low) / 2
    box = [round(x - wide / 2), round(y - tall / 2), round(x + wide / 2), round(y + tall / 2)]
    near = stack.window(sheet, box, WINDOW)
    file = _written(near, f"window-{Path(p['picture']).stem}-{'-'.join(map(str, box))}.png")
    said = f"裁出 {box}，放大到 {near.shape[1]}x{near.shape[0]}。从这张里拆出的层，交回去时带上这个 box"
    return Result(True, said, {"picture": file, "box": box, "larger": round(WINDOW / max(wide, tall), 4)})


def _hair_box(layer):
    """The box round one layer of hair and how many times larger its longest side becomes HAIR_SIDE."""
    y, x = np.nonzero(layer[..., 3] > 0.3)
    if not len(y):
        raise ValueError("这一层是空的")
    edge = round(0.03 * max(np.ptp(y), np.ptp(x))) + 1
    top, left = max(int(y.min()) - edge, 0), max(int(x.min()) - edge, 0)
    cut = layer[top : int(y.max()) + edge + 1, left : int(x.max()) + edge + 1]
    k = HAIR_SIDE / max(cut.shape[:2])
    return cut, k, (left, top)


def _locks(context, p):
    layer = stack.clear(photo.load(prefs.project_file(p["layer"])))
    cut, k, (left, top) = _hair_box(layer)
    size, stem = [round(k * n) for n in cut.shape[:2]], Path(p["layer"]).stem
    large = stack.moved(cut, k, 0, 0, size)
    flat = large[..., :3] * large[..., 3:] + 1 - large[..., 3:]
    out = {"box": [left, top, left + cut.shape[1], top + cut.shape[0]], "larger": round(k, 4)}
    if not p.get("colours") or not p.get("depth"):
        out["cut"] = _written(flat, f"hair-{stem}.png")
        said = (
            "先要两张图：深度图和色图，色图要配着深度图画。python tools/take_apart.py --locks 这张图 文件夹"
        )
        return Result(True, f"这层头发放大到 {size[1]}x{size[0]}。{said}", out)
    half = [round(n / 2) for n in size]  # the maps are no finer than this, and it is four times as fast
    small = stack.moved(cut, k / 2, 0, 0, half)
    there = small[..., 3] > 0.5
    drawn = small[..., :3] * small[..., 3:] + 1 - small[..., 3:]
    maps = []
    for name in ("colours", "depth"):
        q = photo.on_paper(photo.load(prefs.project_file(p[name])))
        if abs(q.shape[1] / q.shape[0] / (size[1] / size[0]) - 1) > 0.03:
            raise ValueError(f"{name} 和这层头发的长宽比不一样")
        q = np.dstack([q, np.ones(q.shape[:2])])
        maps.append(stack.moved(q, half[0] / q.shape[0], 0, 0, half)[..., :3])
    own, borders = tufts.fused(drawn, maps[0], maps[1].mean(2), there)
    shade = strokes.blur(maps[1].mean(2), 0.8)
    rows = []
    for n in range(1, own.max() + 1):
        y, x = np.nonzero(own == n)
        at = [round(float(left + np.median(x) * 2 / k), 1), round(float(top + np.median(y) * 2 / k), 1)]
        near = round(float(np.median(shade[y, x])), 3)
        rows.append({"lock": n, "at": at, "near": near, "share": round(float(len(y) / there.sum()), 4)})
    unsure = [b["locks"] for b in borders if b["sure"] < 0.5]
    numbers = {"lock": own.astype(np.float32), "near": shade.astype(np.float32)}
    out |= {"passed": not unsure, "locks": rows, "borders": borders, "unsure": unsure}
    out["exr"] = _numbers(numbers, f"locks-{stem}.exr")
    edge = np.zeros(own.shape, bool)
    edge[:, 1:] |= own[:, 1:] != own[:, :-1]
    edge[1:] |= own[1:] != own[:-1]
    lined = drawn * 0.45 + 0.55
    lined[edge] = INK
    tint = np.stack([0.5 + 0.45 * np.sin(own * 2.4 + c) for c in (0.0, 2.1, 4.2)], 2)
    tint = np.where(there[..., None], tint, 1.0)
    for row in rows:
        y, x = np.nonzero(own == row["lock"])
        i = np.argmin((y - np.median(y)) ** 2 + (x - np.median(x)) ** 2)
        photo.write(tint, int(x[i]) - 6, int(y[i]) - 7, str(row["lock"]))
    shown = [drawn, np.repeat(maps[1].mean(2)[..., None], 3, 2), tint, lined]
    out["picture"] = _written(np.concatenate(shown, 1), f"locks-{stem}.png")
    said = f"，{len(unsure)} 处谁压着谁说不准：{unsure[:6]}" if unsure else ""
    return Result(True, f"分出 {len(rows)} 束，{len(borders)} 条边界{said}", out)


def _kept(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _told(path):
    """What an agent wrote about a character: its pictures, by view and part under the common names."""
    try:
        told = json.loads(prefs.project_file(path).read_text("utf-8"))
        assert re.fullmatch("[a-z][a-z0-9]*", told["id"]) and told["views"]
        views = {}
        for name, given in told["views"].items():
            row = dict(given)
            assert row["picture"] and row["by"] in BY
            for kind in ("layers", "hair"):
                row[kind] = {parcel.part(n): q for n, q in (row.get(kind) or {}).items()}
            if row.get("mirror_of"):
                row["mirror_of"] = parcel.view(row["mirror_of"])
                assert not row["layers"] and not row["hair"] and row["mirror_of"] in views
            assert set(row["hair"]) <= set(row["layers"])
            views[parcel.view(name)] = row
    except (AssertionError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        raise ValueError(
            '表要写成 {"id": 小写英文名, "name": 名字, "source": 来源和许可, '
            '"views": {"正面": {"picture": 图, '
            '"by": "原画" 或 "补画", "layers": {零件: 图}, '
            '"hair": {头发零件: {"colours": 图, "depth": 图}}}}}，'
            "最前面的零件写在最前；头发零件必须也在 layers 里；"
            '整张图里裁出来的加 "cut_from": {"picture": 整张, '
            '"at": [左, 上], "larger": 放大几倍}；没单独拆的侧面可以写 "mirror_of": "左侧"'
        ) from None
    except OSError:
        raise ValueError(f"表打不开：{path}") from None
    return told | {"views": views}


def _in_sheet(box, cut):
    """A box of the picture, in the sheet the picture was cut from."""
    if not cut:
        return None
    (x, y), k = cut["at"], cut.get("larger", 1)
    return [round(q / k + d, 2) for q, d in zip(box, (x, y, x, y), strict=True)]


def _parts_out(told, side, given, done, place, home):
    """Every part of a view under its name and at the common size; ({name: facts}, the frame, how far the
    picture made again out of them is from the drawing)."""
    sheet = photo.on_paper(photo.load(prefs.project_file(given["picture"])))
    layers = {n: photo.load(q["file"]) for n, q in done["layers"].items()}
    base = "face" if side in parcel.FACES else "head"
    if base not in layers and side in parcel.FACES:
        raise ValueError(
            f"{parcel.VIEWS[side]}要有脸底（face）这一件：不带五官、不带脖子的整个头，别的件照它定位置"
        )
    head = layers[base][..., 3] > 0.5 if base in layers else None
    at = parcel.frame(see.thing(sheet)[0], side, head)
    large = {n: photo.load(q["large"]) for n, q in done["layers"].items() if q.get("large")}
    (place / "parts").mkdir(parents=True, exist_ok=True)

    def written(part):
        """The part, or its left and right one, at the common size and as a close-up, each in its file."""
        out, closer = [], {}
        if part in large:  # taken out of a window: there is more to see in it than in the whole picture
            left, top, right, low = done["layers"][part]["large_box"]
            k = max(right - left, low - top) / WINDOW
            closer = parcel.sides(part, large[part], side, (at["middle"] - left) / k)
        for name, layer in parcel.sides(part, layers[part], side, at["middle"]).items():
            picture, box, where = parcel.normal(layer, at)
            piece, frame = (picture, box), layers.get(parcel.INSIDE.get(part))
            if frame is not None:
                shown = stack.within(layer, frame)
                if not (shown[..., 3] > 0.02).any():
                    raise ValueError(
                        f"{parcel.VIEWS[side]}的{parcel.label(name)}不在{parcel.label(parcel.INSIDE[part])}里面："
                        "两件里有一件位置不对，看 check.png，重出那一件"
                    )
                piece = parcel.normal(shown, at)[:2]
            if name in closer:
                shot, square, larger = parcel.close(closer[name])
                square = [round(v * k + d, 2) for v, d in zip(square, (left, top) * 2, strict=True)]
            else:
                shot, square, larger = parcel.close(layer)
            file = f"{told['id']}_{side}_{name}.png"
            (place / "parts" / file).write_bytes(photo.encode_png(picture, color=True))
            close = home / parcel.group(name) / file
            close.parent.mkdir(parents=True, exist_ok=True)
            close.write_bytes(photo.encode_png(shot, color=True))
            row = {
                "label": parcel.label(name),
                "file": file,
                "group": parcel.group(name),
                "close": f"{home.name}/{parcel.group(name)}/{file}",
                "in_front": 0,
                "box_in_picture": box,
                "box_in_sheet": _in_sheet(box, given.get("cut_from")),
                "box_in_figure": where,
                "close_in_picture": square,
                "larger": larger,
                "wrong": done["layers"][part]["wrong"],
            }
            if frame is not None:
                row["inside"] = parcel.INSIDE[part]
            out.append((name, row, piece, shot))
        return out

    rows, pieces, near = {}, [], {}
    for name, row, piece, shot in itertools.chain(*_at_once(written, layers)):
        rows[name] = row | {"in_front": len(rows)}
        pieces.append(piece)
        near[name] = shot
    again = photo.on_paper(parcel.put_back(pieces, sheet.shape[:2]))
    (place / "put_back.png").write_bytes(photo.encode_png(again, color=True))
    return rows, at, round(float(abs(again - sheet).mean()), 4), near


def _inked(told, side, row, near, at, root):
    """The lines of every part of a view, {name: rows}; written as points and as a picture for each."""

    def one(name):
        square = row["parts"][name]["close_in_picture"]
        rows = ink.read(near[name], square, at)
        path = root / "线稿" / parcel.group(name) / f"{told['id']}_{side}_{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(photo.encode_png(ink.picture(rows, square, parcel.CLOSE), color=True))
        row["parts"][name]["line"] = str(path.relative_to(root))
        return name, rows

    lines = dict(_at_once(one, list(near)))
    (root / side / "lines.json").write_text(json.dumps(lines, ensure_ascii=False), "utf-8")
    return lines


def _mirrored(given, layers, home):
    """The layers of the other side, turned over, for a view nobody took apart."""
    files, wide = {}, photo.load(prefs.project_file(given["picture"])).shape[1]
    for name, q in layers.items():
        path = home / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(photo.encode_png(photo.load(q.get("large", q["file"]))[:, ::-1], color=True))
        files[name] = str(path)
        if "large" in q:
            left, top, right, low = q["large_box"]
            files[name] = {"file": str(path), "box": [wide - right, top, wide - left, low]}
    return given | {"layers": files}


def _pack(context, p):
    told = _told(p["table"])
    base = prefs.log_dir() / "vision" / f"素材包-{told['id']}"
    names = itertools.chain([base], (base.with_name(f"{base.name}-{n}") for n in itertools.count(2)))
    root = next(q for q in names if not q.exists())  # an older one stays as it is
    redo, look, views, shown, done, things, shots = [], [], {}, [], {}, [], {}
    ids = {}  # one number for a part in every view
    for side, given in told["views"].items():
        place, view_ = root / side, parcel.VIEWS[side]
        source = prefs.project_file(given["picture"])
        row = {"label": view_, "by": given["by"], "parts": {}, "locks": {}}
        row["picture"] = str(_kept(source, place / f"picture{source.suffix}").relative_to(root))
        row["cut_from"] = given.get("cut_from")
        views[side] = row
        if given["by"] == "补画":
            look.append(f"{view_}是补画的，要拿原画核对")
        if other := given.get("mirror_of"):
            row["mirror_of"] = other
            if other not in done:
                redo.append(f"{view_}要镜像的{parcel.VIEWS[other]}还没拆件")
                continue
            given = _mirrored(
                given, done[other]["layers"], prefs.log_dir() / "vision" / f"{root.name}-{side}"
            )
        if not given["layers"]:
            redo.append(f"{view_}还没拆件")
            continue
        layers = {n: dict(q) if isinstance(q, dict) else {"file": q} for n, q in given["layers"].items()}
        for name in set(parcel.INSIDE) & set(layers):
            if parcel.INSIDE[name] in layers:
                layers[name]["inside"] = parcel.INSIDE[name]
        asked = {"picture": given["picture"], "layers": json.dumps(layers)}
        done[side] = got = _stack(context, asked, f"{told['id']}-{side}").outputs
        shown.append(photo.load(_kept(got["picture"], place / "check.png"))[..., :3])
        if got["missing"] > MISSING and side != parcel.DETAIL:
            redo.append(f"{view_}有 {got['missing']:.0%} 没拆出来，最大一处 {got['missing_at']}")
        for name, layer in got["layers"].items():
            if layer["wrong"] > WRONG and layer["seen"] < HIDDEN:
                look.append(f"{view_}的{parcel.label(name)}只露出 {layer['seen']:.0%}，其余全是补画的")
            elif WRONG < layer["wrong"] < 2 * WRONG and layer["meets"] > MEETS:
                look.append(
                    f"{view_}的{parcel.label(name)}线都对得上，只是描得和原图差一点，看一眼 check.png"
                )
            elif layer["wrong"] > WRONG:
                redo.append(f"{view_}的{parcel.label(name)}有 {layer['wrong']:.0%} 和原图不同，要重出")
        row["parts"], at, row["put_back"], near = _parts_out(told, side, given, got, place, root / "盒子")
        if not other:
            things += [(n, side, q) for n, q in near.items()]
        for n, q in near.items():
            left, _, right, _ = row["parts"][n]["close_in_picture"]
            own = parcel.CLOSE / (right - left) * at["high"]  # its pixels for one height of the figure
            shots.setdefault(n, {})[side] = q, row["parts"][n]["box_in_figure"], own
        for name in parcel.squashed(row["parts"]):
            redo.append(f"{view_}的{parcel.label(name)}是扁的，没补成眼皮后面完整的椭圆，要重出")
        if small := [parcel.label(n) for n, q in row["parts"].items() if q["larger"] > BLURRED]:
            look.append(
                f"{view_}的{'、'.join(small)}在图里太小，放大后会糊；用 vision.window 裁一块再拆就清楚"
            )
        row["frame"] = {k: round(v, 2) for k, v in at.items()}
        hair = {}
        for name, maps in given["hair"].items():
            kind = parcel.label(name)
            if not maps.get("colours") or not maps.get("depth"):
                redo.append(f"{view_}的{kind}还没分束，缺深度图或色图")
                continue
            layer = got["layers"][name]
            box = layer.get("large_box")
            asked = {
                "layer": layer.get("large", layer["file"]),
                "colours": maps["colours"],
                "depth": maps["depth"],
            }
            split = _locks(context, asked).outputs
            home = place / "locks" / f"{told['id']}_{side}_{name}"
            shown.append(photo.load(_kept(split["picture"], home / "check.png"))[..., :3])
            _kept(split["exr"], home / "locks.exr")
            for q in ("colours", "depth"):
                _kept(prefs.project_file(maps[q]), home / f"{q}.png")
            for lock in split["locks"]:
                x, y = lock["at"]
                if box:
                    k = max(box[2] - box[0], box[3] - box[1]) / WINDOW
                    x, y = box[0] + x * k, box[1] + y * k
                    lock["at"] = [round(x, 1), round(y, 1)]
                lock["at_in_figure"] = parcel.placed([x, y, x, y], at)[:2]
            if box:
                k = max(box[2] - box[0], box[3] - box[1]) / WINDOW
                split["box"] = [round(v * k + d, 1) for v, d in zip(split["box"], box[:2] * 2, strict=True)]
                split["larger"] = round(split["larger"] / k, 4)
            facts = {k: split[k] for k in ("box", "larger", "locks", "borders", "unsure")}
            (home / "locks.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), "utf-8")
            row["locks"][name] = {"count": len(split["locks"]), "unsure": split["unsure"]}
            if split["unsure"]:
                look.append(f"{view_}的{kind}有 {len(split['unsure'])} 处谁压着谁说不准")
            planes = exr.decode((home / "locks.exr").read_bytes())
            for own in {name, f"{name}_L", f"{name}_R"} & set(row["parts"]):
                hair[own] = planes["lock"], planes["near"], split["box"]
        whole = {}
        for name, layer in got["layers"].items():
            whole |= parcel.sides(name, photo.load(layer["file"]), side, at["middle"])
        whole = {n: whole[n] for n in row["parts"] if n in whole}
        for name in whole:
            ids.setdefault(name, len(ids) + 1)
        drawn = _inked(told, side, row, near, at, root)
        sheet = photo.on_paper(photo.load(source))
        raw = sheaf.bound(sheet, see.thing(sheet)[0], whole, list(whole), ids, at, side, hair, drawn)
        (place / f"{side}.exr").write_bytes(raw)
        asked = sheaf.Sheaf(raw)
        top = asked.channels["id.part"].astype(int)
        lined = ink.view(drawn, asked.order, top, ids)
        (place / "line.png").write_bytes(photo.encode_png(lined, color=True))
        row["line"] = str((place / "line.png").relative_to(root))
        (place / "at_once.png").write_bytes(photo.encode_png(asked.seen_at_once(), color=True))
        if (large := asked.hair_at_once()) is not None:
            (place / "hair_at_once.png").write_bytes(photo.encode_png(large, color=True))
            row["hair_at_once"] = str((place / "hair_at_once.png").relative_to(root))
        row["exr"], row["at_once"] = (
            str((place / q).relative_to(root)) for q in (f"{side}.exr", "at_once.png")
        )
    if "front" not in views:
        redo.append("缺正面")
    look += [f"缺{parcel.VIEWS[q]}" for q in ("left", "back") if q not in views]
    if not any(q["by"] == "原画" for q in views.values()):
        look.append("没有一张是原画，全靠补画")
    if not told.get("source"):
        look.append("没写来源和许可")
    places = {v: {n: q["box_in_figure"] for n, q in row["parts"].items()} for v, row in views.items()}
    near = {v: places.pop(v) for v in (*parcel.FACES, parcel.DETAIL) if v in places}
    near.pop(parcel.DETAIL, None)  # measured by the head, not by the figure
    if "face" not in views:
        look.append("缺脸正面：全身图里五官太小，另给一张大头图，把眉毛、睫毛、虹膜这些一件件拆开")
    if parcel.DETAIL not in views:
        look.append("缺道具：扣子、胸针、蝴蝶结这些小件，从最清楚的原画里裁出来单独拆")
    for name, one, two, off in parcel.unlevel(places) + parcel.unlevel(near):
        two_views = f"{parcel.VIEWS[one]}和{parcel.VIEWS[two]}"
        look.append(
            f"{parcel.label(name)}在{two_views}里高低差了{'头高' if one in near else '身高'}的 {off:.0%}"
        )
    facts = {"id": told["id"], "name": told.get("name", ""), "source": told.get("source", "")}
    facts |= {"ready": not redo, "redo": redo, "look": look}
    facts["ids"] = ids
    facts |= {"high": parcel.HIGH, "frame": FRAME, "views": views}
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), "utf-8")
    out = {k: facts[k] for k in ("ready", "redo", "look")} | {"folder": str(root)}
    out["parts"] = {v: list(q["parts"]) for v, q in views.items()}
    if shots:
        facts["cards"] = built = cards.gathered({v: q["parts"] for v, q in views.items()})
        rows = []
        for name in sorted(shots, key=lambda n: list(parcel.GROUPS).index(parcel.group(n))):
            kind = name[:-2] if name[-2:] in ("_L", "_R") else name
            seen = {v: done[v]["layers"] for v in shots[name] if not told["views"][v].get("mirror_of")}
            if seen:  # where most of it shows, for what is hidden was only painted on
                own = max(seen, key=lambda v: seen[v].get(name, seen[v].get(kind, {"seen": 0}))["seen"])
                built[name]["colours"] = palette.read(shots[name][own][0])
                rows.append((name, parcel.group(name), built[name]["colours"]))
        spread, texts = palette.sheet(rows)
        for text, top, left in texts:
            photo.write(spread, left, top, text.replace("_", "-"))
        (root / "色表.png").write_bytes(photo.encode_png(spread, color=True))
        out["colours"] = str(root / "色表.png")
        (root / "建模清单.md").write_text(cards.written(built), "utf-8")
        for name, seen in shots.items():
            path = root / "三视" / parcel.group(name) / f"{told['id']}_{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(photo.encode_png(cards.drawn(list(seen.values())), color=True))
            built[name] |= {"picture": str(path.relative_to(root)), "seen": list(seen)}
        out["list"] = str(root / "建模清单.md")
        look += [f"{q['label']}{q['lacks']}" for q in built.values() if "lacks" in q]
    if things:
        facts["box"], spread, texts = parcel.bento(things)
        for text, top, left in texts:
            photo.write(spread, left + 5, top + 5, text.replace("_", "-"))
        (root / "盒子.png").write_bytes(photo.encode_png(spread, color=True))
        out |= {"box": facts["box"], "box_picture": str(root / "盒子.png")}
        (root / "manifest.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), "utf-8")
    if shown:
        rows = []
        for q in shown:
            size = round(q.shape[0] * 1600 / q.shape[1]), 1600
            q = np.dstack([q, np.ones(q.shape[:2])])
            rows.append(stack.moved(q, size[1] / q.shape[1], 0, 0, size)[..., :3])
        (root / "check.png").write_bytes(photo.encode_png(np.concatenate(rows, 0), color=True))
        out["picture"] = str(root / "check.png")
    said = "可以拿去建模" if not redo else f"还不能建模，{len(redo)} 样要补：" + "；".join(redo[:6])
    return Result(True, f"{told.get('name') or told['id']}的素材包：{said}", out)


FRAME = (
    "身高为 1。box_in_figure 是 [左, 下, 右, 上]：左右从身体中线量，往图的右边为正；上下从地面量。"
    "face 和 faceleft 两个近景例外：头顶到下巴为 1，上下从下巴量；"
    "detail 是从原图里单独裁的小道具，只看形状和颜色，框按整张图的高算。"
    "box_in_picture、box_in_sheet 是在原图、整张图里的像素 [左, 上, 右, 下]，"
    "把 parts 里的图缩放到这个框就回到原位。"
    "“盒子”里按五官、头发、身体、衣服、鞋袜、道具分格，是同一件按轮廓裁紧、放到最大的图，每张一样大，看细节、发给别人用这些；"
    "缩放到 close_in_picture 这个框也回到原位，larger 是比来源图放大了几倍。"
    "带 inside 的件是画完整的，摆回去时只露出那一件范围里的部分，比如虹膜只在眼白里。"
    "名字里的 L、R 是角色自己的左右。in_front 越小越靠前。"
    "每个视图的 exr 把这些全叠在同一张图的像素上：原图、每个像素在身体上的坐标（P）、"
    "最上面是哪件（id.part，编号见 ids）、线稿（line）、"
    "每件完整的颜色、范围和线稿（<零件>.line，被挡住的也有）、每束头发的编号和远近；用 vision.ask 查，"
    "at_once 是同一处的六张图并排。"
    "“线稿”里每件一张线稿，视图里的 line.png 是整张；"
    "lines.json 是同一批线的点，points 是身体坐标 [左右, 上下]，"
    "kind 是 outline（轮廓）或 inner（里面的结构线），dark 是画得多重，可以直接当曲线用"
)


def _draft(context, p):
    asked = sheaf.Sheaf(prefs.project_file(p["exr"]).read_bytes())
    try:
        shapes = json.loads(p["shapes"])
        assert isinstance(shapes, dict) and shapes
    except (ValueError, AssertionError):
        raise ValueError('shapes 写成 {"名字": [[高, 左, 右], ...]}，单位是身高') from None
    if p["part"] not in asked.order:
        raise ValueError(f"这个视图没有 {p['part']}；有 {'、'.join(asked.order)}")
    covered, beyond, picture = asked.drafted(p["part"], shapes)
    good = covered >= 0.85 and beyond <= 0.1
    out = {"covered": round(covered, 3), "beyond": round(beyond, 3), "good": good}
    out["picture"] = _written(picture, f"draft-{asked.told['side']}-{p['part']}.png")
    said = f"盖住画里的 {covered:.0%}，有 {beyond:.0%} 画到了外面；"
    said += "可以建了" if good else "先别建，红的地方还没有头发，改到盖住八成五、多出不到一成"
    return Result(True, said, out)


def _ask(context, p):
    asked = sheaf.Sheaf(prefs.project_file(p["exr"]).read_bytes())
    out = {"order": asked.order}
    try:
        points = [[float(v) for v in q.split(",")] for q in p["points"].split(";") if q.strip()]
        assert all(len(q) == 2 for q in points)
    except (ValueError, AssertionError):
        raise ValueError("points 写成 x,y; x,y，是图上的像素") from None
    if points:
        out["points"] = [asked.at(*q) for q in points]
    names = [q.strip() for q in p["parts"].split(",") if q.strip()]
    if names:
        out["outlines"] = {n: asked.outline(n, p["rows"]) for n in names}
        path = prefs.project_file(p["exr"]).with_name("lines.json")
        if path.exists():
            drawn = json.loads(path.read_text("utf-8"))
            out["lines"] = {
                n: [{k: q[k] for k in ("kind", "dark", "points")} for q in drawn.get(n, [])] for n in names
            }
        out["locks"] = {n: asked.locks(n) for n in names if f"{n}.lock" in asked.channels}
    if not points and not names:
        out["channels"] = sorted(asked.channels)
    said = f"{parcel.VIEWS[asked.told['side']]}，{len(asked.order)} 件"
    if points:
        said += "；" + "；".join(
            f"({q['pixel'][0]}, {q['pixel'][1]}) 从前到后 "
            + (
                "、".join(r["label"] + (f" {r['lock']} 号" if "lock" in r else "") for r in q["through"])
                or "没有东西"
            )
            for q in out["points"][:8]
        )
    return Result(True, said, out)


BY = ("原画", "补画")
BLURRED = 4.0  # times larger than it was drawn, and a close-up shows no more than it did before
MEETS = 0.53  # lines that meet this well are the drawn ones, a pixel or two off: nothing to ask for again
PLACES = 3
WRONG = 0.25  # a layer that differs from the drawing over more than this of what is seen of it is made again
HIDDEN = 0.05  # a layer of which less is seen shows only rims, too little to judge it by
MISSING = 0.03  # of the figure may be in no layer: rims and loose hairs
WINDOW = 1254  # pixels along the longest side of a window: what picture models like to be given
HAIR_SIDE = 1152  # a layer of hair is enlarged to this before anyone tells its locks apart
LAYERS = ("前", "中", "后")


def _outlines(text, box, k):
    """{name: (outline in the enlarged window, layer or None)} out of what somebody drew."""
    if not text:
        return {}
    path = prefs.project_file(text) if not text.lstrip().startswith("{") else None
    try:
        told = json.loads(path.read_text("utf-8") if path else text)
        out = {}
        for name, one in told.items():
            ring, layer = (one["line"], one.get("layer")) if isinstance(one, dict) else (one, None)
            ring = (np.array(ring, float)[:, :2] - box[:2]) * k
            if len(ring) < 3 or layer not in (None, *LAYERS):
                raise ValueError
            out[str(name)] = ring, layer
    except (TypeError, ValueError, KeyError, AttributeError, IndexError):
        raise ValueError(
            'parts 写成 {"名字": {"line": [[x, y], ...], "layer": "前"}, ...}，线是圈住它的一圈，至少三点，'
            "原图像素；layer 只能是前、中、后，可以不写"
        ) from None
    return out


def _by_depth(values):
    """Three layers out of how near things are: the cuts that leave each layer most alike."""
    v = np.sort(values)
    if len(v) < 3:
        return [0] * len(values)
    best = min(
        ((a, b) for a in range(1, len(v) - 1) for b in range(a + 1, len(v))),
        key=lambda c: sum(len(q) * q.var() for q in (v[: c[0]], v[c[0] : c[1]], v[c[1] :])),
    )
    return [0 if x >= v[best[1]] else 1 if x >= v[best[0]] else 2 for x in values]


def _svg(groups, wide, tall):
    """The lines as curves without a fill, one group for each layer and inside it one for each part."""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide} {tall}" fill="none" stroke="#141428">'
    ]
    for layer in LAYERS:
        out.append(f'<g id="{layer}">')
        for name in dict.fromkeys(one["part"] for one in groups if one["layer"] == layer):
            out.append(f"<g id={quoteattr(name or layer + '-其余')}>")
            for one in groups:
                if one["layer"] == layer and one["part"] == name:
                    run = " ".join(f"{x:.1f},{y:.1f}" for x, y in one["line"])
                    out.append(f'<polyline points="{run}" stroke-width="{0.4 if one["inner"] else 1}"/>')
            out.append("</g>")
        out.append("</g>")
    return "\n".join([*out, "</svg>"])


def _lines(context, p):
    path = prefs.project_file(p["picture"])
    rgb = photo.on_paper(photo.load(path))
    left, top, right, low = box = _window(p["box"], rgb.shape)
    k = int(np.clip(round(1250 / max(right - left, low - top)), 1, 4))
    big = strokes.larger(rgb[top:low, left:right], k)
    if max(big.shape) > 2600:
        raise ValueError("图太大，线会断。用 box 框一块来读，一次最好不超过 1250 像素")
    parts = _outlines(p["parts"], box, k)
    masks = {name: strokes.inside(ring, big.shape[:2]) for name, (ring, _) in parts.items()}
    if empty := [name for name, m in masks.items() if m.sum() < 64]:
        raise ValueError(f"{'、'.join(empty)} 圈的地方不在图里，或者太小")
    reach = {name: pixels.grown(m, max(big.shape) // 60) for name, m in masks.items()}
    there = np.any(list(reach.values()), axis=0) if parts else np.ones(big.shape[:2], bool)
    found = strokes.drawn(big, there, p["fine"])
    if not found:
        raise ValueError("这块没有画出来的深色线条")
    near = eye.ask({"picture": big})["picture"].astype(float) if p["depth"] else None

    def deep(line):
        return float(np.median(strokes._at(near, *line.T))) if near is not None else 0.0

    lines = []
    for _, line in found:
        at = np.clip(line, 0, [big.shape[1] - 1, big.shape[0] - 1]).astype(int)
        name, inner = "", False
        if parts:
            share = {n: m[at[:, 1], at[:, 0]].mean() for n, m in reach.items()}
            # a border belongs to what lies on top of it: the layer in front goes first
            name = max(share, key=lambda n: share[n] - 0.15 * LAYERS.index(parts[n][1] or "中"))
            if share[name] < 0.7:
                continue
            inner = pixels.shrunk(masks[name], 12)[at[:, 1], at[:, 0]].mean() > 0.6
        lines.append({"part": name, "inner": bool(inner), "line": line, "near": deep(line)})
    if not lines:
        raise ValueError("圈里没有读到线。圈对不对？要更细的线就把 fine 调大")
    if parts:
        guess = (
            dict(zip(parts, _by_depth([float(np.median(near[masks[n]])) for n in parts]), strict=True))
            if p["depth"]
            else {}
        )
        layer = {n: told or LAYERS[guess.get(n, 1)] for n, (_, told) in parts.items()}
        for one in lines:
            one["layer"] = layer[one["part"]]
    else:
        for one, n in zip(
            lines, _by_depth([one["near"] for one in lines]) if p["depth"] else [1] * len(lines), strict=True
        ):
            one["layer"] = LAYERS[n]
    order, wrong = [], []
    if p["depth"]:
        for a, b in itertools.combinations(parts, 2):
            said = strokes.over(near, parts[a][0], masks[a], masks[b])
            if said is None:
                continue
            share, much, _ = said
            sure = max(share, 1 - share) >= 0.8 and abs(much) > 0.01 * np.ptp(np.percentile(near, [1, 99]))
            up, down = (a, b) if share >= 0.5 else (b, a)
            order.append(
                {"over": up, "under": down, "share": round(max(share, 1 - share), 2), "sure": bool(sure)}
            )
            told = [LAYERS.index(parts[n][1]) if parts[n][1] else None for n in (up, down)]
            if sure and None not in told and told[0] > told[1]:
                wrong.append(f"{up} 看着在 {down} 上面，你写的正好相反")
    for one in lines:
        one["line"] = (one["line"] / k + [left, top]).round(1).tolist()
        one["near"] = round(one["near"], 3)
    folder = prefs.log_dir() / "vision"
    folder.mkdir(parents=True, exist_ok=True)
    drawing = folder / f"lines-{path.stem}.svg"
    drawing.write_text(_svg(lines, *rgb.shape[1::-1]), "utf-8")
    table = folder / f"lines-{path.stem}.json"
    table.write_text(json.dumps(lines, ensure_ascii=False), "utf-8")
    tiles = [big]
    for which in LAYERS:
        sheet = np.ones(big.shape)
        for one in lines:
            if one["layer"] == which:
                _ink(sheet, (np.array(one["line"]) - [left, top]) * k, 1 if one["inner"] else 2)
        tiles.append(sheet)
    whole = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)])
    count = {
        n: {"layer": layer[n], "border": len(own) - inner, "strands": inner + 1}
        for n in parts
        for own in [[one for one in lines if one["part"] == n]]
        for inner in [sum(one["inner"] for one in own)]
    }
    out = {
        "svg": str(drawing),
        "lines": str(table),
        "count": len(lines),
        "parts": count,
        "order": order,
        "wrong": wrong,
    }
    out["picture"] = _written(_small(whole)[0], f"lines-{path.stem}.png")
    said = f"{len(lines)} 条线，没有填色。图是原图、前、中、后四格"
    if unsure := [f"{one['over']}和{one['under']}" for one in order if not one["sure"]]:
        said += f"。谁压谁看不准，要自己看原图：{'、'.join(unsure)}"
    if wrong:
        said += "。层次对不上：" + "；".join(wrong)
    return Result(not wrong, said, out)


def _ink(sheet, line, wide, ink=(0.1, 0.1, 0.2)):
    """One curve drawn into a sheet."""
    line = strokes.even(line, 0.7) if len(line) > 1 else line
    for dx, dy in itertools.product(range(-wide, wide + 1), repeat=2):
        if dx * dx + dy * dy <= wide * wide:
            x, y = np.round(line + np.array([dx, dy])).astype(int).T
            ok = (x >= 0) & (y >= 0) & (x < sheet.shape[1]) & (y < sheet.shape[0])
            sheet[y[ok], x[ok]] = ink


# ---------------------------------------------------------------- what a picture says in numbers
def _points(text):
    """[[x, y]] or [[x, y], [x, y]] in pixels."""
    try:
        got = np.array(json.loads(text), float)
    except (TypeError, ValueError):
        got = np.zeros(0)
    if got.shape not in ((1, 2), (2, 2)) or not np.isfinite(got).all():
        raise ValueError(f"eyes 写成 [[x, y], [x, y]]，两只眼瞳孔的大概位置，原图像素：{text}")
    return got


def _eyes(context, p):
    path = prefs.project_file(p["picture"])
    rgb = photo.on_paper(photo.load(path))
    at = _points(p["eyes"])
    at = at[np.argsort(at[:, 0])]
    if ((at < 0) | (at >= rgb.shape[1::-1])).any():
        raise ValueError(f"眼睛的位置在图外面（图是 {rgb.shape[1]}×{rgb.shape[0]}）")
    if len(at) == 2:
        over = at[1] - at[0]
        apart, turn = float(np.hypot(*over)), float(np.arctan2(over[1], over[0]))
        share = p["wide"] / apart if p["wide"] else 0.3
    elif p["wide"]:
        apart, turn, share = p["wide"] / 0.3, np.radians(p["turn"]), 0.3
    else:
        raise ValueError("只看得见一只眼时，用 wide 说虹膜大概多少像素宽")
    if apart * share < 8:
        raise ValueError("眼睛在图里不到 8 像素宽，读不出东西。换大一点的图")
    found, sheets, layers = [], [], {}
    for name, spot in zip(("左", "右") if len(at) == 2 else ("眼",), at, strict=True):
        outer = {"左": -1, "右": 1}.get(name, 0)
        one, pair, big, masks = iris.read(rgb, spot, turn, apart, share, outer)
        found.append({"eye": name} | one)
        sheets.append(np.concatenate(pair, 0))
        tag = {"左": "left", "右": "right", "眼": "eye"}[name]
        layers |= {f"{tag}.{c}": v for c, v in _layers(big, masks["iris"] | masks["white"]).items()}
        layers |= {f"{tag}.{part}": m.astype(np.float16) for part, m in masks.items()}
    out = {"eyes": found, "turn": round(float(np.degrees(turn)), 2), "apart": round(apart, 2)}
    sheet = np.concatenate(sheets, 1)
    same = twins.one_of(found, turn)
    if same:
        out["both"], drawn = same
        sheet = np.concatenate([sheet, twins.shown(rgb, at, turn, apart, drawn)])
    out["picture"] = _written(sheet, f"eyes-{path.stem}.png")
    out["exr"] = _numbers(layers, f"eyes-{path.stem}.exr")
    table = prefs.log_dir() / "vision" / f"eyes-{path.stem}.json"
    table.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    out["table"] = str(table)
    for one in found:  # what goes back over the wire is short; all of it is in the table
        one["iris"].pop("ring")
        for part in ("lash", "crease", "brow"):
            told = one[part]
            one[part] = told and {
                "from": told["line"][0],
                "to": told["line"][-1],
                "thick": max(told["thick"]),
                **({"tufts": len(told["tufts"])} if "tufts" in told else {"seen": told["seen"]}),
            }
    doubt = [one["eye"] for one in found if one["iris"]["sure"] < 0.8]
    lost = [one["eye"] for one in found if one["pupil"] is None]
    said = "；".join(
        f"{one['eye']}：虹膜宽 {one['iris']['wide']:.1f}，露出来的高 {one['iris']['seen']:.1f}"
        for one in found
    )
    if lost:
        said += f"。{'、'.join(lost)}没读到瞳孔，可能没画"
    for part, word in (("lash", "睫毛"), ("crease", "双眼皮"), ("brow", "眉毛")):
        if none := [one["eye"] for one in found if one[part] is None]:
            said += f"。{'、'.join(none)}没读到{word}"
    if same:
        both = out["both"]
        said += f"。左右镜像叠上后睫毛差虹膜宽的 {both['off']['lash']:.1%}，合成的一只在 both"
        if both["lone"]:
            said += f"；{len(both['lone'])} 根尖只有一边有，可能是头发，看一眼"
        out["both"] = {k: both[k] for k in ("unit", "narrower", "off", "lone")} | {
            "tufts": len(both["tufts"])
        }
    elif len(found) == 2:
        said += "。两只眼形状对不上（眨眼、侧得太多或被挡住），没有合成"
    if doubt:
        said += f"。{'、'.join(doubt)}的边界把握不大，对着图看一眼"
    return Result(True, said + "。眼皮挡住的那段虹膜量不出来", out)


def _through(holes, there, near):
    """Those places of paper colour one really looks through: they lie about as far back as the paper all
    round. A white collar or a pale face has the same colour and lies in front."""
    out = np.zeros_like(there)
    if there.all():
        return out
    back = float(np.median(near[~there]))
    for hole in holes:
        if not hole.any():
            continue
        y, x = np.nonzero(hole)
        cut = tuple(slice(max(int(v.min()) - 8, 0), int(v.max()) + 9) for v in (y, x))
        one = hole[cut]
        ring = pixels.grown(one, 6) & ~pixels.grown(one, 2) & there[cut]
        if ring.any() and np.median(near[cut][one]) < back + 0.45 * (np.median(near[cut][ring]) - back):
            out |= hole
    return out


def _relief(context, p):
    path = prefs.project_file(p["picture"])
    rgb, there, holes = _seen(p | {"holes": False})
    left, top, right, low = box = _window(p["box"], rgb.shape)
    rgb, there = rgb[top:low, left:right], there[top:low, left:right]
    if there.sum() < 400:
        raise ValueError("框里几乎没有东西")
    k = int(np.clip(round(1250 / max(there.shape)), 1, 4))
    big = strokes.larger(rgb, k)
    if max(big.shape) > 2600:
        raise ValueError("图太大。用 box 框一块来读，一次最好不超过 1250 像素")
    near, n = eye.ask({"picture": big})["picture"], eye.face(big)
    if p["holes"]:
        deep = near[k // 2 :: k, k // 2 :: k]
        there = there & ~_through([h[top:low, left:right] for h in holes], there, deep)
    area = np.repeat(np.repeat(there, k, 0), k, 1)
    drawn = strokes.drawn(big, area, p["fine"])
    # the surface is worked out at half of that; everything in space is in those pixels until the end
    near, n, area = relief.half(near), relief.unit(relief.half(n)), relief.half(area.astype(float)) > 0.6
    near = np.where(area, near, near[area].min())
    much, agree = relief.scale(near, n, area)
    if agree < 0.15:
        raise ValueError(f"深度和法线对不上（相关 {agree:.2f}），合起来没有意义。换一张明暗清楚的图")
    z = relief.fuse(much * near, n, area)
    lines = [(ink, q / 2) for ink, q in drawn if len(q) >= 4]
    lines = relief.told(lines, z, n, area, area & ~pixels.shrunk(area, 4)) if lines else []
    keep, thin = relief.sort(lines, area.shape) if lines else ([], [])
    wall, hair = np.zeros(area.shape), np.zeros(area.shape)
    for sheet, some in ((wall, keep), (hair, thin)):
        for one in some:
            _ink(sheet, one["line"], 1, 1.0)
    form = relief.smooth(n, area, wall > 0.5)
    rough = relief.fuse(much * near, form, area)
    parts = {
        name: strokes.inside(np.array(ring) / 2, area.shape)
        for name, (ring, _) in _outlines(p["parts"], box, k).items()
    }
    unit, curves = 2 / k, []  # pixels of the picture to one of these
    wides = relief.bands([one["line"] for one in keep], z, area)
    for one, band in zip(keep, wides, strict=True):
        q = one["line"] if one["line"][0, 1] <= one["line"][-1, 1] else one["line"][::-1]
        controls, middle, most = relief.fit(np.c_[q, strokes._at(z, *q.T)])
        spot = np.clip(np.round(q), 0, [area.shape[1] - 1, area.shape[0] - 1]).astype(int)
        share = {name: m[spot[:, 1], spot[:, 0]].mean() for name, m in parts.items()}
        name = max(share, key=share.get) if share else ""
        curves.append(
            {
                "part": name if share and share[name] >= 0.6 else "",
                "controls": (controls * unit + [left, top, 0]).round(2).tolist(),
                "miss": [round(middle * unit, 2), round(most * unit, 2)],
                "long": round(one["long"] * unit, 1),
                "border": one["rim"] > 0.5,
                "fold": round(one["fold"], 1),
                "step": round(one["step"] * unit, 2),
                "band": None
                if band is None
                else {
                    key: None if v is None else round(v * (1 if key == "rise" else unit), 3)
                    for key, v in band.items()
                },
            }
        )
    small = relief.half(big)[: area.shape[0], : area.shape[1]]
    stem = path.stem
    layers = _layers(small, area, normal=n, form=form)
    layers |= {"Z": (z * unit).astype(np.float32), "form.Depth": (rough * unit).astype(np.float32)}
    layers |= {"guess.Depth": (much * near * unit).astype(np.float32)}
    layers |= {"line.structure": wall.astype(np.float16), "line.strand": hair.astype(np.float16)}
    out = {
        "exr": _numbers(layers, f"relief-{stem}.exr"),
        "agree": round(agree, 2),
        "size": list(area.shape[::-1]),
    }
    table = prefs.log_dir() / "vision" / f"relief-{stem}.json"
    told = {"box": list(box), "pixel": unit, "curves": curves}
    table.write_text(json.dumps(told, ensure_ascii=False), "utf-8")
    out |= {"table": str(table), "structure": len(keep), "strands": len(thin)}
    grey = [relief.clay(v, area) for v in (z, rough)]
    lines, fine, form = (np.repeat(v[..., None], 3, 2) for v in (1 - 0.9 * wall, *grey))
    rows = [np.concatenate(pair, 1) for pair in ((small, lines), (fine, form))]
    sheet = np.concatenate(rows, 0)
    out["large"] = _written(sheet, f"relief-{stem}-large.png")
    out["picture"] = _written(_small(sheet)[0], f"relief-{stem}.png")
    misses = [c["miss"][0] for c in curves]
    said = f"{len(keep)} 条结构线，{len(thin)} 条发丝或装饰线"
    if misses:
        said += f"；曲线离原线中位 {np.median(misses):.2f} 像素"
    return Result(
        True,
        said + "。图里上排是原图和结构线，下排是带细节的面和只留大形的面。前后是看图猜的，要用侧视图核对",
        out,
    )


# ---------------------------------------------------------------- what goes through what
def _how(wrong):
    if wrong["whole"]:
        return "，整个在里面"
    if wrong["faces"]:
        return ""
    return "，有一块整个在里面" if max(wrong["inside"]) else "，有几面正好贴着，里面是叠着的"


def _cross(context, p):
    one = _objects(context, p["objects"])
    two = _objects(context, p["others"]) if p["others"] else []
    pairs = list(itertools.product(one, two)) if two else list(itertools.combinations(one, 2))
    pairs = [(a, b) for a, b in pairs if a != b]
    if not pairs:
        raise ValueError("要两个以上的对象才能比")
    solid = {o.name: touch.Solid(*_mesh(context, o)) for o in {o.name: o for o in one + two}.values()}
    found = []
    for a, b in pairs:
        wrong = touch.between(solid[a.name], solid[b.name], p["least"])
        if wrong:
            wrong["at"] = [round(v, 5) for v in wrong["at"]]
            found.append({"a": a.name, "b": b.name} | wrong | {"deep": round(wrong["deep"], 6)})
    found.sort(key=lambda f: -f["deep"])
    out = {"passed": not found, "checked": len(pairs), "wrong": found}
    if not found:
        return Result(True, f"查了 {len(pairs)} 对，都没有穿", out)
    said = "；".join(f"{f['a']} 和 {f['b']} 穿了 {f['deep']:.4g}{_how(f)}" for f in found[:4])
    return Result(True, f"查了 {len(pairs)} 对，{len(found)} 对穿了：{said}。vision.push 可以推开", out)


def _push(context, p):
    obj = _objects(context, p["name"])[0]
    others = [o for o in _objects(context, p["out_of"]) if o != obj]
    if not others:
        raise ValueError("要说从哪个对象里推出来")
    if obj.data.shape_keys or obj.data.users > 1 or context.mode != "OBJECT":
        raise ValueError(f"{obj.name} 有形态键、和别的对象共用网格，或者正在编辑，先处理好再推")
    into = np.array(obj.matrix_world, float)
    if abs(np.linalg.det(into[:3, :3])) < 1e-12:
        raise ValueError(f"{obj.name} 被压扁了（缩放里有 0），推不了")
    mesh = obj.data
    local = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", local)
    local = local.reshape(-1, 3).astype(float)
    mesh.calc_loop_triangles()
    triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    start = local @ into[:3, :3].T + into[:3, 3]
    solids = [touch.Solid(*_mesh(context, o)) for o in others]
    shape = touch.Solid(start, triangles)
    for other, solid in zip(others, solids, strict=True):
        wrong = touch.between(shape, solid)
        if wrong and not wrong["faces"] and max(wrong["inside"]):
            which = "一个" if wrong["whole"] else "有一块"
            raise ValueError(f"{obj.name} 和 {other.name} {which}整个在另一个里面，先移开；推只管套在外面的")
    new, far, left = touch.pushed(start, triangles, solids, p["gap"], p["most"] or None)
    moved = int((far > 0).sum())
    if moved:
        back = (new - into[:3, 3]) @ np.linalg.inv(into[:3, :3]).T
        mesh.vertices.foreach_set("co", back.astype(np.float32).ravel())
        mesh.update()
    out = {"passed": not left, "moved": moved, "farthest": round(float(far.max()), 6), "left": left}
    if not moved:
        return Result(True, "本来就没有穿，没动" if not left else "一点都推不动", out)
    said = f"动了 {moved} 个点，最远 {far.max():.4g}"
    said += f"；还有 {left} 处太近，放宽 most 或者先改大形" if left else "，已经都在外面"
    if obj.modifiers:
        said += "。修改器之后的样子再用 vision.cross 查一遍"
    return Result(True, said, out)


# ---------------------------------------------------------------- operations
PICTURE = Param("picture", "path", "图片文件", required=True)
PAPER = Param("paper", "str", "底色 #rrggbb；空着就认边上最多的颜色", default="")
HOLES = Param("holes", "bool", "里面和底色一样的地方当作洞；是眼白、白衣服就关掉", default=True)
CUT = (
    Param("apart", "float", "颜色差多少算两块，越小拆得越细", default=0.07, min=0.01, max=0.5),
    Param("most", "int", "最多拆几块", default=24, min=1, max=99),
)
OBJECTS = Param("objects", "str", '网格对象名，一个或 JSON 数组，如 ["Mug", "Lid"]', required=True)


def _add(ident, label, description, params, run, **more):
    told = {"undo": False, "effect": "readonly"} | more
    REGISTRY.add(Operation(id=ident, label=label, description=description, params=params, run=run, **told))


_add(
    "vision.cut",
    "抠出主体",
    "从复杂背景里抠出图里的主体，存成透明底的图，给别的 vision 命令用。背景里轮廓分明的东西也会算进来，"
    "这时用 box 框出要的那个。要先有模型：vision.fetch name=抠图",
    (PICTURE, Param("box", "str", "只看这一块 [左, 上, 右, 下]，像素；空着看整张", default="")),
    _figure,
)
_add(
    "vision.window",
    "裁一块放大",
    "从大图里裁一块放大，拿去拆件。头、手、领结这些在全身图里太小的，先裁再拆：直接从全身图里要，"
    "出图模型会把它们画大、挪位。框会补成 1:1、3:2 或 2:3；记住返回的 box，交给 vision.layers 时带上",
    (PICTURE, Param("box", "str", "裁哪一块 [左, 上, 右, 下]，像素", required=True)),
    _enlarged,
)
_add(
    "vision.layers",
    "收拆件",
    "把出图模型拆出来的透明层收好：去掉底上的灰雾，放回原位，看得见的地方换回原画，只留下补画的被挡部分；"
    "再查哪层和原画不同、还有什么没拆出来。要层的时候一次要一件：留在原位、大小不变、别的全透明、"
    "被挡住的补画完整。不接受画上去的棋盘格",
    (
        PICTURE,
        Param(
            "layers",
            "str",
            '拆出的层，最前面的写在最前，如 {"前发": "a.png", "后发": "b.png"}',
            required=True,
        ),
    ),
    _stack,
)
_add(
    "vision.locks",
    "分发束",
    "一层头发里哪里到哪里是一束、谁压着谁。只给 layer：裁出来放大，拿去要深度图和色图（色图要配着深度图画）。"
    "三样都给：色图说是两束、深度有台阶、原画有线，三个里两个同意才算边界，边界落在原画的线上；"
    "谁压着谁按深度定，说不准的列出来",
    (
        Param("layer", "str", "单独一层头发，透明底，最好是 vision.layers 收好的", required=True),
        Param("colours", "str", "色图：每束一个纯色"),
        Param("depth", "str", "深度图：越近越亮"),
    ),
    _locks,
)
_add(
    "vision.pack",
    "打素材包",
    "建模之前的最后一步：把一个角色各个视图的拆件、发束、深度整理进一个文件夹。每件用统一的名字，成对的分左右，"
    "缩放到同一个身高，记住在原图里的位置，另存一份按轮廓裁紧、放到最大的（close）；写清单，查还缺什么、各个视图高低对不对得上。"
    "ready 是真的才开始建模；redo 里的要重出，look 里的要自己看一眼或问用户",
    (Param("table", "str", "一个 JSON 文件，写着这个角色有哪些图", required=True),),
    _pack,
)
_add(
    "vision.ask",
    "问素材图",
    "问素材包里的多通道图（每个视图一张 exr）：给几个点，报每个点在身体上的坐标、"
    "从前到后有哪几件（被挡住的也算）、"
    "各是什么颜色、第几束头发、多靠前；给零件名，报它在各个高度从哪到哪，头发另报每束的两边，还给每条线稿的点，单位是身高，可以直接照着建网格。"
    "都不给就列出有哪些通道",
    (
        Param("exr", "path", "素材包里 <视图>/<视图>.exr", required=True),
        Param("points", "str", "图上的像素，x,y; x,y", default=""),
        Param("parts", "str", "零件名，逗号分隔", default=""),
        Param("rows", "int", "每件量几个高度", default=12, min=2, max=200),
    ),
    _ask,
)
_add(
    "vision.draft",
    "先画后建",
    "建网格之前，把打算做的每一束画在原图上对一遍：盖住了多少、画到外面多少，红色是漏掉的。一秒的事，"
    "不用等建完、渲染完才发现形状不对。正面、侧面、背面都过了再建",
    (
        Param("exr", "path", "素材包里 <视图>/<视图>.exr", required=True),
        Param("part", "str", "对哪一件，比如 hair_back", required=True),
        Param("shapes", "str", '{"名字": [[高, 左, 右], ...]}，单位是身高，同 vision.ask', required=True),
    ),
    _draft,
)
_add(
    "vision.parts",
    "看图拆块",
    "把任意一张图拆成一块块颜色连着的零件：编号、占多大、在哪、什么颜色、挨着谁。不下载模型，画的、渲的都行",
    (PICTURE, PAPER, HOLES, *CUT),
    _parts,
)
_add(
    "vision.measure",
    "量图",
    "量图里的东西，或 vision.parts 拆出的某一块：外框、各个高度多宽、左右对不对称、外轮廓。"
    "给了真实高度就换算成单位，outputs.view 可以直接当 model.step reference_blockout 的一个视图",
    (
        PICTURE,
        PAPER,
        HOLES,
        *CUT,
        Param("part", "int", "第几块；0 是整个", default=0, min=0, max=99),
        Param("height", "float", "它实际多高（场景单位）；0 是不换算", default=0.0, min=0.0, max=100000.0),
        Param("rows", "int", "量几个高度", default=12, min=1, max=100),
    ),
    _measure,
)
_add(
    "vision.match",
    "对图",
    "把任意模型叠到图上，自己找位置、大小和角度，报重合多少、哪里多了、哪里缺了，差几个像素",
    (
        PICTURE,
        OBJECTS,
        Param("turn", "str", "从哪边看：front、right、back、left 或度数；空着就自己找", default=""),
        Param("tilt", "float", "往下看几度", default=0.0, min=-90.0, max=90.0),
        Param(
            "view",
            "str",
            "上一次的 outputs.view：机位不再动，只比形状。模型还缺大件时要用，不然会为了多盖住一点而对歪",
            default="",
        ),
        PAPER,
        HOLES,
    ),
    _match,
)
_add(
    "vision.depth",
    "看远近",
    "用深度模型猜一张图里谁在前谁在后。要先有 vision.tools 里的 深度 和 ONNX，在后台跑，看过的图不再算",
    (PICTURE, PAPER, HOLES, *CUT),
    _depth,
)
_add(
    "vision.lines",
    "提线稿分前中后",
    "直接从原图的像素里提线，不重画、不填色，所以交叉、粗细和长短都照原样。"
    "存成 SVG，按前、中、后分组，每个部件一组。"
    "先不给 parts 跑一次看线，再对着原图圈出大的部件和它们的层次，再跑一次："
    "线归到部件里，部件里面的线就是小股的分界；"
    "同时用深度图查谁压谁，层次写反会报错，看不准的会说看不准。"
    "要先有模型：vision.fetch name=深度；没有就 depth=false",
    (
        PICTURE,
        Param("box", "str", "只读这一块 [左, 上, 右, 下]，像素。小块会放大再读，头发要框近", default=""),
        Param(
            "parts",
            "str",
            '{"名字": {"line": [[x, y], ...], "layer": "前"}, ...} 或存着它的 JSON 文件；原图像素',
            default="",
        ),
        Param("fine", "float", "要多细：0 只留主线，1 连淡的细线也要", default=0.5, min=0.0, max=1.0),
        Param("depth", "bool", "用深度图分层、查谁压谁", default=True),
    ),
    _lines,
)
_add(
    "vision.eyes",
    "量眼睛",
    "把画里的眼睛单独放大、转正，分出虹膜、瞳孔、高光、眼白、上睫毛、双眼皮、眉毛，量成能照着建的数。"
    "睫毛是一条带（中线加十二处粗细）加一根根尖（根、尖、长、宽），还有整圈轮廓；"
    "眉毛和双眼皮是中线加粗细，被刘海挡住的一段顺着接上，seen 是真看见的比例。"
    "眼睛开口是 upper（睫毛根部）和 lower 两条边，眼皮照它们贴，别用睫毛的中线。线都从鼻子往外排。"
    "两只眼还会镜像叠合成一只（table 的 both，单位是虹膜宽，原点在虹膜中心，往外、往下为正）："
    "一边被挡住的用另一边补，建模照它做一只再镜像。颜色和看的方向各算各的。"
    "不认颜色，两只眼颜色不同也行。先看图说出两只瞳孔的大概位置，差几个像素没关系；"
    "头歪多少、眼睛多大由这两点算出来。所有的点在 table，遮罩在 exr。做眼睛以原画量出来的为准",
    (
        PICTURE,
        Param("eyes", "str", "瞳孔的大概位置 [[x, y], [x, y]]，原图像素；侧脸只写一个", required=True),
        Param(
            "wide",
            "float",
            "虹膜大概多宽（像素）；0 是按眼距估。只有一只眼时必须写",
            default=0.0,
            min=0.0,
            max=4000.0,
        ),
        Param("turn", "float", "只有一只眼时，头往右下歪多少度", default=0.0, min=-90.0, max=90.0),
    ),
    _eyes,
)
_add(
    "vision.relief",
    "看图估起伏",
    "建模前的素材处理：深度管前后，法线管鼓起，原图的线管位置，三样合成一个面。"
    "线分成结构线（面在那里折了或断了）和发丝线；结构线拟成带前后的三次曲线，量出旁边那束多宽、多鼓。"
    "exr 里深度是 32 位、其余 16 位，层名 Z、normal、form、line；曲线在 table，单位都是原图像素。"
    "四视图一个视图跑一次，用 box 框。要先有模型：vision.fetch name=深度、name=法线",
    (
        PICTURE,
        PAPER,
        HOLES,
        Param("box", "str", "只读这一块 [左, 上, 右, 下]，像素", default=""),
        Param(
            "parts", "str", '{"头发": {"line": [[x, y], ...]}, ...}：曲线归到哪个部件；空着就不分', default=""
        ),
        Param("fine", "float", "线要多细：0 只留主线，1 连淡的细线也要", default=0.5, min=0.0, max=1.0),
    ),
    _relief,
)
_add(
    "vision.cross",
    "查穿插",
    "几个网格之间谁穿了谁、最深多少、在哪里、是不是整个藏在里面。算修改器以后的样子；读 passed",
    (
        OBJECTS,
        Param("others", "str", "和哪些对象比；空着就在 objects 里两两比", default=""),
        Param("least", "float", "多深才算（场景单位）", default=1e-4, min=0.0, max=1000.0),
    ),
    _cross,
)
_add(
    "vision.push",
    "推开穿插",
    "把套在外面的软东西（衣服、罩子、头发）从里面的网格推出来，旁边的点跟着走一点，不留疙瘩。"
    "只动这一个对象，会改它的形状；硬的东西请直接移开",
    (
        Param("name", "str", "动哪个对象", required=True),
        Param("out_of", "str", "从哪些对象里推出来，一个或 JSON 数组", required=True),
        Param("gap", "float", "留多大空隙（场景单位）", default=0.0, min=0.0, max=1000.0),
        Param("most", "float", "最多推多远；0 是不限", default=0.0, min=0.0, max=100000.0),
    ),
    _push,
    undo=True,
    effect="undoable",
)
