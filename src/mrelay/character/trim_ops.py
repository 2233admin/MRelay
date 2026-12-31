# SPDX-License-Identifier: GPL-3.0-only
"""`character.trim`: what is worn on the head, from lines drawn in the pictures `groom.views` has calibrated."""

from __future__ import annotations

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from . import trim
from .groom import author, block, store
from .groom.whole import Seen, _plan

SIDES, FLATS = ("right", "left"), ("front", "back")


def _two(told, what):
    """The names of the two views a line is told in: one from in front or behind, one from the side."""
    flat, side = (next((k for k in names if k in told), None) for names in (FLATS, SIDES))
    if flat is None or side is None:
        raise ValueError(f"{what} 要在两张图上各画一次：front 或 back 一次，right 或 left 一次")
    return flat, side


class _Place:
    def __init__(self, context):
        self.head, self.where = author._place(context)
        _, _, seen = block._start(context)
        self.pictures = Seen(seen)
        points, _ = store.skin(context.scene.mrelay_groom.head)
        self.middle = self.units((points.min(0) + points.max(0)) / 2)

    def units(self, p):
        return ((np.asarray(p, float) - self.where.middle) * self.where.scale + store.MIDDLE) / store.HEAD

    def world(self, p):
        return (p * store.HEAD - store.MIDDLE) / self.where.scale + self.where.middle

    def line(self, told, what):
        flat, side = _two(told, what)
        return trim.paired(*(self.pictures.line(k, told[k]) for k in (flat, side)))

    def spot(self, told, what):
        flat, side = _two(told, what)
        x, z = self.pictures.line(flat, [told[flat]])[0]
        return np.array([x, self.pictures.line(side, [told[side]])[0, 0], z])

    def size(self, told, pixels):
        """So many pixels of the picture the thing was told in, in head units."""
        return float(pixels) / self.pictures.eye(next(k for k in (*FLATS, *SIDES) if k in told)).px

    def away(self, line):
        """Out of the head, for what lies across it from ear to ear or round it."""
        return trim.unit(line - self.middle)


def _need(told, keys, name):
    if missing := [k for k in keys if k not in told]:
        raise ValueError(f"{name} 缺 {'、'.join(missing)}")
    return [told[k] for k in keys]


def _frill(at, told, name):
    line, band, high, puffs = _need(told, ("line", "band", "high", "puffs"), name)
    path = at.line(line, name)
    if told.get("mirror"):  # drawn from the middle to one end: one band over the whole head
        path = np.concatenate([path[::-1] * [-1, 1, 1], path[1:]])
    away = at.away(path)
    if lean := np.radians(told.get("lean", 0)):  # further back the lower it sits, as a cap does
        low = np.clip((path[:, 2].max() - path[:, 2]) / max(np.ptp(path[:, 2]), 1e-9), 0, 1)[:, None]
        away = away * np.cos(lean * low) + np.array([0, 1.0, 0]) * np.sin(lean * low)
    return trim.frill(path, away, at.size(line, band), at.size(line, high), int(puffs))


def _bow(at, told, name):
    spot, wide, high = _need(told, ("at", "wide", "high"), name)
    turn, tilt = np.radians(float(told.get("turn", 0))), np.radians(float(told.get("tilt", 0)))
    across = np.array([np.cos(turn), np.sin(turn), 0.0])
    right = np.cos(tilt) * across + np.sin(tilt) * np.array([0, 0, 1.0])
    size = [at.size(spot, q) for q in (wide, high, told.get("tails", 0))]
    made = trim.bow(at.spot(spot, name), right, [0, 0, 1.0], *size, float(told.get("spread", 0.35)))
    return trim.mirrored(made) if told.get("mirror") else made


def _fin(at, told, name):
    top, low, thick = _need(told, ("top", "low", "thick"), name)
    made = trim.fin(
        at.line(top, name),
        at.line(low, name),
        at.size(top, thick),
        float(told.get("split", 0.6)),
        told.get("scallops", 7),
    )
    return trim.mirrored(made) if told.get("mirror") else made


def _plait(at, told, name):
    line, wide = _need(told, ("line", "wide"), name)
    path = at.line(line, name)
    half = at.size(line, wide) / 2
    away = trim.unit((path - at.middle) * [1, 1, 0.3])
    made = trim.plait(
        path + away * half * float(told.get("lift", 0.3)),
        away,
        half,
        told.get("weave", "三股"),
        told.get("turns", 0),
    )
    return trim.mirrored(made) if told.get("mirror") else made


MAKE = {"荷叶边": _frill, "结": _bow, "鳍": _fin, "辫": _plait}


def _colour(text):
    text = str(text).lstrip("#")
    if len(text) != 6:
        raise ValueError(f"颜色要写成 #RRGGBB：{text}")
    c = np.array([int(text[i : i + 2], 16) for i in (0, 2, 4)]) / 255
    return (*np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), 1.0)


def _material(name, colour):
    made = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    made.diffuse_color = colour
    made.use_nodes = True
    if node := made.node_tree.nodes.get("Principled BSDF"):
        node.inputs["Base Color"].default_value = colour
    return made


def _trim(context, values):
    plan = _plan(values.get("plan"), "items")
    at, said = _Place(context), {}
    for name, told in plan["items"].items():
        do = told.get("do") if isinstance(told, dict) else None
        if do not in MAKE:
            raise ValueError(f"{name} 的 do 要写 {'、'.join(MAKE)} 里的一个")
        points, faces, which = MAKE[do](at, told, name)
        title = f"Trim.{name}"
        mesh = bpy.data.meshes.new(title)
        mesh.from_pydata(at.world(points).tolist(), [], faces.tolist())
        colours = told.get("colours") or ["#FFFFFF"]
        for i in range(int(which.max()) + 1):
            mesh.materials.append(_material(f"{title}.{i + 1}", _colour(colours[min(i, len(colours) - 1)])))
        mesh.polygons.foreach_set("material_index", which)
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        mesh.update()
        old = context.scene.objects.get(title)
        if old is None:
            old = bpy.data.objects.new(title, mesh)
            context.scene.collection.objects.link(old)
        else:
            old.data = mesh
        said[title] = {"faces": len(faces)}
    return Result(True, f"做出 {len(said)} 件：{'、'.join(said)}", {"objects": said})


REGISTRY.add(
    Operation(
        id="character.trim",
        label="照图做头上的配件",
        description="发箍荷叶边、蝴蝶结、鳍耳或兽耳、贴着头的辫子，照两张图上画的线定位置和大小。先用 groom.views 标定图。"
        '线都写像素，两张图各一次：{"front" 或 "back": [[x, y], ...], "right" 或 "left": [...]}，起点和终点是同一处',
        params=(
            Param(
                "plan",
                "str",
                'JSON 或 JSON 文件：{"items": {名字: {"do": ..., "colours": ["#RRGGBB", ...], "mirror": true}}}。do 有四种：'
                "荷叶边（line 带子的中线，band 带宽，high 边的高，puffs 几个褶，lean 两边往后倒几度；mirror 时从头顶中间画到一头）；"
                "结（at 结心，wide、high 整个多大，turn 朝哪个方向，0 正前、90 她的左边、180 正后，tails 飘带多长）；"
                "鳍（top、low 上下两条边，都从根到尖，thick 多厚，split 往下第二种颜色从哪起，scallops 几个花瓣边）；"
                "辫（line 中线，wide 多宽，weave 编法）。大小都是第一张图上的像素",
            ),
        ),
        run=_trim,
        effect="undoable",
    )
)
