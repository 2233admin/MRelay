# SPDX-License-Identifier: GPL-3.0-only
"""The whole hair in one go and in one piece: a hood that is cut open from below, small locks coming out of openings.

This is the order kensyouen_Y works in: the form of the whole first, then the cuts, then what breaks out of it. Reading a
drawing is what an agent is good at, keeping eighty loose pieces in place in space is not; so it says for every lock where
it runs in the one picture that shows it best, and everything else follows:
  - how deep it lies: on the hair that is already there (`form`), which is only a ruler and is put aside afterwards;
  - what it hangs on: all locks go up to the crown and share their edges with their neighbours;
  - where it is cut: where the drawn widths no longer touch;
  - a lock with "from" is no neighbour but comes out of an opening in the hood;
  - a lock with "under" ends in the drawing where another one covers it: it goes on below that one.
"""

from __future__ import annotations

from contextlib import contextmanager

import bpy
import numpy as np

from ...core.ops import REGISTRY, Operation, Param
from . import author, live, look, over, sheet, sprout, store, strand, style, views
from .guide import unit

# how a hood is made when nothing else is said
HAIR = {
    "join": 0.85,
    "open": 1,
    "root_in": 0,
    "thickness": 0.14,
    "groove": 0.45,
    "taper": 1.9,
    "swell": 0,
    "smoothness": 12,
    # the points of one end part early and are of different length: together they would look like a claw
    "fork": 0.62,
    "stagger": 0.28,
    "spread": 0.6,
}
SPECIAL = ("mirror", "from", "behind", "keep", "under")
NEAR = 0.45  # hair this near to the net, along the line of sight, is what the drawing shows there


def _ruler(context, names, where):
    """The outside of the hair that is there, as one tree in head units."""
    if names:
        objects = []
        for n in names:
            obj = bpy.data.objects.get(n)
            if obj is None or obj.type != "MESH":
                raise ValueError(f"没有叫 {n} 的网格，不能拿来当大形")
            objects.append(obj)
    else:
        objects = [o for o in live.hair(context.scene) if author.MINE not in o]
    made = [(where.into(o, store.read(o)[0] if store.is_hair(o) else _points(o)), _faces(o)) for o in objects]
    return style.below([(p, f) for p, f in made if len(f)]) if made else None, objects


def _points(obj):
    p = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3).astype(float)


def _faces(obj):
    return [tuple(p.vertices) for p in obj.data.polygons]


def _depth(net, tree, view, line, sink, behind):
    """The line of one picture in space. How far away it is comes from the net, which has the big form, and where hair
    is found close to it from that hair; the drawing decides everything else."""
    fine = views.even(line, 49)
    place = view.plane(fine[:, :2])
    way = unit(np.gradient(fine[:, :2], axis=0))
    side = (-way[:, 1:2] * view.right - way[:, :1] * np.array([0, 0, 1.0])) / view.scale
    wide = fine[:, 2] if fine.shape[1] > 2 else np.full(len(fine), 0.05 * store.HEAD * view.scale)
    d = np.array([(net.meet(p, view.eye, behind) - p) @ view.eye for p in place])
    if tree is not None and not behind:
        found = np.full((len(fine), 5), np.nan)
        for k, x in enumerate((-0.3, -0.15, 0, 0.15, 0.3)):
            for i, p in enumerate(place + side * (x * wide)[:, None]):
                hit = tree.ray_cast((p + view.eye * 4 * store.HEAD).tolist(), (-view.eye).tolist())
                if hit[0] is not None:
                    found[i, k] = (np.array(hit[0]) - p) @ view.eye - sink
        found[np.abs(found - d[:, None]) > NEAR] = np.nan  # past the hair one sees what lies far behind it
        off = np.where(
            np.isfinite(found).any(1), np.nanmax(np.where(np.isfinite(found), found, -9), 1) - d, np.nan
        )
        known = np.nonzero(np.isfinite(off))[0]
        if len(known) > 3:
            d = d + np.interp(np.arange(len(d)), known, off[known])
    row = np.exp(-((np.arange(-8, 9) / 4.0) ** 2))
    pad = np.concatenate([2 * d[:1] - d[8:0:-1], d, 2 * d[-1:] - d[-2:-10:-1]])
    return place + view.eye * np.convolve(pad, row / row.sum(), "valid")[:, None]


def _stroke(net, seen, told, tree, behind, keep, sink):
    """One lock: its points on the net from where it was drawn, its width, and what there is to say."""
    if len(told) > 1:
        out = author.on_net(net, seen, told, behind, keep)
        return out["points"], out["hair"], out["said"]
    ((name, line),) = told.items()
    place = _depth(net, tree, seen[name], line, sink, behind)
    q, lift, _ = net.locate(author._even(place, max(keep, 4)))
    hair = {}
    if wide := views.width_of(net, seen, told, views.even(place)):
        hair = {"width": round(wide[0], 4), "curve": wide[1]}
    # how much of its width the picture shows; what is seen on edge has neither a width nor a depth one could read off
    fine = views.even(place)
    *_, out = net.locate(fine[::8])
    shown = float(np.median(np.abs(out @ seen[name].eye)[2:]))
    said = (
        []
        if shown > 0.45 or behind
        else [f"在{name}这张图上几乎是侧着的，深浅和宽窄都不准，换一张正对着它的图画"]
    )
    return np.c_[q, lift], hair, said


def _to_crown(points, hair):
    """A lock of the hood begins at the crown, however far down one starts to see it. Its width stays where it was
    drawn."""
    p = np.asarray(points, float)
    far = float(np.hypot(*p[0, :2]))
    if far < 0.03:
        p[0, :2] = 0
        return p, hair
    if curve := hair.get("curve"):
        more = far / (far + np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())
        t = np.linspace(0, 1, len(curve))
        curve = np.interp(t, np.r_[0, more + (1 - more) * t], np.r_[0.5 * curve[0], curve])
        hair = hair | {"curve": curve.round(3).tolist()}
    more = [[0, 0, 0.6 * p[0, 2]]]
    if far > 0.25:
        more.append([*(0.5 * p[0, :2]), 0.8 * p[0, 2]])
    return np.vstack([more, p]), hair


def _told(name, spec, seen):
    if not isinstance(spec, dict):
        raise ValueError(f"{name} 要写成 {{视图: [[x, y, 宽], ...]}}")
    lines = {k: v for k, v in spec.items() if k in seen}
    hair = {k: v for k, v in spec.items() if k not in seen and k not in SPECIAL}
    wrong = [k for k in hair if k not in strand.PARAMS]
    if wrong:
        raise ValueError(
            f"{name} 里的 {'、'.join(wrong)} 既不是标定过的视图（{'、'.join(seen)}），也不是参数"
        )
    if not lines:
        raise ValueError(f"{name} 没有画线")
    return views.told_lines(lines, seen), hair


def _guide_of(context, g, told, seen, head, tree):
    """The first time the net gets as long as the longest lock, and takes the form of the hair that is there."""
    if "height" not in g["guide"]:
        low = min(seen[k].plane(p[:, :2])[:, 2].min() for lines, _ in told.values() for k, p in lines.items())
        g["guide"]["height"] = round(float(np.clip(1.02 * (head.top - low) / store.HEAD, 0.3, 5)), 3)
        if tree is not None:
            flat = {k: v for k, v in g["guide"].items() if k != "points"}
            sink = g["hair"].get("thickness", HAIR["thickness"]) * strand.PARAMS["ridge"]["start"]
            points = style.guide_of({"guide": flat | {"clear": 0}}, head).fitted(tree, sink)
            g["guide"]["points"] = style.checked("guide", "points", points)
            g["guide"]["clear"] = 0
    return style.guide_of(g, head)


@contextmanager
def _aside(ruler):
    """From now on this hair is only a ruler, also the next time; but not if the hood could not be made."""
    before = [(o, live.RULER in o, o.hide_get(), o.hide_render) for o in ruler]
    try:
        for o in ruler:
            o[live.RULER] = o.hide_render = True
            if o.name in bpy.context.view_layer.objects:  # in an excluded collection there is no eye to close
                o.hide_set(True)
        yield
    except Exception:
        for o, known, hidden, unseen in before:
            if not known:
                o.pop(live.RULER, None)
            o.hide_render = unseen
            if o.hide_get() != hidden:
                o.hide_set(hidden)
        raise


def _hood(context, values):
    if values.get("panels"):
        from . import panels

        return panels.draw(context, values)
    data = author.read(context.scene)
    seen, _ = look._calibrated(context.scene)
    drawn = author._json(values.get("locks") or "{}", "locks", dict)
    told = {name: _told(name, spec, seen) for name, spec in drawn.items()}
    name = values.get("group") or "罩子"
    g = next((g for g in data["groups"] if g["name"] == name), None)
    if not told and g is None:
        raise ValueError(
            'locks 写成 {"刘海1": {"front": [[x, y, 宽], ...]}, "碎发1": {"from": "刘海1", ...}}'
        )
    if g is None:
        g = style.add_group(data, "一体", "draw", name, hair=HAIR)
    if g["kind"] != "draw":
        raise ValueError(f"{name} 是一整排的组，先用 groom.convert 转成手画")
    for key, value in author._json(values.get("values") or "{}", "参数", dict).items():
        style.change(g, key if "." in key else f"hair.{key}", value)
    if values.get("fresh", False):
        g["strands"] = []
    head, where = author._place(context)
    names = author._names(values.get("form") or "") or g.get("form") or []
    tree, ruler = _ruler(context, names, where)
    g["form"] = [o.name for o in ruler]
    net, said, covered = _guide_of(context, g, told, seen, head, tree), [], []
    for lock, (lines, hair) in told.items():
        spec = drawn[lock]
        thick = strand.settings(g["hair"], hair)
        sink = thick["thickness"] * thick["thickness_ratio"] * thick["ridge"] * 0.7
        grown = "from" in spec
        # what comes out of an opening lies on the hood, not in it
        points, wide, words = _stroke(
            net, seen, lines, tree, spec.get("behind", False), spec.get("keep", 7), -0.02 if grown else sink
        )
        said += [
            f"{lock}：{w}" for w in words if not grown
        ]  # what sticks out is always drawn against the paper
        if (
            grown and "width" in wide and "thickness" not in hair
        ):  # a thin lock is not as thick as the big form
            wide["thickness"] = round(
                float(np.clip(0.55 * wide["width"], 0.02, g["hair"].get("thickness", 0.1))), 4
            )
        for side in ("", "镜") if spec.get("mirror") else ("",):
            one = lock + side
            p = np.array(points) * ([-1, 1, 1] if side else [1, 1, 1])
            turned = style.mirrored(g["hair"], hair) if side else hair
            old = next((s for s in g["strands"] if s["name"] == one), None)
            place = g["strands"].index(old) if old else len(g["strands"])
            if old:
                g["strands"].remove(old)
            p, own = (p, wide) if grown else _to_crown(p, wide)
            s = style.add_strand(g, p, one, **{**own, **turned})
            g["strands"].remove(s)
            g["strands"].insert(place, s)
            if grown:
                source = str(spec["from"] or "")
                s["from"] = (
                    source + side
                    if source and f"{source}{side}" in {q["name"] for q in g["strands"]}
                    else source
                )
            if cover := str(spec.get("under") or ""):
                s["hair"].setdefault("tuck", over.TUCK)
                covered.append((cover, side, one))
            if not side:
                s["seen"] = {k: v.round(2).tolist() for k, v in lines.items()}
    gone = author._names(values.get("remove") or "")
    for one in gone:
        style.delete(data, name, one)
    # everything that may be refused comes before anything in the scene changes
    here = {n: True for n in over.names(context.scene, ruler) if sheet.lock_of(n) not in gone}
    here |= {s["name"]: True for s in g["strands"]}
    covered = [(c + side if c + side in here else c, one) for c, side, one in covered]
    if wrong := [c for c, one in covered if c not in here or c == one]:
        raise ValueError(f"under 写的 {'、'.join(wrong)} 不是别的发束的名字")
    if covered:
        over.joined(context.scene.mrelay_groom, covered, here)
    with _aside(ruler):
        said += author._make(context, data, [name], redraw=values.get("fresh", False))
    if covered:
        over.add(context.scene, covered)
        said.append("压在上面的：" + "、".join(f"{a}>{b}" for a, b in covered) + "，用 groom.repair 分开")
    obj = author._objects(context.scene)[g["id"]]
    x = store.read(obj)
    whole = sprout.loose({name: x})
    grown = [s["name"] for s in g["strands"] if "from" in s]
    text = f"{name}：{len(whole[0])} 束连成一张网，其中 {len(grown)} 束从破口长出"
    if len(whole) > 1:
        said.append(
            "没连上的："
            + "、".join(n for q in whole[1:] for n in q)
            + "；旁边那束离得太远，中间补一束或画宽一点"
        )
    if ruler:
        said.append(f"大形照 {len(ruler)} 个旧物体量的，已藏起来")
    out = author._done(text, said, group=name, locks=[s["name"] for s in g["strands"]], pieces=len(whole))
    out.outputs["cuts"] = cuts(x)
    if values.get("look", True):
        wanted = [k for k in seen if any(k in lines for lines, _ in told.values())] or list(seen)
        if shown := look.unheld(context.scene, wanted):
            more = look._look(context, {"views": ",".join(shown[:4]), "size": 480})
            out.message += "\n" + more.message
            out.outputs |= {k: v for k, v in more.outputs.items() if k not in out.outputs}
        if held := [k for k in wanted if k not in shown]:
            out.message += f"\n{'、'.join(held)} 留出来验收了，这里不出图"
    return out


def cuts(x):
    """How far down every lock hangs together with its neighbours, as a share of its rows: left, right."""
    out = {}
    for name, split, lines in zip(x[5]["name"], x[5]["split"], x[5]["lines"], strict=True):
        if lines and name == sheet.lock_of(name):
            out[name] = [round(s / max(len(lines[0]) - 1, 1), 2) for s in split]
    return out


REGISTRY.add(
    Operation(
        id="groom.hood",
        label="照图画一整张罩子",
        description="一次把整头头发画成一张连着的网：先有整体，再从下面剪开，碎发从破口里长出来。每束只在看得最清楚的"
        "那张图上画，深度照场景里已有的头发量（量完藏起来），破口在两束画得挨不着的地方。写了 from 的一束不是罩子的一片，"
        "而是在那一束的面上开口长出来，和罩子还是同一张网。再调用一次只改写到的那几束",
        params=(
            Param(
                "locks",
                "str",
                'JSON：{"刘海1": {"front": [[x, y, 宽], ...], "tips": 2}, "鬓角": {"right": [...], "mirror": true}, '
                '"碎发1": {"from": "刘海1", "front": [...]}}。点从发根到发梢，原图像素；mirror 另一边照样来一束；'
                'from 空着就在最近的地方开口；尖被别的束盖住就写 "under": "盖住它的那束"，它会接着往下藏；别的键是发束参数',
            ),
            Param(
                "panels",
                "str",
                '双图描边，整张重画。{"views":["front","right"],"locks":{"束名":{"body":[[左前列,左侧列,左前行,右前列,右侧列,右前行],...],"columns":2}}}。'
                "也可把 body 换成 stations，每排写 [前列,侧列,前行,前宽,侧宽]，宽度从左边量到右边，可为负数，可再写两边的行差。末排可只写尖上一点。"
                '只有一张图时换成 {"stroke":[[列,行,宽],...],"lie":"back","rows":10}：只描中线和宽，深度按头和身体推，lie 写垂在身后 back 还是身前 front，'
                "每点可再写第四个数，比贴着身体远出多少像素；lie 是 back 的几束从画面右边往左写。这样推的深度是猜的，要告诉用户。"
                ""
                "join 跟上一束共边到第几排（从 0 数，默认 -1 分开）；bow 每排鼓起的像素；branches 各股接下来的排，split 分界占宽度的比例。"
                '整张写 "mirror":{"suffix":"镜","join":3} 左右翻一份，join 可省；protect 指定沿哪个视图的视线避开皮肤，保住那张图的轮廓。'
                "shoulder 选 front 或 back，让长发绕开身体落在肩前或背后。"
                "之后直接用 cut、finish、open；form 只收起指定的旧发",
            ),
            Param("group", "str", "哪一张罩子；空着是“罩子”"),
            Param("values", "str", '整张的参数，JSON，如 {"thickness": 0.12, "guide.flare": 0.1}'),
            Param("form", "str", "拿哪些物体当大形，逗号隔开；空着用场景里不是在这里做的头发"),
            Param("remove", "str", "去掉哪几束，逗号隔开"),
            Param("fresh", "bool", "原来画的全部不要，从这次的重新开始", default=False),
            Param("look", "bool", "画完出对照图", default=True),
        ),
        run=_hood,
    )
)
