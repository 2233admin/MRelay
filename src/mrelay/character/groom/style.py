# SPDX-License-Identifier: GPL-3.0-only
"""A hairstyle as plain data: groups with a guide and hair sliders each, filled by a row of locks or drawn stroke by stroke.

  {"version": 1, "groups": [
     {"id", "name", "part", "kind": "fill" | "draw" | "base", "show",
      "guide": {slider: value, "points": {"column,row": [x, y, z]}}, "hair": {..},
      "fill": {..}, "each": {"3": {..hair.., "length": 1.2, "hide": true}},          (fill)
      "strands": [{"id", "name", "show", "points": [[x, y, lift], ..], "hair": {..}}]}]}   (draw)
  A strand with "from" (the name of another, or "" for the nearest) comes out of an opening in the hair that is there.

Only what differs from the default is kept. Nothing here touches Blender objects, so it can be tried on any head at once.
"""

from __future__ import annotations

import copy
import json

import numpy as np
from mathutils.bvhtree import BVHTree

from . import fill, guide, sheet, sprout, strand
from .stencil import stencil

# part -> which layer it lies in, from the inside out
PARTS = {
    "底发": 0,
    "里层": 1,
    "后发": 2,
    "一体": 2,
    "鬓角": 3,
    "前发": 4,
    "侧发": 5,
    "扎发": 6,
    "翘毛": 7,
    "呆毛": 8,
}
KINDS = ("fill", "draw", "base")
BASE = {
    "drop": {"text": "底发往下盖多少，1 是一个头高", "lo": 0.1, "hi": 1.2, "start": 0.72},
    "face": {"text": "前面少盖多少，露出额头", "lo": 0, "hi": 1, "start": 0.55},
    "face_wide": {"text": "露出的脸有多宽，度", "lo": 10, "hi": 170, "start": 75},
}
EACH = {
    "length": {"text": "这一束长短的倍率；一整圈的罩子剪出前短后长就靠它", "lo": 0.1, "hi": 3, "start": 1}
}
TABLES = {"guide": guide.PARAMS, "hair": strand.PARAMS, "fill": fill.PARAMS, "base": BASE}


def new():
    return {"version": 1, "groups": []}


def _free(used, word):
    n = 1
    while f"{word}{n}" in used:
        n += 1
    return f"{word}{n}"


def group_of(style, name):
    for g in style["groups"]:
        if name in (g["id"], g["name"]):
            return g
    have = "、".join(g["name"] for g in style["groups"]) or "还没有"
    raise ValueError(f"没有叫 {name} 的组；现有：{have}")


def strand_of(group, name):
    for s in group.get("strands", []):
        if name in (s["id"], s["name"]):
            return s
    have = "、".join(s["name"] for s in group.get("strands", [])) or "没有手画的发束"
    raise ValueError(f"{group['name']}里没有叫 {name} 的发束；现有：{have}")


def add_group(style, part, kind="draw", name="", **tables):
    if part not in PARTS:
        raise ValueError(f"没有叫 {part} 的部位，可用：{'、'.join(PARTS)}")
    if kind not in KINDS:
        raise ValueError(f"组的种类只有 {'、'.join(KINDS)}")
    if (kind == "base") != (part == "底发"):
        raise ValueError("底发用 base，别的部位用 fill 或 draw")
    if kind == "base" and any(g["kind"] == "base" for g in style["groups"]):
        raise ValueError("底发只能有一个")
    names = {g["name"] for g in style["groups"]}
    if name in names:
        raise ValueError(f"已经有叫 {name} 的组")
    g = {
        "id": _free({g["id"] for g in style["groups"]}, "g"),
        "name": name or (part if part not in names else _free(names, part)),
        "part": part,
        "kind": kind,
        "show": True,
        "guide": {},
        "hair": {},
    }
    if kind == "fill":
        g |= {"fill": {}, "each": {}}
    elif kind == "draw":
        g["strands"] = []
    else:
        g["base"] = {}
    for table, values in tables.items():
        for key, value in (values or {}).items():
            change(g, f"{table}.{key}", value)
    style["groups"].append(g)
    return g


def checked(table, key, value):
    known = TABLES[table] | (EACH if table == "hair" else {})
    if table == "guide" and key == "points":
        return _dragged(value)
    if key not in known:
        raise ValueError(f"没有参数 {table}.{key}，可用：{'、'.join(known)}")
    p = known[key]
    if key == "section":
        if value not in p["choices"]:
            raise ValueError(f"截面只有 {'、'.join(p['choices'])}")
        return value
    if key == "curve":
        if isinstance(value, str) and value in strand.CURVES:
            return value
        if (
            isinstance(value, list | tuple)
            and len(value) == 5
            and all(_number(v) and 0 <= v <= 1.5 for v in value)
            and max(value) > 0.03
        ):
            return [float(v) for v in value]
        raise ValueError(f"粗细曲线要写预设名（{'、'.join(strand.CURVES)}）或五个 0 到 1.5 的数，不能全是 0")
    if not _number(value) or not p["lo"] <= value <= p["hi"]:
        raise ValueError(f"{key}（{p['text']}）要在 {p['lo']} 到 {p['hi']} 之间")
    return value


def _number(v):
    return isinstance(v, int | float) and not isinstance(v, bool) and np.isfinite(v)


def _dragged(points):
    if not isinstance(points, dict):
        raise ValueError('引导面的点写成 {"列,行": [左右, 前后, 上下]}')
    for key, move in points.items():
        c, _, r = str(key).partition(",")
        if not (c.isdigit() and r.isdigit() and int(c) < guide.COLUMNS and int(r) < guide.ROWS):
            raise ValueError(f"引导面没有点 {key}：列 0 到 {guide.COLUMNS - 1}，行 0 到 {guide.ROWS - 1}")
        if not isinstance(move, list | tuple) or len(move) != 3 or not all(_number(v) for v in move):
            raise ValueError(f"点 {key} 要给三个数")
    return {str(k): [float(v) for v in m] for k, m in points.items()}


def change(group, path, value):
    """`path`: name, show, part, guide.*, hair.*, fill.*, base.*, each.<n>.*, <strand>.*. None puts a slider back to its default."""
    table, _, key = path.partition(".")
    if path in ("name", "part", "show"):
        if path == "show" and not isinstance(value, bool):
            raise ValueError("show 是 true 或 false")
        if path == "part" and (value not in PARTS or (value == "底发") != (group["kind"] == "base")):
            raise ValueError(f"部位只有 {'、'.join(PARTS)}，底发不能和别的互换")
        if path == "name" and (not isinstance(value, str) or not value.strip()):
            raise ValueError("名字不能空着")
        group[path] = value
        return
    if table == "each" and "each" in group:
        n, _, key = key.partition(".")
        if not n.isdigit() or int(n) >= round(fill.settings(group["fill"])["count"]):
            raise ValueError(f"{group['name']}没有第 {n} 束（从 0 数）")
        at = group["each"].setdefault(n, {})
        table = "hair"
    elif table in group and table in TABLES:
        at = group[table]
    elif group["kind"] == "draw":
        s = strand_of(group, table)
        if key == "name":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("名字不能空着")
            if any(q is not s and q["name"] == value for q in group["strands"]):
                raise ValueError(f"{group['name']}里已经有叫 {value} 的发束")
        if key in ("name", "show"):
            s[key] = value
            return
        if key == "from":  # null: it is a lock of the big form again
            s.pop("from", None)
            if value is not None:
                s["from"] = str(value)
            return
        at, table = s["hair"], "hair"
    else:
        raise ValueError(f"{group['name']}没有参数 {path}")
    if value is None:
        at.pop(key, None)
    elif table == "hair" and key == "show" and at is not group["hair"]:
        at["show"] = bool(value)
    else:
        at[key] = checked(table, key, value)


def params(group, name=""):
    """[{path, value, default, own, lo, hi, text}] of a group, or of one lock in it."""
    out = []

    def add(prefix, table, own, under=None):
        for key, p in table.items():
            base = (under or {}).get(key, p["start"])
            row = {"path": f"{prefix}.{key}", "value": own.get(key, base), "default": base, "own": key in own}
            out.append(row | {k: p[k] for k in ("lo", "hi", "choices", "text") if k in p})

    if name:
        if group["kind"] == "fill":
            each = group["each"].get(str(name), {})
            add(f"each.{name}", strand.PARAMS | EACH, each, group["hair"])
        else:
            s = strand_of(group, name)
            add(s["id"], strand.PARAMS, s["hair"], group["hair"])
        return out
    add("guide", guide.PARAMS, group["guide"])
    if group["kind"] == "base":
        add("base", BASE, group["base"])
        return out
    add("hair", strand.PARAMS, group["hair"])
    if group["kind"] == "fill":
        add("fill", fill.PARAMS, group["fill"])
    return out


def add_strand(group, points, name="", **hair):
    if group["kind"] != "draw":
        raise ValueError(f"{group['name']}是一整排的组；先转成手画，或另开一个手画的组")
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not 2 <= len(p) <= 64 or not np.isfinite(p).all():
        raise ValueError("一笔要 2 到 64 个点，每个点三个数，从发根到发梢")
    used = group["strands"]
    s = {
        "id": _free({q["id"] for q in used}, "s"),
        "name": name or _free({q["name"] for q in used}, group["name"]),
        "show": True,
        "points": p.round(5).tolist(),
        "hair": {},
    }
    for key, value in hair.items():
        s["hair"][key] = checked("hair", key, value)
    used.append(s)
    return s


def forget(strand_):
    """The line it was drawn after in a picture no longer says anything about it."""
    strand_.pop("seen", None)
    strand_.pop("aim", None)


def simplify(group, name="", keep=5):
    """Fewer points on a stroke: evenly along it, so that small waves go."""
    many = [strand_of(group, name)] if name else group.get("strands", [])
    for s in many:
        p = np.asarray(s["points"])
        if len(p) > keep:
            fine = guide.catmull(p, np.linspace(0, 1, 200))
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine[:, :2], axis=0), axis=1))]
            at = np.linspace(0, far[-1], keep)
            s["points"] = np.stack([np.interp(at, far, fine[:, k]) for k in range(3)], 1).round(5).tolist()
    return len(many)


def duplicate(style, name, one=""):
    g = group_of(style, name)
    if one:
        s = copy.deepcopy(strand_of(g, one))
        s["id"] = _free({q["id"] for q in g["strands"]}, "s")
        s["name"] = _free({q["name"] for q in g["strands"]}, group_word(s["name"]))
        forget(s)
        g["strands"].append(s)
        return s
    if g["kind"] == "base":
        raise ValueError("底发只能有一个")
    g = copy.deepcopy(g)
    for s in g.get("strands", []):
        forget(s)
    g["id"] = _free({q["id"] for q in style["groups"]}, "g")
    g["name"] = _free({q["name"] for q in style["groups"]}, group_word(g["name"]))
    style["groups"].append(g)
    return g


def group_word(name):
    return name.rstrip("0123456789") or name


SIDED = ("shift_x", "twist", "twist_place", "sweep", "hook_side", "tip_side")  # a minus is the other side


def mirrored(shared, own):
    """The sliders `own` of a lock for the same lock on the other side; `shared` is what it has from its group."""
    out, now = dict(own), strand.settings(shared, own)
    for key in SIDED:
        if now[key] and (key != "tip_side" or round(now["tips"]) > 1):
            out[key] = -now[key]
    return out


def _flip_strand(points, hair):
    """For a group that turns over as a whole: what a lock has from the group is turned there."""
    for p in points:
        p[0] = -p[0]
    for key in SIDED:
        if hair.get(key):
            hair[key] = -hair[key]


def flip(style, name, one=""):
    """A group turns over about the middle of the head, a single lock about the middle of its guide."""
    g = group_of(style, name)
    if one:
        s = strand_of(g, one)
        forget(s)
        s["hair"] = mirrored(g["hair"], s["hair"])
        _flip_strand(s["points"], {})
        return
    at = g["guide"]
    at["tie_angle"] = -at.get("tie_angle", guide.PARAMS["tie_angle"]["start"])
    for key in ("move_x", "turn_y", "turn_z"):
        if at.get(key):
            at[key] = -at[key]
    if at.get("points"):
        n = guide.COLUMNS
        at["points"] = {
            f"{(-int(k.split(',')[0])) % n},{k.split(',')[1]}": [-m[0], m[1], m[2]]
            for k, m in at["points"].items()
        }
    locks = [*g.get("each", {}).values(), *(s["hair"] for s in g.get("strands", []))]
    if any(round(strand.settings(g["hair"], own)["tips"]) > 1 for own in ({}, *locks)):
        g["hair"].setdefault("tip_side", strand.PARAMS["tip_side"]["start"])  # the default has a side as well
    _flip_strand([], g["hair"])
    for s in g.get("strands", []):
        forget(s)
        _flip_strand(s["points"], s["hair"])
    if g["kind"] == "fill":
        f = fill.settings(g["fill"])
        n = round(f["count"])
        turn = 360 * (n - 1) / n if f["interval"] >= 359.9 and n > 1 else f["interval"]
        place = -(f["position"] + (turn if n > 1 else 0))
        g["fill"]["position"] = (place + 180) % 360 - 180
        for key in ("center_x", "flow", "bend"):
            if g["fill"].get(key):
                g["fill"][key] = -g["fill"][key]
        g["fill"]["reverse"] = 0 if f["reverse"] else 1
        g["each"] = {str(n - 1 - int(k)): v for k, v in g["each"].items()}
        for hair in g["each"].values():
            _flip_strand([], hair)


def delete(style, name, one=""):
    g = group_of(style, name)
    if one:
        g["strands"].remove(strand_of(g, one))
    else:
        style["groups"].remove(g)


def _row(group, net):
    """The strokes of a row with everything that belongs to one lock worked in."""
    rows = fill.row(group["fill"], guide.HEAD / net.reach)
    wide = fill.widths(net, rows, group["fill"])
    for i, (points, own) in enumerate(rows):
        each = dict(group["each"].get(str(i), {}))
        show = each.pop("show", True)
        long = each.pop("length", 1)
        if long != 1:
            points = guide.catmull(points, np.linspace(0, 1, 65))
            down = np.hypot(points[:, 0], points[:, 1])
            size = (down[0] + (down - down[0]) * long) / np.maximum(down, 1e-9)
            points = np.c_[points[:, :2] * size[:, None], points[:, 2]][::8]
        hair = strand.settings(group["hair"], each)
        by = own.pop("curve_by", None)
        if by:
            hair["curve"] = np.clip(strand.curve_of(hair["curve"]) * by, 0, 1.5).tolist()
        if wide is not None and "width" not in each:
            hair["width"] = float(wide[i])
        hair["width_ratio"] *= own.get("width_ratio", 1)
        hair["join"] = min(hair["join"] * own.get("join_by", 1), strand.PARAMS["join"]["hi"])
        yield i, points, hair, show


def convert(style, name, head):
    """A row becomes single strokes that can be changed one by one; its own sliders are gone."""
    g = group_of(style, name)
    if g["kind"] != "fill":
        raise ValueError(f"{g['name']}已经是手画的")
    shared = strand.settings(g["hair"])
    strands = []
    for i, points, hair, show in _row(g, guide_of(g, head)):
        own = {k: v for k, v in hair.items() if v != shared[k]}
        strands.append(
            {
                "id": f"s{i + 1}",
                "name": f"{g['name']}{i + 1}",
                "show": show,
                "points": np.round(points, 5).tolist(),
                "hair": own,
            }
        )
    del g["fill"], g["each"]
    g["kind"], g["strands"] = "draw", strands
    return g


def _cap(group, head):
    """The hair next to the skin: one plate over the skull, cut out round the face."""
    b = {k: float(group["base"].get(k, p["start"])) for k, p in BASE.items()}
    net = guide.Guide(
        head, {"offset": 0.025, "fit_x": 1, "fit_y": 1, **group["guide"], "height": b["drop"], "clear": 0}
    )
    round_, down = 40, 14
    a = np.arange(round_) * 360 / round_
    front = np.minimum(a, 360 - a)
    open_ = np.clip((b["face_wide"] + 25 - front) / 50, 0, 1)
    rim = 1 - b["face"] * open_ * open_ * (3 - 2 * open_)
    t = np.linspace(0, 1, down + 1)[1:]
    q = guide.polar(np.repeat(a, down), (rim[:, None] * t).ravel())
    q = np.concatenate([np.zeros((1, 2)), q])
    points, way = net.put(q, np.zeros(len(q))), net.out(q)
    # over the real skin, ears and all: where that stands higher than the smooth net, the plate rises with it
    rise = np.zeros(len(points))
    for i, (p, w) in enumerate(zip(points.tolist(), way.tolist(), strict=True)):
        hit = head.tree.ray_cast([a + 0.5 * b for a, b in zip(p, w, strict=True)], [-b for b in w], 0.6)
        if hit[0] is not None:
            rise[i] = max(0, 0.5 - hit[3] + 0.025)
    ring = rise[1:].reshape(round_, down)
    ring = np.maximum.reduce([np.roll(ring, k, 0) for k in (-1, 0, 1)])
    points = points + way * np.concatenate([rise[:1], ring.ravel()])[:, None]
    at = 1 + np.arange(round_)[:, None] * down + np.arange(down)[None]
    nxt = np.roll(at, -1, 0)
    sides = np.stack([at[:, :-1], at[:, 1:], nxt[:, 1:], nxt[:, :-1]], -1)
    # four-sided at the crown as well: two columns share a face there
    faces = [(0, int(at[i, 0]), int(at[i + 1, 0]), int(at[(i + 2) % round_, 0])) for i in range(0, round_, 2)]
    # where an ear still comes through, the column ends above it
    tree = BVHTree.FromPolygons(points.tolist(), sides.reshape(-1, 4).tolist())
    keep = np.ones(sides.shape[:2], bool)
    for f, _ in tree.overlap(head.tree):
        keep[f // (down - 1), f % (down - 1) :] = False
    faces += sides[keep].tolist()
    used = np.unique(np.array(faces))
    new = np.full(len(points), -1)
    new[used] = np.arange(len(used))
    points, way, faces = points[used], way[used], new[np.array(faces)].tolist()
    meta = {
        "group": group["name"],
        "name": [group["name"]],
        "split": [(0, 0)],
        "lines": [[]],
        "face": [0] * len(faces),
        "at": np.zeros((len(points), 3), int),
    }
    faces = [tuple(f) for f in faces]
    # the subdivided plate lies a little deeper than its corners: lift those under which the skin still comes out
    rows, cols, weights, fine = stencil((points, faces, None, {}, [], meta))
    fine = np.asarray(fine)
    for _ in range(6):
        at = np.stack([np.bincount(rows, weights * points[cols, k]) for k in range(3)], 1)
        hit = {f for f, _ in BVHTree.FromPolygons(at.tolist(), fine.tolist()).overlap(head.tree)}
        if not hit:
            break
        low = np.zeros(len(points), bool)
        low[cols[np.isin(rows, fine[sorted(hit)])]] = True
        points = points + way * (0.012 * low)[:, None]
    return points, faces, None, {}, [], meta


def guide_of(group, head):
    at = dict(group["guide"])
    return guide.Guide(head, at, at.pop("points", None))


def build_group(group, head, under=None):
    """The mesh of one group in head units, or nothing when all of it is hidden or empty. `under`: a tree of the hair that
    lies further in; what is cut out of one sheet is laid over it."""
    if group["kind"] == "base":
        return _cap(group, head)
    net, locks = guide_of(group, head), []
    if group["kind"] == "fill":
        todo = [(f"{group['name']}·{i + 1}", p, h, s) for i, p, h, s in _row(group, net)]
    else:
        todo = [
            (s["name"], s["points"], strand.settings(group["hair"], s["hair"]), s.get("show", True))
            for s in group["strands"]
            if "from" not in s
        ]
    todo = [(name, points, hair) for name, points, hair, show in todo if show]
    if todo and any(sheet.wanted(hair) for *_, hair in todo):
        x = sheet.mesh(net, todo, group["name"], under)
    else:
        for name, points, hair in todo:
            locks.append((name, *strand.rings(net, points, hair), hair["section"]))
        x = strand.mesh(locks, group["name"], net.axis) if locks else None
    for s in group.get("strands", []):
        if "from" in s and s.get("show", True):
            if x is None:
                raise ValueError(f"{s['name']}要从别的头发里破出来，{group['name']}里还没有别的头发")
            hair = strand.settings(group["hair"], {"smoothness": 7, "root_in": 0}, s["hair"])
            x = sprout.grow(net, x, s["name"], s["points"], hair, below([x]), s["from"])
    return x


def build(style, head):
    """{object name: mesh} of all that is shown, and the layer of every group."""
    made: dict = {}
    for g in sorted(style["groups"], key=lambda g: PARTS[g["part"]]):
        if g["show"] and (x := build_group(g, head, below(made.values()))):
            made[f"Hair.{g['name']}"] = x
    order = [f"Hair.{g['name']}" for g in style["groups"]]
    return {k: made[k] for k in order if k in made}, layers(style)


def below(meshes):
    """One tree of all hair in `meshes`, or nothing when there is none."""
    points, faces, n = [], [], 0
    for x in meshes:
        points.append(np.asarray(x[0]))
        faces += [[v + n for v in f] for f in x[1]]
        n += len(x[0])
    return BVHTree.FromPolygons(np.concatenate(points).tolist(), faces) if faces else None


def layers(style):
    return {g["name"]: PARTS[g["part"]] for g in style["groups"]}


def dump(style):
    return json.dumps(style, ensure_ascii=False)


def load(text):
    """A style from a file: everything in it goes through the same checks as a slider."""
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise ValueError(f"发型文件读不了：{error}") from None
    if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("groups"), list):
        raise ValueError("这不是发型文件，或版本不对")
    out = new()
    try:
        for g in raw["groups"]:
            made = add_group(
                out,
                g["part"],
                g["kind"],
                g["name"],
                guide=g.get("guide"),
                hair=g.get("hair"),
                fill=g.get("fill"),
                base=g.get("base"),
            )
            made["show"] = bool(g.get("show", True))
            for n, hair in g.get("each", {}).items():
                for key, value in hair.items():
                    change(made, f"each.{n}.{key}", value)
            for s in g.get("strands", []):
                one = add_strand(made, s["points"], s.get("name", ""), **s.get("hair", {}))
                one["show"] = bool(s.get("show", True))
                if "from" in s:
                    one["from"] = str(s["from"])
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"发型文件缺了东西：{error}") from None
    return out


def merge(style, other, parts=()):
    """Take groups of another style over, all or only some parts. There is one base hair at most: the one already there stays."""
    taken = []
    for g in other["groups"]:
        if parts and g["part"] not in parts:
            continue
        if g["kind"] == "base" and any(q["kind"] == "base" for q in style["groups"]):
            continue
        g = copy.deepcopy(g)
        names = {q["name"] for q in style["groups"]}
        g["id"] = _free({q["id"] for q in style["groups"]}, "g")
        if g["name"] in names:
            g["name"] = _free(names, group_word(g["name"]))
        style["groups"].append(g)
        taken.append(g["name"])
    return taken
