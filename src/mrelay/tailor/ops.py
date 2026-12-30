# SPDX-License-Identifier: GPL-3.0-only
"""tailor.*: a picture is read into flat pieces by the agent; these cut, sew, solve and check them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import bpy

from ..blender import prefs
from ..core import procenv
from ..core.ops import REGISTRY, Operation, Param, Result, inside, project_path
from . import dress, figure, finish, lay, logic, pattern, rest, shapes, tape

_JOBS: dict[str, Any] = {}
_WORKER = Path(__file__).with_name(logic.WORKER)
_NAME = Param("name", "str", "衣服名", required=True)
_PATTERN = Param("pattern", "str", "版图 JSON，或项目里 .json 文件的路径", required=True)

_FORMAT = (
    'Pattern JSON in metres: {"mesh": 0.013, "seconds": 10, "cloths": {name: {"young", "bend", "density", '
    '"friction", "strain", "color"}}, "pieces": {name: {"cloth", "shape", "lines", "place"}}, '
    '"seams": [["Front.hem", "Skirt.waist[0:0.5]"]], "stages": [[names]]}. '
    "A name ending in * is a left and a right piece. Outlines run counter-clockwise. "
    'shape: {"kind": "strip", "long", "high", "top"} has edges bottom, end 1, top, end 2; '
    '{"kind": "sector", "inner", "high", "sweep"} has hem, end 1, waist, end 2; '
    '{"edges": {name: line of 2 points, or 4 Bezier points, or a list of those}}. '
    "lines are inner sewing lines, written like edges. "
    f"place.kind: {', '.join(sorted(lay.WAYS))}. The longer edge of a seam is gathered. "
    '"frills": {name: {"on": ["Skirt.hem"], "ratio": 1.8, "high": 0.06, "cloth", "closed", "waves", "flare", '
    '"gap", "mesh"}} writes a gathered strip, its seams and its stage by itself. '
    '"tacks": [["Bow", [x, y], "Waistband"]] holds a spot on the piece under it. '
    "The solve ends when the cloth rests, at the latest after `seconds`. "
    "The first stage is drawn onto the body, later ones hang loose and the solve closes their seams."
)


def _read(v) -> pattern.Pattern:
    text = v["pattern"].strip()
    if not text.startswith("{"):
        path = project_path(text, prefs.project_root())
        if path.suffix != ".json" or not path.is_file():
            raise ValueError(f"找不到版图文件：{path}")
        text = path.read_text(encoding="utf-8")
    try:
        return pattern.Pattern(json.loads(text))
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        raise ValueError(f"版图 JSON 写错了：{type(error).__name__} {error}") from None


def _folder(name: str) -> Path:
    root = prefs.project_root()
    folder = inside(logic.folder(root, name), root)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _body(ctx, v):
    if v["name"] in bpy.data.objects:
        raise ValueError(f"场景里已有 {v['name']}")
    shape = {k: v[k] for k in ("woman", "height", "weight", "muscle", "proportions", "bust", "waist", "hips")}
    obj = figure.make(v["name"], **shape)
    got = _girths(obj)
    return Result(True, f"{obj.name}：{_said(got)}", got)


def _girths(obj):
    points, faces = dress.world(obj), dress.triangles(obj.data)
    return tape.measure(points, faces, tape.bends(points, faces, dress.guides(points)))


def _said(got):
    return "身高 {:.0f}，胸 {:.0f}，腰 {:.0f}，臀 {:.0f} 厘米".format(
        got["height"] * 100, *(got[k][1] * 100 for k in ("bust", "waist", "hip"))
    )


def _measure(ctx, v):
    obj = bpy.data.objects.get(v["body"])
    if obj is None or obj.type != "MESH":
        raise ValueError(f"没有网格 {v['body']}")
    got = _girths(obj)
    return Result(True, f"{obj.name}：{_said(got)}", got)


def _sheet(ctx, v):
    plan = _read(v)
    path = _folder(v["name"]) / "pattern.svg"
    path.write_text(pattern.sheet(plan), encoding="utf-8")
    seams = [
        f"{a[0]}.{a[1]} {x * 100:.1f} - {b[0]}.{b[1]} {y * 100:.1f}"
        for (a, b), (x, y) in zip(plan.seams, plan.seam_lengths(), strict=True)
    ]
    out = {"path": str(path), "pieces": len(plan.outline), "seams_cm": seams, "warnings": plan.warnings()}
    return Result(True, f"{v['name']}：{len(plan.outline)} 块板片，{len(seams)} 条缝", out)


def _dress(ctx, v):
    plan = _read(v)
    dress.api()
    body = None
    if v["body"]:
        body = bpy.data.objects.get(v["body"])
        if body is None or body.type != "MESH":
            raise ValueError(f"没有网格 {v['body']}")
    taken = sorted({*plan.outline, *([] if body else [dress.FIGURE])} & set(bpy.data.objects.keys()))
    if taken:
        raise ValueError(f"场景里已有同名物体：{', '.join(taken)}")
    try:
        axes = json.loads(v["axes"]) if v["axes"] else {}
    except ValueError:
        raise ValueError('axes 写成 {"arm L": [[起点], [方向]], ...}') from None
    path = _folder(v["name"]) / "dressed.blend"
    work, start = dress.dress(
        ctx, plan, prefs.project_root() / "tailor" / "mannequin.blend", body, axes, v["lift"], v["detail"]
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    faces = sum(len(p.obj.data.polygons) for p in work.pieces.values())
    ready = not start["crossing"]
    said = "可以解算" if ready else f"还有 {start['crossing']} 处相交，先改摆位"
    out = {"path": str(path), "faces": faces, "start": start, "notes": work.notes}
    return Result(ready, f"{v['name']}：{len(work.pieces)} 块，{faces} 面，{said}", out)


def _solve(ctx, v):
    folder = _folder(v["name"])
    blend = folder / "dressed.blend"
    if not blend.is_file():
        raise ValueError("先运行 tailor.dress")
    if _now(folder) == "running":
        raise ValueError(f"{v['name']} 还在解算")
    home = Path(v["solver"]).expanduser()
    if not home.is_absolute() or not (home / "target").is_dir():
        raise ValueError("solver 填 ppf-contact-solver 发行包解压后的文件夹（里面有 target）")
    for old in ("report.json", "solved.blend"):
        (folder / old).unlink(missing_ok=True)
    command = logic.argv(bpy.app.binary_path, _WORKER, blend, home, v["device"])
    allow = frozenset(
        {"PROGRAMDATA", "PROGRAMFILES", "CUDA_PATH", "DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY"}
    )
    proc = procenv.spawn(
        prefs.process_policy(), command, feature="tailor.solve", cwd=folder, quiet=True, env_allow=allow
    )
    _JOBS[folder] = proc
    return Result(True, f"{v['name']} 开始解算，用 tailor.status 看进度", {"pid": proc.pid})


def _now(folder):
    """Where the solve of this garment stands, also one that an earlier Blender started."""
    path, proc = folder / "report.json", _JOBS.get(folder)
    if proc is None:
        return logic.state(0, logic.report(path), logic.quiet(path))
    code = proc.poll()
    if code is not None:
        procenv.stop(proc)  # with what it may have left running
    return logic.state(code, logic.report(path))


def _status(ctx, v):
    folder = _folder(v["name"])
    now, told = _now(folder), logic.report(folder / "report.json")
    if folder not in _JOBS and not told:
        raise ValueError(f"{v['name']} 没有解算过")
    result = str(folder / "solved.blend") if now == "done" else ""
    moved = told.get("rest") or {}
    said = told.get("error", "")
    if now == "done":
        said = "布停稳了" if moved.get("settled") else "时间用完布还没停，把版图的 seconds 加大再算"
    return Result(
        now != "failed" and (now != "done" or bool(moved.get("settled"))),
        f"{v['name']}：{now} {said}".strip(),
        {**told, "state": now, "result": result},
    )


def _check(ctx, v):
    names = [n.strip() for n in v["objects"].split(",") if n.strip()]
    missing = [n for n in names if n not in bpy.data.objects]
    if missing:
        raise ValueError(f"没有物体：{', '.join(missing)}")
    body = ctx.scene.get(dress.BODY) or bpy.data.objects.get(dress.FIGURE)
    objects = [bpy.data.objects[n] for n in names] or [
        o for o in ctx.scene.objects if o.type == "MESH" and (o == body or "Pattern" in o.data.uv_layers)
    ]
    if not objects:
        raise ValueError("场景里没有板片，写明 objects")
    found = dress.check(objects)
    loose = len(found["open_seams_mm"])
    moving = found["speed_mm_s"] is not None and found["speed_mm_s"] > 2 * rest.SPEED
    off = found["away_from_seams"]
    said = f"{len(objects)} 件，相交 {found['total']} 对，其中 {off} 对不在缝边，{loose} 条缝没合拢"
    if moving:
        said += f"，布还没停（每秒 {found['speed_mm_s']:.0f} 毫米）"
    return Result(not off and not loose and not moving, said, found)


def _finish(ctx, v):
    plan = _read(v)
    dress.api()
    got = finish.finish(plan, v["thickness"] / 1000, v["smooth"])
    lost = sum(got["off_cloth"].values())
    said = f"{got['trims']} 样配件，布厚 {v['thickness']:g} 毫米"
    if lost:
        said += f"，{len(got['off_cloth'])} 样伸到布外面"
    return Result(not lost, said, got)


REGISTRY.add(
    Operation(
        id="tailor.body",
        label="出人体",
        description="Make a realistic grown figure to dress, arms held off, with MPFB (MakeHuman for "
        "Blender; the user installs it, its bodies are CC0). Returns the girths, see tailor.measure.",
        params=(
            Param("name", "str", "物体名", default=dress.FIGURE),
            Param("woman", "float", "1 女，0 男", default=1.0, min=0.0, max=1.0),
            Param("height", "float", "高矮", default=0.6, min=0.0, max=1.0),
            Param("weight", "float", "胖瘦", default=0.42, min=0.0, max=1.0),
            Param("muscle", "float", "肌肉", default=0.5, min=0.0, max=1.0),
            Param("proportions", "float", "比例，1 最理想", default=1.0, min=0.0, max=1.0),
            Param("bust", "float", "胸", default=0.8, min=0.0, max=1.0),
            Param("waist", "float", "腰，负数更细", default=-0.6, min=-1.0, max=1.0),
            Param("hips", "float", "臀，正数更宽", default=0.25, min=-1.0, max=1.0),
        ),
        run=_body,
    )
)
REGISTRY.add(
    Operation(
        id="tailor.measure",
        label="量体",
        description="Tape-measure a figure in metres before drafting: bust, waist, hip, neck, height, "
        "and girths along trunk, legs and arms as [place, girth]. A place is a height; for arms it is the "
        "distance from the shoulder.",
        params=(Param("body", "str", "人体网格的名字", default=dress.FIGURE),),
        run=_measure,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.sheet",
        label="出版图",
        description="Check a clothing pattern and draw its pieces to scale as SVG, sewn edges in one colour. "
        + _FORMAT,
        params=(_NAME, _PATTERN),
        run=_sheet,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.dress",
        label="裁片上身",
        description="Cut the pattern's pieces into cloth, sew them and lay them on the body, ready "
        "to solve; saves tailor/<name>/dressed.blend. Needs the ZOZO Contact Solver add-on. "
        "Same pattern JSON as tailor.sheet.",
        params=(
            _NAME,
            _PATTERN,
            Param("body", "str", "穿在哪个网格上，留空用解算器自带的橱窗人台", default=""),
            Param("axes", "str", '自己的身体要写的轴 JSON {"arm L": [[起点],[方向]]}', default=""),
            Param("lift", "float", "人台手臂抬高的角度", default=40.0, min=0.0, max=80.0),
            Param(
                "detail", "float", "网格间距乘多少：1 试穿，0.5 左右出成品", default=1.0, min=0.25, max=3.0
            ),
        ),
        run=_dress,
    )
)
REGISTRY.add(
    Operation(
        id="tailor.solve",
        label="布料解算",
        description="另开一个 Blender，用 ppf-contact-solver 解算 tailor.dress 的结果，存成 solved.blend",
        params=(
            _NAME,
            Param("solver", "str", "ppf-contact-solver 解压后的文件夹", required=True),
            Param("device", "enum", "用什么算", default="CUDA", choices=("CUDA", "ROCM", "CPU")),
        ),
        run=_solve,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.status",
        label="解算进度",
        description="查看布料解算走到哪一步、第几帧，完成后给出文件",
        params=(_NAME,),
        run=_status,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.check",
        label="查衣服穿插",
        description="数当前帧布和身体、布和布相交的面，指出有多少不在缝边，并列出没合拢的缝（毫米）",
        params=(Param("objects", "str", "物体名，逗号分隔；留空查人台和全部板片", default=""),),
        run=_check,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.finish",
        label="衣服收尾",
        description="On the solved garment: join the seams, give the cloth its thickness, and put on "
        'the "trims" of the pattern, a list. {"kind": "stitch", "on": "Skirt.hem", "offset", "thread", '
        '"gap", "length", "color"} sews a visible row; '
        '{"kind": "hem", "on": "Piece.edge", "width", "layers"} turns an edge back; '
        '{"kind": "print", "on": "Piece", "at": [x, y], "size", "shapes": [{"color", "edges"}]} is a print; '
        f"solid ones are {', '.join(sorted(shapes.MADE))} "
        'with "on", "at", "size", "turn", "lift", "color", "metal", "color 2". '
        "`at` is in the flat piece's own metres; "
        '"toward": [x, y, z] picks the x that looks that way. '
        "Call it again after changing the list; nothing is solved.",
        params=(
            _PATTERN,
            Param("thickness", "float", "布的厚度，毫米", default=1.5, min=0.0, max=10.0),
            Param("smooth", "int", "每个面再细分几次，只影响显示", default=1, min=0, max=3),
        ),
        run=_finish,
    )
)
