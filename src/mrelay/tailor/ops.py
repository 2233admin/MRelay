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
from . import dress, lay, logic, pattern

_JOBS: dict[str, Any] = {}
_WORKER = Path(__file__).with_name(logic.WORKER)
_NAME = Param("name", "str", "衣服名", required=True)
_PATTERN = Param("pattern", "str", "版图 JSON，或项目里 .json 文件的路径", required=True)

_FORMAT = (
    'Pattern JSON in metres: {"mesh": 0.013, "frames": 70, "cloths": {name: {"young", "bend", "density", '
    '"friction", "strain", "color"}}, "pieces": {name: {"cloth", "shape", "lines", "place"}}, '
    '"seams": [["Front.hem", "Skirt.waist[0:0.5]"]], "stages": [[names]]}. '
    "A name ending in * is a left and a right piece. Outlines run counter-clockwise. "
    'shape: {"kind": "strip", "long", "high", "top"} has edges bottom, end 1, top, end 2; '
    '{"kind": "sector", "inner", "high", "sweep"} has hem, end 1, waist, end 2; '
    '{"edges": {name: line of 2 points, or 4 Bezier points, or a list of those}}. '
    "lines are inner sewing lines, written like edges. "
    f"place.kind: {', '.join(sorted(lay.WAYS))}. The longer edge of a seam is gathered. "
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
    work, start = dress.dress(
        ctx, plan, prefs.project_root() / "tailor" / "mannequin.blend", body, axes, v["lift"]
    )
    path = _folder(v["name"]) / "dressed.blend"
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
    running = _JOBS.get(v["name"])
    if running is not None and running.poll() is None:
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
    _JOBS[v["name"]] = proc
    return Result(True, f"{v['name']} 开始解算，用 tailor.status 看进度", {"pid": proc.pid})


def _status(ctx, v):
    folder, proc = _folder(v["name"]), _JOBS.get(v["name"])
    told = logic.report(folder / "report.json")
    if proc is None and not told:
        raise ValueError(f"{v['name']} 没有解算过")
    now = logic.state(proc.poll() if proc is not None else 0, told)
    result = str(folder / "solved.blend") if now == "done" else ""
    return Result(
        now != "failed",
        f"{v['name']}：{now} {told.get('error', '')}".strip(),
        {**told, "state": now, "result": result},
    )


def _check(ctx, v):
    names = [n.strip() for n in v["objects"].split(",") if n.strip()]
    missing = [n for n in names if n not in bpy.data.objects]
    if missing:
        raise ValueError(f"没有物体：{', '.join(missing)}")
    objects = [bpy.data.objects[n] for n in names] or [
        o
        for o in ctx.scene.objects
        if o.type == "MESH" and (o.name == dress.FIGURE or "Pattern" in o.data.uv_layers)
    ]
    if not objects:
        raise ValueError("场景里没有板片，写明 objects")
    found = dress.check(objects)
    loose = len(found["open_seams_mm"])
    off = found["away_from_seams"]
    said = f"{len(objects)} 件，相交 {found['total']} 对，其中 {off} 对不在缝边，{loose} 条缝没合拢"
    return Result(not off and not loose, said, found)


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
            Param("body", "str", "穿在哪个网格上，留空用插件自带的 169 厘米人台", default=""),
            Param("axes", "str", '自己的身体要写的轴 JSON {"arm L": [[起点],[方向]]}', default=""),
            Param("lift", "float", "人台手臂抬高的角度", default=40.0, min=0.0, max=80.0),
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
