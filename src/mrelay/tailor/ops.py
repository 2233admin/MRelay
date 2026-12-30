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
from . import (
    bake,
    blocks,
    draft,
    dress,
    figure,
    finish,
    lay,
    logic,
    move,
    norms,
    paper,
    pattern,
    rest,
    seal,
    shapes,
    tape,
)

_JOBS: dict[str, Any] = {}
_WORKER = Path(__file__).with_name(logic.WORKER)
_MOVER = Path(__file__).with_name("move_worker.py")
_NAME = Param("name", "str", "衣服名", required=True)
_STRENGTHEN = Param(
    "strengthen", "float", "穿的时候布临时硬几倍，好摆平；细化时恢复", default=1.0, min=1.0, max=20.0
)
_PATTERN = Param("pattern", "str", "版图 JSON，或项目里 .json 文件的路径", required=True)

_FORMAT = (
    'Pattern JSON in metres: {"mesh": 0.013, "seconds": 10, "cloths": {name: {"young", "bend", "density", '
    '"friction", "strain", "color"}}, "pieces": {name: {"cloth", "shape", "lines", "place"}}, '
    '"seams": [["Front.hem", "Skirt.waist[0:0.5]"]], "stages": [[names]]}. '
    "A name ending in * is a left and a right piece. Outlines run counter-clockwise. "
    'shape: {"kind": "strip", "long", "high", "top"} has edges bottom, end 1, top, end 2; '
    '{"kind": "sector", "inner", "high", "sweep"} has hem, end 1, waist, end 2; '
    '{"edges": {name: line of 2 points, or 4 Bezier points, or a list of those}}. '
    '{"kind": "leaf", "inner", "high", "point"} is the turned-down part of a collar: outer, inner, end 1, 2. '
    "lines are inner sewing lines, written like edges. "
    '"fused": true on a piece irons a firm lining on (collar, cuff, placket); "press": {line: 170} '
    'folds it there; a seam\'s third entry {"fold": 170} folds the first piece over the second. '
    f"place.kind: {', '.join(sorted(lay.WAYS))}. The longer edge of a seam is gathered. "
    '"frills": {name: {"on": ["Skirt.hem"], "ratio": 1.8, "high": 0.06, "cloth", "closed", "waves", "flare", '
    '"gap", "mesh"}} writes a gathered strip, its seams and its stage by itself. '
    '"tacks": [["Bow", [x, y], "Waistband"]] holds a spot on the piece under it. '
    'A cloth also has "thread" (mm, the weave you see) and "twill", and "fine" for tailor.refine. '
    'Instead of outlines, draft like a pattern maker: "size" (from tailor.measure) and "draft", a '
    "list of steps "
    f'{{"do": {" | ".join(draft.STEPS)}}}; see tailor.steps. A piece may have "allowance": {{edge: metres}}. '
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
    axes = tape.bends(points, faces, dress.guides(points))
    got = tape.measure(points, faces, axes)
    return {**got, "size": tape.sizes(points, faces, axes, got)}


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
    out = {
        "path": str(path),
        "pieces": len(plan.outline),
        "seams_cm": seams,
        "warnings": plan.warnings() + paper.faults(plan),
    }
    return Result(True, f"{v['name']}：{len(plan.outline)} 块板片，{len(seams)} 条缝", out)


def _paper(ctx, v):
    plan = _read(v)
    folder = _folder(v["name"]) / "paper"
    folder.mkdir(exist_ok=True)
    pieces = paper.sheets(plan, v["allowance"] / 1000, v["hem"] / 1000)
    across = max(v["roll"], max(float(p.cut[:, 0].max() - p.cut[:, 0].min()) for p in pieces) + 0.02)
    placed, tall = paper.laid(pieces, across)
    size = (across, tall + 0.06)
    (folder / "pattern.svg").write_text(paper.svg(placed, size), encoding="utf-8")
    (folder / "pattern.dxf").write_text(paper.dxf(pieces, v["name"]), encoding="ascii")
    (folder / "pattern.pdf").write_bytes(paper.pdf(placed, size)[0])
    tiled, pages = paper.pdf(placed, size, v["paper"])
    (folder / f"pattern-{v['paper']}.pdf").write_bytes(tiled)
    out = {
        "folder": str(folder), "pieces": [{"name": p.title, "cut": p.times, "cloth": p.cloth} for p in
        pieces],
        "cloth_m": paper.cloth_needed(pieces, v["roll"]), "roll_m": v["roll"], "pages": pages,
        "warnings": plan.warnings() + paper.faults(plan),
    }  # fmt: skip
    said = f"{v['name']}：{len(pieces)} 种裁片，{pages} 页 {v['paper']}，{len(out['warnings'])} 处要改"
    return Result(True, said, out)


def _norms(ctx, v):
    if not v["pattern"]:
        return Result(True, f"{len(norms.TABLE)} 条真实尺寸，每条带出处", {"table": norms.table()})
    plan = _read(v)
    odd, blank = norms.compare(plan), norms.unread(plan)
    said = f"{len(odd)} 处和真实衣服不一样，{len(blank)} 种裁片还没写参考了哪份资料"
    return Result(not odd, said, {"differs": odd, "no_reference": blank, "table": norms.table()})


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
    for cloth in plan.cloths.values():
        cloth["bend"] *= v["strengthen"]
    work, start = dress.dress(
        ctx,
        plan.upto(0),
        prefs.project_root() / "tailor" / "mannequin.blend",
        body,
        axes,
        v["lift"],
        v["detail"],
    )
    got = _hung(v["name"], path, work, start)
    if more := len(set(plan.layer.values())) - 1:
        got.message += f"；停稳后还有 {more} 层，用 tailor.layer"
    if odd := norms.compare(plan):
        got.outputs["norms"] = odd
        got.message += f"；{len(odd)} 处尺寸和真实衣服不一样，看 norms"
    return got


def _refine(ctx, v):
    plan = _read(v)
    path = _folder(v["name"]) / "dressed.blend"
    if Path(bpy.data.filepath).parent == path.parent:
        raise ValueError("name 换一个新名字，上一级要留着")
    for cloth in plan.cloths.values():
        cloth.update(cloth["fine"])
    return _hung(v["name"], path, *dress.refine(ctx, plan, v["detail"], path))


def _layer(ctx, v):
    plan = _read(v)
    path = _folder(v["name"]) / "dressed.blend"
    if Path(bpy.data.filepath).parent == path.parent:
        raise ValueError("name 换一个新名字，上一层要留着")
    for cloth in plan.cloths.values():
        cloth["bend"] *= v["strengthen"]
    number, work, start = dress.layer(ctx, plan, v["detail"], path)
    got = _hung(v["name"], path, work, start)
    more = len({k for k in plan.layer.values() if k > number})
    got.message += f"；这是第 {number + 1} 层，" + (f"后面还有 {more} 层" if more else "都穿上了，接下来细化")
    return got


def _hung(name, path, work, start):
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    faces = sum(len(p.obj.data.polygons) for p in work.pieces.values())
    ready = not any(start[k] for k in ("crossing", "off_pattern", "over_strain", "swapped"))
    said = "可以解算"
    if start["swapped"]:
        said = f"缝线把身体左右接反了：{'、'.join(start['swapped'][:5])}，改 seams"
    elif start["crossing"]:
        said = f"还有 {start['crossing']} 处相交，先改摆位"
    elif start["off_pattern"]:
        said = f"{'、'.join(list(start['off_pattern'])[:5])} 起始长度离板片太远，解算会拒绝"
    elif start["over_strain"]:
        said = f"{'、'.join(start['strained'][:5])} 有三角形起始拉得太长，解算会拒绝"
    out = {"path": str(path), "faces": faces, "start": start, "notes": work.notes}
    return Result(ready, f"{name}：{len(work.pieces)} 块，{faces} 面，{said}", out)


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


def _move(ctx, v):
    plan, folder = _read(v), _folder(v["name"])
    if Path(bpy.data.filepath).parent == folder or (folder / "solved.blend").is_file():
        raise ValueError("name 换一个新名字，停稳的那一级要留着")
    if _now(folder) == "running":
        raise ValueError(f"{v['name']} 还在解算")
    python = Path(v["python"]).expanduser()
    if not python.is_absolute() or not python.is_file():
        raise ValueError("python 填装了 newton 的那个 Python 的完整路径")
    try:
        procenv.resolve(prefs.process_policy(), python)
    except procenv.ProcessDenied:
        raise ValueError(f"先在 MRelay 偏好设置的外部程序里登记 {python}") from None
    if v["body"]:
        body = bpy.data.objects.get(v["body"])
    else:
        body = ctx.scene.get(dress.BODY) or bpy.data.objects.get(dress.FIGURE)
    if body is None or body.type != "MESH":
        raise ValueError(f"没有网格 {v['body'] or '身体'}")
    folder.mkdir(parents=True, exist_ok=True)
    for old in ("report.json", "moved.npz", "worker.log"):
        (folder / old).unlink(missing_ok=True)
    how = {"substeps": v["substeps"], "iterations": v["iterations"]}
    got = move.pack(ctx, plan, body, v["start"], v["end"], v["keep"], folder, how)
    command = [str(python), str(_MOVER), str(folder), v["device"]]
    proc = procenv.spawn(
        prefs.process_policy(),
        command,
        feature="tailor.move",
        cwd=folder,
        quiet=True,
        env_allow=frozenset({"PROGRAMDATA", "CUDA_PATH"}),
    )
    _JOBS[folder] = proc
    said = f"{v['name']}：{got['faces']} 面跟着 {body.name} 动，用 tailor.status 看进度，完成后 tailor.moved"
    return Result(True, said, {**got, "pid": proc.pid})


def _moved(ctx, v):
    plan, folder = _read(v), _folder(v["name"])
    if _now(folder) != "done" or not (folder / "moved.npz").is_file():
        raise ValueError(f"{v['name']} 还没算完，先看 tailor.status")
    found = move.show(ctx, plan, folder, v["start"] if v["start"] >= 0 else None)
    good = not found["through"] and found["stretch"] < 1.1 and not found["torn"]
    said = f"{found['frames']} 帧；最多一帧有 {found['through']} 个点在身体里，"
    said += f"布最多比开始时长 {found['stretch']:.2f} 倍"
    if found["torn"]:
        said += f"；第 {found['torn_frame'] + 1} 帧有 {found['torn']} 个面被扯住"
    return Result(good, said, found)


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
    made = next((f for f in ("solved.blend", "moved.npz") if (folder / f).is_file()), "")
    result = str(folder / made) if now == "done" and made else ""
    moved = told.get("rest") or {}
    said = told.get("error", "")
    if now == "failed" and not said:
        proc, log = _JOBS.get(folder), folder / "worker.log"
        code = proc.poll() if proc else None
        said = f"解算程序在 {told.get('step', '启动')} 这一步自己退了" + (f"，代码 {code}" if code else "")
        if log.is_file():
            told["trace"] = log.read_text(encoding="utf-8", errors="replace")[-1800:]
    if now == "done":
        said = "布停稳了" if moved.get("settled") else "时间用完布还没停，把版图的 seconds 加大再算"
        if made == "moved.npz":
            said = "动作算完了，用 tailor.moved 放到板片上"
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
    # what is left of a seam is closed by tailor.finish, up to a width that is no fault of the pattern
    small = {n: mm for n, mm in found["open_seams_mm"].items() if mm <= 1000 * seal.MOST}
    found["closed_in_finish_mm"] = small
    found["open_seams_mm"] = {n: mm for n, mm in found["open_seams_mm"].items() if n not in small}
    loose = len(found["open_seams_mm"])
    moving = found["speed_mm_s"] is not None and found["speed_mm_s"] > 2 * rest.SPEED
    off = found["away_from_seams"]
    said = f"{len(objects)} 件，相交 {found['total']} 对，其中 {off} 对不在缝边，{loose} 条缝没合拢"
    if loose:
        said += "".join(
            f"（{hint}）" for word, hint in OPEN.items() if any(word in s for s in found["open_seams_mm"])
        )
    if small:
        said += (
            f"，{len(small)} 条还差 {min(small.values())} 到 {max(small.values())} 毫米，tailor.finish 会合上"
        )
    if moving:
        said += f"，布还没停（每秒 {found['speed_mm_s']:.0f} 毫米）"
    if found["rough"]:
        said += f"，{len(found['rough'])} 块不平整：{'、'.join(list(found['rough'])[:6])}"
    return Result(not off and not loose and not moving and not found["rough"], said, found)


# what a fitter lets out when a seam stays open
OPEN = {
    "armhole": "袖窿没合上：后背和肩太窄就加 fit 的 back、shoulder，袖山太低就加 sleeve 的 cap",
    "shoulder": "肩缝没合上：衣长不够，加 fit 的 long",
    "waist": "腰缝没合上：腰太紧或衣长不够，加 waist ease 或 fit 的 long",
}


def _bake(ctx, v):
    plan = _read(v)
    colour = None
    if v["color"]:
        path = project_path(v["color"], prefs.project_root())
        if not path.is_file():
            raise ValueError(f"找不到图片 {path}")
        colour = bpy.data.images.load(str(path), check_existing=True)
    if bake.NAME in bpy.data.objects:
        raise ValueError(f"场景里已有 {bake.NAME}，先改名或删掉")
    obj, got = bake.bake(plan, _folder(v["name"]) / "maps", v["detail"], int(v["size"]), colour)
    bake.shown(obj)
    path = _folder(v["name"]) / "light.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    said = f"{got['fine_faces']} 面的褶皱烘到 {got['faces']} 面的网格，每格 {got['texel_mm']} 毫米"
    return Result(True, said, {**got, "path": str(path)})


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
        "distance from the shoulder. `size` goes into a pattern as it is, for its draft.",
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
        id="tailor.norms",
        label="和真实衣服比尺寸",
        description="What real garments measure (bows, ruffles, gathers, flared skirts, bands), each with "
        "the page it was read on; with a pattern, what in it lies outside. For each part look up sewing "
        "instructions with sizes first, draft from them, and name the page in the pattern's refs.",
        params=(Param("pattern", "str", "版图 JSON 或 .json 路径；空着只列表", default=""),),
        run=_norms,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.steps",
        label="制版步骤说明",
        description='How to draft with the steps of a pattern\'s "draft": blocks from measurements, darts '
        "turned, style lines cut, cloth spread, pleats, cut on the fold. Read this before writing one.",
        params=(),
        run=lambda ctx, v: Result(True, "制版步骤", {"text": draft.__doc__, "waist_darts": blocks.WAIST}),
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.paper",
        label="出真实纸样",
        description="The same pattern as real paper patterns to cut and sew: seam allowance, notches, "
        "numbered seams, darts, grain line, how often to cut and how much cloth. Writes tailor/<name>/paper: "
        "SVG and PDF at full size, a PDF tiled for a home printer, and DXF (AAMA/ASTM) for pattern CAD "
        "and Marvelous Designer.",
        params=(
            _NAME,
            _PATTERN,
            Param("paper", "enum", "家用打印纸", default="A4", choices=tuple(paper.PAPER)),
            Param("allowance", "float", "缝份，毫米", default=10.0, min=0.0, max=50.0),
            Param("hem", "float", "下摆和袖口折边留多少，毫米", default=30.0, min=0.0, max=100.0),
            Param("roll", "float", "布的门幅，米", default=1.45, min=0.5, max=3.0),
        ),
        run=_paper,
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
            _STRENGTHEN,
        ),
        run=_dress,
    )
)
REGISTRY.add(
    Operation(
        id="tailor.layer",
        label="再穿一层",
        description='Put the next of the pattern\'s "layers" on over what hangs still, as one drapes in '
        "Marvelous Designer: inner pieces first, then what is sewn onto them. Open the solved.blend "
        "of the layer before, give a new name, then tailor.solve. When all are on, tailor.refine.",
        params=(
            Param("name", "str", "这一层存成什么名字", required=True),
            _PATTERN,
            Param("detail", "float", "网格间距乘多少，和上一层一样", default=1.0, min=0.25, max=3.0),
            _STRENGTHEN,
        ),
        run=_layer,
    )
)
REGISTRY.add(
    Operation(
        id="tailor.refine",
        label="细化一级",
        description="Go on from a solved garment with a finer mesh. Open its solved.blend, give a new "
        "name: the pieces are cut finer and hung exactly as they hang, so the next tailor.solve keeps the "
        "large folds and adds smaller ones. The pattern must have the same pieces and outlines. A "
        'cloth\'s "fine": {"bend": 2} holds from here on: a stiffer cloth finds the large shape, a soft one '
        "the small folds. Go 1, 0.5, 0.35; look at each level first.",
        params=(
            Param("name", "str", "这一级存成什么名字", required=True),
            _PATTERN,
            Param("detail", "float", "网格间距乘多少，比上一级小", default=0.5, min=0.25, max=1.0),
        ),
        run=_refine,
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
        id="tailor.move",
        label="衣服跟着动作",
        description="Let the settled garment follow a moving body, on the GPU, with newton-physics in a "
        "Python of its own (pip install newton). Open the solved.blend, animate the body (keys, armature, "
        "shape keys; same points every frame) so that frame `start` is the pose the cloth rests on, then "
        "call this with a new name. tailor.status follows it, tailor.moved plays the result on the pieces. "
        "ZOZO's solver sews and drapes; this one only moves what is sewn. `keep` is how much of the hanging "
        "folds the cloth keeps: 0 forgets them, 1 sets them hard; pressed lines always keep.",
        params=(
            Param("name", "str", "这段动作存成什么名字", required=True),
            _PATTERN,
            Param("python", "str", "装了 newton 的 Python 的完整路径", required=True),
            Param("body", "str", "会动的身体，空着就是穿衣服的那个", default=""),
            Param("start", "int", "动作从第几帧开始", default=1),
            Param("end", "int", "到第几帧", required=True),
            Param("keep", "float", "垂下来的褶记住多少", default=0.8, min=0.0, max=1.0),
            Param("substeps", "int", "一帧分几步，0 是按身体的快慢自己定", default=0, min=0, max=80),
            Param("iterations", "int", "每步迭代几次", default=25, min=2, max=60),
            Param("device", "enum", "用什么算", default="cuda:0", choices=("cuda:0", "cpu")),
        ),
        run=_move,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.moved",
        label="放上动作结果",
        description="Play a finished tailor.move on the pieces on screen (the solved.blend it was started "
        "from) and say how well it went: points inside the body, and how far the cloth was stretched. "
        "tailor.finish may run before or after.",
        params=(
            _NAME,
            _PATTERN,
            Param("start", "int", "从第几帧放，-1 是解算时的那一帧", default=-1, min=-1),
        ),
        run=_moved,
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
        description="数当前帧布和身体、布和布相交的面，指出有多少不在缝边，列出没合拢的缝（毫米）和不平整的板片，并说明原因",
        params=(Param("objects", "str", "物体名，逗号分隔；留空查人台和全部板片", default=""),),
        run=_check,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="tailor.bake",
        label="细褶烘成贴图",
        description="In the solved.blend of the finest level: make a light mesh of the same garment whose UV "
        "map is the pattern sheet, and bake the fine folds into it as normal, height and cavity maps. "
        "Nothing is unwrapped and no ray is cast. Writes tailor/<name>/maps/ and light.blend; maps/guide.svg "
        "shows where each piece lies, to paint a colour map on, which `color` then puts on the light mesh.",
        params=(
            Param("name", "str", "存成什么名字", required=True),
            _PATTERN,
            Param("detail", "float", "轻网格的间距乘多少，越大面越少", default=1.0, min=0.5, max=4.0),
            Param("size", "enum", "贴图边长", default="4096", choices=("1024", "2048", "4096", "8192")),
            Param("color", "str", "画在 guide.svg 上的颜色图，项目里的路径，可留空", default=""),
        ),
        run=_bake,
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
