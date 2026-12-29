# SPDX-License-Identifier: GPL-3.0-only
"""Working from a reference picture: find its camera, lay a flat part of it out straight, check a render."""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from ..agent.review.ops import _load_rgba
from ..core.ops import REGISTRY, Operation, Param, Result
from . import picture, picture_camera


def _read(path):
    return _load_rgba(Path(bpy.path.abspath(path)).expanduser()).astype(np.float64)[..., :3] / 255.0


def _boxes(text, name):
    boxes = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        try:
            box = tuple(float(n) for n in part.split(","))
        except ValueError:
            box = ()
        if len(box) != 4 or not all(0.0 <= n <= 1.0 for n in box) or min(box[2:]) <= 0:
            raise ValueError(f"{name} 要写成 左,上,宽,高，都是 0 到 1，多个用分号隔开：{part}")
        boxes.append(box)
    return boxes


def _write(rgb, path):
    """Saves rows-from-the-top display colours as a PNG."""
    path = Path(bpy.path.abspath(path)).expanduser()
    if path.suffix.lower() != ".png":
        raise ValueError(f"图片要存成 .png：{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = rgb.shape[:2]
    image = bpy.data.images.new("mrelay picture", width, height)
    try:
        flat = np.ones((height, width, 4), np.float32)
        flat[..., :3] = np.clip(rgb[::-1], 0.0, 1.0)
        image.pixels.foreach_set(flat.ravel())
        image.filepath_raw, image.file_format = str(path), "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
    return str(path)


def _compare(ctx, v):
    want, have = _read(v["reference"]), _read(v["render"])
    shapes = [p.shape[1] / p.shape[0] for p in (want, have)]
    if abs(shapes[0] / shapes[1] - 1) > 0.02:
        raise ValueError(f"两张图的宽高比不同（{shapes[0]:.3f} 和 {shapes[1]:.3f}），先裁成一样再比")
    area = _boxes(v["area"], "area")
    if len(area) > 1:
        raise ValueError("area 只能写一个区域")
    part, ignore = area[0] if area else None, v["ignore"].strip()
    ignore = _read(ignore) if ignore.lower().endswith(".png") else _boxes(ignore, "ignore")
    report = picture.compare(want, have, part, ignore)
    if v["sheet"].strip():
        report["sheet"] = _write(picture.sheet(want, have, part, ignore), v["sheet"])
    first = "；".join(p["text"] for p in report["problems"][:3])
    return Result(
        True,
        f"平均色差 {report['color_off']}。" + (f"先改：{first}" if first else "没有发现明显问题"),
        report,
    )


def _points(text, name):
    try:
        points = json.loads(text)
        rows = [[float(n) for n in row] for row in points]
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"{name} 要写成 JSON 数组，一点一对，例如 [[665, 574], [1203, 362]]：{error}"
        ) from None
    if not rows or any(len(r) != len(rows[0]) for r in rows) or not np.isfinite(rows).all():
        raise ValueError(f"{name} 每一项的数目要一样，并且都是数")
    return np.array(rows)


def _camera(ctx, v):
    height, width = _read(v["reference"]).shape[:2]
    points = _points(v["points"], "points")
    across, center = (_points(v[k], k) if v[k].strip() else None for k in ("across", "center"))
    found = picture_camera.solve(v["shape"], points, width, height, across, center)
    if found["off"] > 0.03 * width:
        raise ValueError(f"对不上：最远的点差 {found['off']:.0f} 像素。检查 points 的顺序和位置")
    if v["apply"]:
        scene = ctx.scene
        camera = scene.camera
        if camera is None or camera.type != "CAMERA":
            camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
            scene.collection.objects.link(camera)
            scene.camera = camera
        size = v["scale"]
        turn = Matrix(found["turn"]).to_4x4() @ Matrix.Diagonal((1, -1, -1, 1))
        turn.translation = [n * size for n in found["place"]]
        camera.matrix_world = turn
        lens = camera.data
        lens.type, lens.sensor_fit, lens.lens = "PERSP", "HORIZONTAL", found["lens"] * lens.sensor_width
        lens.shift_x, lens.shift_y = found["shift"]
        lens.clip_start = min(lens.clip_start, 0.01 * size)
        scene.render.resolution_x, scene.render.resolution_y = width, height
    shape = {k: round(n * v["scale"], 4) for k, n in found["shape"].items()}
    return Result(
        True, f"相机已对上，最远的点差 {found['off']:.1f} 像素；形状 {shape}", found | {"shape": shape}
    )


def _flatten(ctx, v):
    camera = ctx.scene.camera
    if camera is None or camera.type != "CAMERA" or camera.data.type != "PERSP":
        raise ValueError("先用 lookdev.picture_camera 把相机对上参考图")
    rgb = _read(v["reference"])
    height, width = rgb.shape[:2]
    lens = camera.data
    turn = np.array(camera.matrix_world.to_quaternion().to_matrix()) * [1, -1, -1]
    x, y, wide, tall = v["center_x"], v["center_y"], v["width"], v["height"] or v["width"]
    across = v["pixels"]
    down = max(1, round(across * tall / wide))
    pixel = wide / across
    grid = np.meshgrid(
        x - wide / 2 + (np.arange(across) + 0.5) * pixel,
        y + down * pixel / 2 - (np.arange(down) + 0.5) * pixel,
    )
    places = np.stack([grid[0].ravel(), grid[1].ravel(), np.full(across * down, v["level"])], 1)
    at, ahead = picture_camera.project(
        places, np.array(camera.matrix_world.translation), turn, lens.lens / lens.sensor_width,
        (lens.shift_x, lens.shift_y), width, height,
    )  # fmt: skip
    flat = picture_camera.sample(rgb, at, ahead).reshape(down, across, 3)
    if v["grid"] > 0:
        flat = picture_camera.ruled(flat, x - wide / 2, y + down * pixel / 2, 1 / pixel, v["grid"])
    path = _write(flat, v["output"])
    corner = [x - wide / 2, y + down * pixel / 2]
    out = {"path": path, "pixels_per_unit": 1 / pixel, "top_left": corner}
    if v["points"].strip():
        out["places"] = _on_level(_points(v["points"], "points"), camera, turn, v["level"], width, height)
    return Result(True, f"已校正成俯视图：{Path(path).name}，左上角在 {corner}，每像素 {pixel:.5g}", out)


def _on_level(points, camera, turn, level, width, height):
    """Where points of the picture lie on a level plane. None for one that looks past it."""
    if points.shape[1] != 2:
        raise ValueError("points 每一项是一个点 [x, y]")
    lens, place = camera.data, np.array(camera.matrix_world.translation)
    away = lens.lens / lens.sensor_width * width
    over = (points[:, 0] - width * (0.5 - lens.shift_x)) / away
    below = (points[:, 1] - height / 2 - width * lens.shift_y) / away
    ray = np.stack([over, below, np.ones(len(points))], 1) @ turn.T
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (level - place[2]) / ray[:, 2]
    met = place + ray * far[:, None]
    return [
        [round(float(n), 5) for n in spot[:2]] if np.isfinite(f) and f > 0 else None
        for spot, f in zip(met, far, strict=True)
    ]


_REFERENCE = Param("reference", "path", "参考图（PNG、JPEG、WebP）", required=True)

for operation in (
    Operation(
        id="lookdev.picture_compare",
        label="和参考图比对",
        description="渲染图和参考图比：每块颜色、光斑的大小和亮度、反光的走向、细亮线、斑驳。按轻重报出问题，"
        "每条都带两边的数。改材质和灯光时每渲一次就比一次，先改排在最前面的",
        params=(
            _REFERENCE,
            Param("render", "path", "我们的渲染图", required=True),
            Param("area", "str", "只比这一块：左,上,宽,高，都是 0 到 1", default=""),
            Param(
                "ignore",
                "str",
                "不比的地方，例如字幕、漏光：左,上,宽,高，都是 0 到 1，多个用分号隔开；"
                "形状复杂就写一张 .png 遮罩，白的不比",
                default="",
            ),
            Param("sheet", "str", "把参考、渲染、色差图并排存成这个 .png，空着就不存", default=""),
        ),
        run=_compare,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="lookdev.picture_camera",
        label="从参考图对相机",
        description="在参考图上点几个角或一圈圆边，反推镜头、机位和物体的长宽高",
        params=(
            _REFERENCE,
            Param("shape", "enum", "点的是什么", default="box", choices=picture_camera.SHAPES),
            Param(
                "points",
                "str",
                "像素坐标的 JSON 数组。box：顶面近左、近右、远右、远左，再底面近左、近右、远左、远右，"
                "看不见的写 [-1, -1]，至少 6 个；circle：圆边上至少 6 个点",
                required=True,
            ),
            Param(
                "across",
                "str",
                "circle 必填：物体的横向，图上从左到右两个点，例如 [[320, 200], [900, 260]]",
                default="",
            ),
            Param(
                "center",
                "str",
                "circle 用：圆心在图上的位置，例如 [[610, 240]]。给了更准，镜头偏心也能解出来",
                default="",
            ),
            Param("scale", "float", "box 的宽，或 circle 的半径", default=1.0, min=0.0001, max=10000.0),
            Param("apply", "bool", "把场景相机摆过去，并把画幅设成参考图的", default=True),
        ),
        run=_camera,
        effect="undoable",
    ),
    Operation(
        id="lookdev.picture_flatten",
        label="把平面校正成俯视",
        description="相机对上以后，把参考图里一个水平面校正成俯视图，带坐标格，浮雕和图案可以直接照着描",
        params=(
            _REFERENCE,
            Param("output", "path", "存成哪个 .png", required=True),
            Param("center_x", "float", "中心 X", default=0.0),
            Param("center_y", "float", "中心 Y", default=0.0),
            Param("width", "float", "取多宽", default=2.0, min=0.0001, max=100000.0),
            Param("height", "float", "取多高，0 与宽相同", default=0.0, min=0.0, max=100000.0),
            Param("level", "float", "这个平面的高度 Z", default=0.0),
            Param(
                "points",
                "str",
                "要描的点，参考图上的像素坐标 [[x, y], ...]；返回的 places 是它们在平面上的 X、Y",
                default="",
            ),
            Param("grid", "float", "每隔多远画一条坐标线，0 不画", default=0.1, min=0.0, max=100000.0),
            Param("pixels", "int", "出图的宽", default=1200, min=64, max=4096),
        ),
        run=_flatten,
        undo=False,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
