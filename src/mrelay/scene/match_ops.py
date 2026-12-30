# SPDX-License-Identifier: GPL-3.0-only
"""Operations that set a camera by a picture, and place things where the picture shows them."""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import match


def _numbers(text, count, what):
    out = []
    for part in (p.strip() for p in text.split(";") if p.strip()):
        try:
            values = tuple(float(n) for n in part.split(","))
            if not all(map(math.isfinite, values)):
                raise ValueError
        except ValueError:
            raise ValueError(f"{what} 里“{part}”不是普通的数字") from None
        if len(values) != count:
            raise ValueError(f"{what} 每组要 {count} 个数，“{part}”有 {len(values)} 个")
        out.append(values)
    return out


def set_camera(scene, view, name="参考机位"):
    """A camera of the scene that sees as the view does; the render takes the shape of the picture."""
    camera = scene.objects.get(name)
    if camera is None or camera.type != "CAMERA":
        camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        scene.collection.objects.link(camera)
    data = camera.data
    data.type, data.sensor_fit, data.sensor_width = "PERSP", "HORIZONTAL", 36.0
    data.lens, data.shift_x, data.shift_y = view.focal / view.size[0] * 36.0, 0.0, 0.0
    data.clip_end = max(data.clip_end, 2000.0)
    camera.matrix_world = Matrix.Translation(Vector(view.place)) @ Matrix(view.turn.tolist()).to_4x4()
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = view.size
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    return camera


def view_of(scene, camera):
    """What the camera sees, and by how many pixels its lens is shifted: (view, (right, down))."""
    data, render = camera.data, scene.render
    if data.type != "PERSP" or render.pixel_aspect_x != render.pixel_aspect_y:
        raise ValueError("只能按透视相机、方形像素算，请换相机，或用 scene.match_camera 重新对机位")
    size = render.resolution_x, render.resolution_y
    fit = data.sensor_fit
    if fit == "AUTO":
        side, sensor = max(size), data.sensor_width
    else:
        side, sensor = (size[0], data.sensor_width) if fit == "HORIZONTAL" else (size[1], data.sensor_height)
    turn = match.np.array(camera.matrix_world.to_3x3().normalized())
    place = match.np.array(camera.matrix_world.translation)
    view = match.View(turn, place, data.lens / sensor * side, size)
    return view, (-data.shift_x * side, data.shift_y * side)


def _picture_file(value):
    """The file a path means. What the check on agents reads as a file of the project is that very file.

    Blender reads a leading // in its own way, beside the .blend; that is for what a person picks elsewhere.
    """
    root = prefs.project_root()
    try:
        return project_path(value, root)
    except PermissionError:
        return root / bpy.path.abspath(value)


def _match(ctx, v):
    scene = ctx.scene
    image = bpy.data.images.load(str(_picture_file(v["image"])), check_existing=True)
    if not image.has_data and not image.size[0]:
        raise ValueError("图片读不出来")
    size = tuple(image.size)
    lines = {axis: _numbers(v[f"{axis}_lines"], 4, f"{axis}_lines") for axis in "xyz"}
    measure = _numbers(v["measure"], 4, "measure")
    if len(measure) != 1:
        raise ValueError("measure 只写一条边：x1,y1,x2,y2，从原点那头开始")
    view, left = match.solve(size, lines, measure[0], v["axis"], v["length"])
    camera = set_camera(scene, view)
    for old in list(camera.data.background_images):
        camera.data.background_images.remove(old)
    behind = camera.data.background_images.new()
    behind.image, behind.alpha, behind.display_depth = image, 0.5, "FRONT"
    camera.data.show_background_images = True
    worst = float(abs(left).max())
    return Result(
        True,
        f"机位已对上：镜头 {camera.data.lens:.1f} 毫米，边线最多差 {worst:.1f} 像素",
        {
            "camera": camera.name,
            "lens": camera.data.lens,
            "worst": worst,
            "misses": [round(float(e), 2) for e in left],
        },
    )


def _drop(ctx, v):
    camera = ctx.scene.camera
    if camera is None:
        raise ValueError("先用 scene.match_camera 对好机位")
    pixels = _numbers(v["points"], 2, "points")
    if not pixels:
        raise ValueError("points 至少写一个点")
    view, shift = view_of(ctx.scene, camera)
    found = view.on_plane(match.np.subtract(pixels, shift), offset=v["height"])
    if match.np.isnan(found).any():
        raise ValueError("有的点在地平线以上，落不到这个高度的平面上")
    points = [[round(float(c), 4) for c in p] for p in found]
    told = "；".join(f"({x:.3f}, {y:.3f}, {z:.3f})" for x, y, z in points)
    return Result(True, f"{len(points)} 个点落在高 {v['height']} 米的平面上：{told}", {"points": points})


for _op in (
    Operation(
        id="scene.match_camera",
        label="从图片反推机位",
        description="从参考图里几条平行的边算出相机的位置、角度和镜头，建好相机，把图垫在相机前面。"
        "像素从左上角数。原点放在 measure 的起点，x、y、z 就是这几组边的方向",
        params=(
            Param("image", "path", "参考图", required=True),
            Param(
                "x_lines",
                "str",
                "沿 x 方向的边：x1,y1,x2,y2; …，从负端画到正端，至少两组方向，每组两条以上",
                default="",
            ),
            Param("y_lines", "str", "沿 y 方向的边，从负端画到正端", default=""),
            Param("z_lines", "str", "竖直的边", default=""),
            Param("measure", "str", "一条已知长度的边：x1,y1,x2,y2，第一个点是原点", required=True),
            Param("axis", "enum", "这条边的方向", default="z", choices=("x", "y", "z", "-x", "-y", "-z")),
            Param("length", "float", "这条边的真实长度，米", default=2.0, min=0.001, max=100000.0),
        ),
        run=_match,
    ),
    Operation(
        id="scene.picture_points",
        label="图上的点落到地面",
        description="把参考图上的点按当前相机投到某个高度的水平面，返回世界坐标。用来照着图摆岸线、小路和物体",
        params=(
            Param("points", "str", "像素点：x,y; x,y; …", required=True),
            Param("height", "float", "平面的高度，米", default=0.0, min=-100000.0, max=100000.0),
        ),
        run=_drop,
        effect="readonly",
        undo=False,
    ),
):
    REGISTRY.add(_op)
