# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

from pathlib import Path

import bpy
from bpy.props import CollectionProperty, PointerProperty, StringProperty

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from ..project import logic as project_logic
from . import logic


class MR_PG_card(bpy.types.PropertyGroup):
    title: StringProperty(name="卡片名")
    body: StringProperty(name="提示词")


class MR_PG_board(bpy.types.PropertyGroup):
    cards: CollectionProperty(type=MR_PG_card)


def _window(context):
    if context.window is None:
        raise ValueError("需要在 Blender 窗口中执行")
    return context.window


def _scene(name: str) -> bpy.types.Scene:
    scene = bpy.data.scenes.get(name)
    if scene is None:
        raise ValueError(f"没有场景：{name}")
    return scene


def _target(context, name: str) -> bpy.types.Scene:
    return _scene(name) if name else context.scene


def origin_of(scene: bpy.types.Scene) -> bpy.types.Scene | None:
    source = scene.get("mr_flow")
    return source if isinstance(source, bpy.types.Scene) else None


def _origins() -> dict[str, str | None]:
    return {s.name: (origin.name if (origin := origin_of(s)) else None) for s in bpy.data.scenes}


def _picked(value: str) -> Path:
    root = prefs.project_root()
    source = Path(bpy.path.abspath(value)).expanduser().resolve()
    if source.suffix.lower() not in logic.SHEET_SUFFIXES:
        raise ValueError("画板只接受图片或视频")
    return project_logic.adopt(root, source, lambda folder: inside(folder, root))


def _pictures(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    return [o for o in scene.objects if o.get("mrelay_picture")]


def _sheet_camera(scene: bpy.types.Scene) -> bpy.types.Object | None:
    return next((o for o in scene.objects if o.get("mrelay_sheet_camera")), None)


def _load_image(path):
    image = bpy.data.images.load(str(path), check_existing=True)
    if not all(image.size):
        raise ValueError("无法读取图像")
    return image


def add_picture(scene: bpy.types.Scene, image) -> bpy.types.Object:
    width, height = image.size
    x, y = logic.plane_half_size(width, height)
    mesh = bpy.data.meshes.new(image.name)
    mesh.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new()
    for loop, coords in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)], strict=True):
        loop.uv = coords
    material = bpy.data.materials.new(image.name)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    if image.source == "MOVIE":
        texture.image_user.frame_duration = max(1, image.frame_duration)
        texture.image_user.use_auto_refresh = True
        texture.image_user.use_cyclic = True
    texture.location.x = -280
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location.x = 240
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs[0], output.inputs["Surface"])
    mesh.materials.append(material)
    obj = bpy.data.objects.new(image.name, mesh)
    obj["mrelay_picture"] = True
    scene.collection.objects.link(obj)
    return obj


def arrange(scene: bpy.types.Scene, columns: int) -> None:
    items = _pictures(scene)
    for obj, (x, y) in zip(items, logic.grid_slots(len(items), columns), strict=True):
        obj.location = (x, y, 0)
    camera = _sheet_camera(scene)
    if camera is None:
        camera = bpy.data.objects.new("画板全景", bpy.data.cameras.new("画板全景"))
        camera["mrelay_sheet_camera"] = True
        scene.collection.objects.link(camera)
    camera.location = (0, 0, 10)
    camera.rotation_euler = (0, 0, 0)
    camera.data.type = "ORTHO"
    render = scene.render
    camera.data.ortho_scale = logic.sheet_ortho_scale(
        len(items),
        columns,
        (render.resolution_x, render.resolution_y),
        (render.pixel_aspect_x, render.pixel_aspect_y),
    )
    scene.camera = camera


def show_camera(context) -> None:
    area = context.area
    if not area or area.type != "VIEW_3D":
        return
    view = context.space_data
    camera = context.window.scene.camera
    if view.use_local_camera:
        view.camera = camera
    view.region_3d.view_perspective = "CAMERA"
    if camera and camera.get("mrelay_sheet_camera"):
        view.shading.type = "SOLID"
        view.shading.color_type = "TEXTURE"
        view.shading.light = "FLAT"


def _new(context, values):
    name = values["name"].strip()
    if not name:
        raise ValueError("场景名不能为空")
    scene = bpy.data.scenes.new(name)
    return Result(True, f"已新建场景：{scene.name}", {"scene": scene.name})


def _duplicate(context, values):
    source = _target(context, values["scene"])
    window = _window(context)
    previous = window.scene
    with context.temp_override(window=window, scene=source):
        bpy.ops.scene.new(type="FULL_COPY")
    copy = window.scene
    window.scene = previous
    if values["new_name"].strip():
        copy.name = values["new_name"].strip()
    return Result(True, f"已复制为 {copy.name}", {"scene": copy.name})


def _rename(context, values):
    target = _target(context, values["scene"])
    name = values["new_name"].strip()
    if not name:
        raise ValueError("场景名不能为空")
    target.name = name
    return Result(True, f"已改名为 {target.name}", {"scene": target.name})


def _switch(context, values):
    _window(context).scene = _scene(values["scene"])
    return Result(True, f"已切换到 {values['scene']}", {"scene": values["scene"]})


def _link_origin(context, values):
    child = _scene(values["child"])
    parent = _scene(values["parent"]) if values["parent"] else None
    logic.set_origin(_origins(), child.name, parent.name if parent else None)
    if parent:
        child["mr_flow"] = parent
    elif "mr_flow" in child:
        del child["mr_flow"]
    return Result(True, "已更新来源", {"scene": child.name, "origin": parent.name if parent else ""})


def _link_selected(context, values):
    target = _scene(values["target"])
    source = context.scene
    if target == source:
        raise ValueError("目标场景不能是当前场景")
    selected = list(context.selected_objects)
    if not selected:
        raise ValueError("请先选择要链接的物体")
    added = [obj for obj in selected if obj.name not in target.objects]
    for obj in added:
        target.collection.objects.link(obj)
    note = ""
    if added:
        try:
            logic.set_origin(_origins(), target.name, source.name)
        except ValueError:
            note = "，保留原来源以避免循环"
        else:
            target["mr_flow"] = source
    return Result(
        True,
        f"已链接 {len(added)} 个物体到 {target.name}{note}",
        {"scene": target.name, "linked": len(added)},
    )


def _list(context, values):
    rows = [
        {
            "name": s.name,
            "origin": origin.name if (origin := origin_of(s)) else "",
            "objects": len(s.objects),
            "cards": len(s.mrelay_board.cards),
        }
        for s in bpy.data.scenes
    ]
    return Result(True, f"{len(rows)} 个场景", {"scenes": rows})


def _save_card(context, values):
    target = _target(context, values["scene"])
    text = values["text"].strip()
    if not text:
        raise ValueError("请先输入提示词")
    card = target.mrelay_board.cards.add()
    card.title = logic.card_title(values["title"], text)
    card.body = text
    return Result(True, f"已保存卡片：{card.title}", {"scene": target.name})


def _remove_card(context, values):
    cards = _target(context, values["scene"]).mrelay_board.cards
    if values["index"] >= len(cards):
        raise ValueError("没有这张卡片")
    cards.remove(values["index"])
    return Result(True, "已移除卡片")


def _set_camera(context, values):
    target = _target(context, values["scene"])
    obj = target.objects.get(values["object"])
    if obj is None or obj.type != "CAMERA":
        raise ValueError("请选择相机物体")
    target.camera = obj
    show_camera(context)
    return Result(True, f"当前相机：{obj.name}", {"camera": obj.name})


def _capture_view(context, values):
    area = context.area
    if not area or area.type != "VIEW_3D":
        raise ValueError("请从 3D 视口记录镜头")
    scene, view = context.scene, context.space_data
    region = view.region_3d
    if region.view_perspective == "CAMERA" and scene.camera:
        data = scene.camera.data.copy()
    else:
        data = bpy.data.cameras.new("镜头")
        data.lens = view.lens
        if region.view_perspective == "ORTHO":
            data.type = "ORTHO"
            data.ortho_scale = 2 / abs(region.window_matrix[0][0])
    obj = bpy.data.objects.new("镜头", data)
    scene.collection.objects.link(obj)
    obj.matrix_world = region.view_matrix.inverted()
    scene.camera = obj
    show_camera(context)
    return Result(True, "已从当前视角新建相机", {"camera": obj.name})


def _sheet_new(context, values):
    image = _load_image(_picked(values["image"]))
    sheet = bpy.data.scenes.new("画板 · " + image.name)
    sheet["mr_flow"] = context.scene
    sheet.render.resolution_x, sheet.render.resolution_y = logic.clamp_resolution(*image.size)
    sheet.view_settings.view_transform = "Standard"
    if image.source == "MOVIE":
        sheet.frame_end = max(1, image.frame_duration)
    try:
        add_picture(sheet, image)
        arrange(sheet, values["columns"])
    except Exception:
        bpy.data.scenes.remove(sheet)
        raise
    _window(context).scene = sheet
    show_camera(context)
    return Result(True, f"已新建画板：{sheet.name}", {"scene": sheet.name})


def _sheet_add(context, values):
    target = _target(context, values["scene"])
    add_picture(target, _load_image(_picked(values["image"])))
    pictures = _pictures(target)
    if _sheet_camera(target) is not None:
        arrange(target, values["columns"])
    else:
        pictures[-1].location.x = (len(pictures) - 1) * logic.SPACING
    show_camera(context)
    return Result(True, f"已添加到 {target.name}", {"scene": target.name})


def _sheet_arrange(context, values):
    target = _target(context, values["scene"])
    arrange(target, values["columns"])
    show_camera(context)
    return Result(True, f"已排列 {len(_pictures(target))} 张图片", {"scene": target.name})


_SCENE = Param("scene", "str", "场景名，留空为当前场景", default="")
_COLUMNS = Param("columns", "int", "列数", default=3, min=1, max=12)
_IMAGE = Param("image", "path", "图像或视频路径；人可选任意位置，会复制进项目", required=True)

REGISTRY.add(
    Operation(
        id="scene.new",
        label="新建场景",
        description="新建一个空场景",
        params=(Param("name", "str", "场景名", default="场景"),),
        run=_new,
    )
)
REGISTRY.add(
    Operation(
        id="scene.duplicate",
        label="复制场景",
        description="完整复制一个场景",
        params=(_SCENE, Param("new_name", "str", "新名称，留空保留默认", default="")),
        run=_duplicate,
    )
)
REGISTRY.add(
    Operation(
        id="scene.rename",
        label="重命名场景",
        description="修改场景名称",
        params=(_SCENE, Param("new_name", "str", "新名称", required=True)),
        run=_rename,
    )
)
REGISTRY.add(
    Operation(
        id="scene.switch",
        label="切换场景",
        description="把当前窗口切换到指定场景",
        params=(Param("scene", "str", "场景名", required=True),),
        run=_switch,
    )
)
REGISTRY.add(
    Operation(
        id="scene.link_origin",
        label="设置来源",
        description="记录场景的来源场景，禁止成环；父场景留空即解除",
        params=(
            Param("child", "str", "场景名", required=True),
            Param("parent", "str", "来源场景名，留空解除", default=""),
        ),
        run=_link_origin,
    )
)
REGISTRY.add(
    Operation(
        id="scene.link_selected",
        label="链接所选物体到场景",
        description="把当前场景选中的物体链接到另一个场景，共享数据；目标场景的来源设为当前场景",
        params=(Param("target", "str", "目标场景名", required=True),),
        run=_link_selected,
        agent=False,
    )
)
REGISTRY.add(
    Operation(
        id="scene.list",
        label="列出场景",
        description="列出所有场景及其来源、对象数与提示词卡片数",
        run=_list,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="scene.save_card",
        label="保存提示词卡片",
        description="把一段提示词保存到场景的提示词库",
        params=(
            _SCENE,
            Param("title", "str", "卡片名，留空取前 20 字", default=""),
            Param("text", "str", "提示词", required=True),
        ),
        run=_save_card,
    )
)
REGISTRY.add(
    Operation(
        id="scene.remove_card",
        label="移除提示词卡片",
        description="按序号移除场景中的一张提示词卡片",
        params=(_SCENE, Param("index", "int", "卡片序号，从 0 开始", default=0, min=0)),
        run=_remove_card,
    )
)
REGISTRY.add(
    Operation(
        id="scene.set_camera",
        label="设为当前相机",
        description="把场景的活动相机设为指定相机物体",
        params=(_SCENE, Param("object", "str", "相机物体名", required=True)),
        run=_set_camera,
    )
)
REGISTRY.add(
    Operation(
        id="scene.capture_view",
        label="从视角新建相机",
        description="以当前 3D 视口的视角新建相机",
        run=_capture_view,
        agent=False,
    )
)
REGISTRY.add(
    Operation(
        id="sheet.new",
        label="新建画板场景",
        description="用项目内的图片新建一个参考画板场景",
        params=(_IMAGE, _COLUMNS),
        run=_sheet_new,
    )
)
REGISTRY.add(
    Operation(
        id="sheet.add_image",
        label="添加到画板",
        description="把项目内的图片添加到场景的画板",
        params=(_SCENE, _IMAGE, _COLUMNS),
        run=_sheet_add,
    )
)
REGISTRY.add(
    Operation(
        id="sheet.arrange",
        label="排列画板",
        description="按列数排列画板图片并切换到全景相机",
        params=(_SCENE, _COLUMNS),
        run=_sheet_arrange,
    )
)

_CLASSES = (MR_PG_card, MR_PG_board)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_board = PointerProperty(type=MR_PG_board)


def unregister():
    del bpy.types.Scene.mrelay_board
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
