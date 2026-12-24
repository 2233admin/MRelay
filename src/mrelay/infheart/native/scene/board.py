# SPDX-License-Identifier: GPL-3.0-or-later
"""Local reference sheets, scene relationships, reusable text and camera views."""

import math
from pathlib import Path

import bpy
from . import layers
from bpy.props import CollectionProperty, IntProperty, PointerProperty, StringProperty


class MR_PG_note(bpy.types.PropertyGroup):
    title: StringProperty(name="名称")
    body: StringProperty(name="提示词")


class MR_PG_native_board(bpy.types.PropertyGroup):
    @property
    def origin(self):
        source = self.id_data.get("mr_flow")
        return source if isinstance(source, bpy.types.Scene) else None

    file: StringProperty(subtype='FILE_PATH', name="图像或视频")
    columns: IntProperty(name="列数", min=1, max=12, default=3)
    cards: CollectionProperty(type=MR_PG_note)
    title: StringProperty(name="卡片名")


def add_picture(scene, image):
    width, height = image.size
    scale = 2 / max(width, height)
    x, y = width * scale, height * scale
    mesh = bpy.data.meshes.new(image.name)
    mesh.from_pydata([(-x,-y,0), (x,-y,0), (x,y,0), (-x,y,0)], [], [(0,1,2,3)])
    uv = mesh.uv_layers.new()
    for loop, coords in zip(uv.data, [(0,0), (1,0), (1,1), (0,1)]):
        loop.uv = coords
    material = bpy.data.materials.new(image.name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    if image.source == 'MOVIE':
        texture.image_user.frame_duration = max(1, image.frame_duration)
        texture.image_user.use_auto_refresh = True
        texture.image_user.use_cyclic = True
    texture.location.x = -280
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location.x = 700
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    transparent.location.y = -170
    alpha = nodes.new("ShaderNodeMixShader")
    alpha.location.x = 220
    links.new(texture.outputs["Alpha"],alpha.inputs[0])
    links.new(transparent.outputs[0],alpha.inputs[1])
    links.new(emission.outputs[0],alpha.inputs[2])
    opacity = nodes.new("ShaderNodeMixShader")
    opacity.name = "MR_Opacity"
    opacity.label = "画板图层 · 不透明度"
    opacity.location.x = 450
    opacity.inputs[0].default_value=1
    links.new(transparent.outputs[0],opacity.inputs[1])
    links.new(alpha.outputs[0],opacity.inputs[2])
    links.new(opacity.outputs[0],output.inputs["Surface"])
    mesh.materials.append(material)
    obj = bpy.data.objects.new(image.name, mesh)
    obj["mrelay_picture"] = True
    obj.location.z = max((o.location.z+.001 for o in layers.pictures(scene)),default=0)
    scene.collection.objects.link(obj)
    return obj


def arrange(scene):
    items = [o for o in scene.objects if o.get("mrelay_picture")]
    if not items:
        raise ValueError("场景里没有画板图片")
    columns = min(len(items), scene.mr_native_board.columns)
    rows = math.ceil(len(items) / columns)
    for i, obj in enumerate(items):
        row, column = divmod(i, columns)
        if obj.hide_select or any(obj.lock_location):continue
        obj.location = ((column - (columns - 1) / 2) * 4.3, ((rows - 1) / 2 - row) * 4.3, obj.location.z)
    camera = next((o for o in scene.objects if o.get("mrelay_sheet_camera")), None)
    if camera is None:
        camera = bpy.data.objects.new("画板全景", bpy.data.cameras.new("画板全景"))
        camera["mrelay_sheet_camera"] = True
        scene.collection.objects.link(camera)
    camera.location = (0, 0, 10)
    camera.rotation_euler = (0, 0, 0)
    camera.data.type = 'ORTHO'
    render = scene.render
    aspect = render.resolution_x * render.pixel_aspect_x / (render.resolution_y * render.pixel_aspect_y)
    camera.data.ortho_scale = 4.3 * max(columns, rows * aspect) * max(1, 1 / aspect)
    scene.camera = camera


def show_camera(context):
    if context.area and context.area.type == 'VIEW_3D':
        view = context.space_data
        if view.use_local_camera:
            view.camera = context.window.scene.camera
        view.region_3d.view_perspective = 'CAMERA'
        if context.window.scene.camera.get("mrelay_sheet_camera"):
            view.shading.type = 'SOLID'
            view.shading.color_type = 'TEXTURE'
            view.shading.light = 'FLAT'


def link_origin(scene, parent):
    cursor = parent
    seen = {scene}
    while cursor:
        if cursor in seen:
            raise ValueError("来源关系不能成环")
        seen.add(cursor)
        cursor = cursor.mr_native_board.origin
    if parent:
        scene["mr_flow"] = parent
    elif "mr_flow" in scene:
        del scene["mr_flow"]


class MR_OT_board(bpy.types.Operator):
    bl_idname = "mrelay.board"
    bl_label = "MRelay 工作区"
    bl_options = {'UNDO'}
    action: StringProperty(options={'HIDDEN'})
    item: StringProperty(options={'HIDDEN'})
    index: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        scene = context.window.scene
        board = scene.mr_native_board
        cmd = self.action
        try:
            if cmd == "go":
                context.window.scene = bpy.data.scenes[self.item]
            elif cmd == "origin":
                link_origin(scene, bpy.data.scenes[self.item] if self.item else None)
            elif cmd in {"new", "add"}:
                path = Path(bpy.path.abspath(board.file)).expanduser()
                if not path.is_file():
                    raise ValueError("请先选择本地图像或视频")
                image = bpy.data.images.load(str(path.resolve()), check_existing=True)
                if not all(image.size):
                    raise ValueError("无法读取图像")
                target = scene
                if cmd == "new":
                    target = bpy.data.scenes.new("画板 · " + path.stem)
                    link_origin(target, scene)
                    target.mr_native_board.columns = board.columns
                    target.render.resolution_x = min(65536, max(4, image.size[0]))
                    target.render.resolution_y = min(65536, max(4, image.size[1]))
                    target.view_settings.view_transform = 'Standard'
                    if image.source == 'MOVIE':
                        target.frame_end=max(1,image.frame_duration)
                try:
                    add_picture(target, image)
                    if cmd == "new" or any(o.get("mrelay_sheet_camera") for o in target.objects):
                        arrange(target)
                    else:
                        pictures = [o for o in target.objects if o.get("mrelay_picture")]
                        pictures[-1].location.x = (len(pictures) - 1) * 4.3
                except Exception:
                    if target != scene:
                        bpy.data.scenes.remove(target)
                    raise
                context.window.scene = target
                if target.camera and target.camera.get("mrelay_sheet_camera"):
                    show_camera(context)
            elif cmd == "arrange":
                arrange(scene)
                show_camera(context)
            elif cmd == "save":
                text = context.window_manager.mrelay.prompt.strip()
                if not text:
                    raise ValueError("请先输入提示词")
                card = board.cards.add()
                card.title = board.title.strip() or text[:20]
                card.body = text
                board.title = ""
            elif cmd == "use":
                context.window_manager.mrelay.prompt = bpy.data.scenes[self.item].mr_native_board.cards[self.index].body
            elif cmd == "remove":
                board.cards.remove(self.index)
            elif cmd == "camera":
                scene.camera = scene.objects[self.item]
                show_camera(context)
            elif cmd == "capture":
                if not context.area or context.area.type != 'VIEW_3D':
                    raise ValueError("请从 3D 视口记录镜头")
                view = context.space_data
                region = view.region_3d
                if region.view_perspective == 'CAMERA' and scene.camera:
                    data = scene.camera.data.copy()
                else:
                    data = bpy.data.cameras.new("镜头")
                    data.lens = view.lens
                    if region.view_perspective == 'ORTHO':
                        data.type = 'ORTHO'
                        data.ortho_scale = 2 / abs(region.window_matrix[0][0])
                obj = bpy.data.objects.new("镜头", data)
                scene.collection.objects.link(obj)
                obj.matrix_world = region.view_matrix.inverted()
                scene.camera = obj
                show_camera(context)
            else:
                raise ValueError("未知操作")
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def button(layout, cmd, title, item="", index=0):
    op = layout.operator("mrelay.board", text=title)
    op.action, op.item, op.index = cmd, item, index


class Sidebar:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "MRelay"
    bl_options = {'DEFAULT_CLOSED'}


class MR_PT_sheet(Sidebar, bpy.types.Panel):
    bl_label = "参考画板"

    def draw(self, context):
        ui = self.layout
        board = context.scene.mr_native_board
        ui.label(text="图像或视频")
        ui.prop(board, "file", text="")
        row = ui.row(align=True)
        button(row, "new", "新建画板场景")
        button(row, "add", "添加到当前")
        ui.prop(board, "columns")
        button(ui, "arrange", "排列图片并切换到全景相机")
        layers.draw(ui,context)
        ui.label(text="素材使用外部文件")
        ui.label(text="视频随时间轴循环播放")


class MR_PT_spaces(Sidebar, bpy.types.Panel):
    bl_label = "空间导航"

    def draw(self, context):
        scene = context.scene
        parent = scene.mr_native_board.origin
        ui = self.layout
        if parent:
            row = ui.row(align=True)
            button(row, "go", "返回 · " + parent.name, parent.name)
            button(row, "origin", "解除")
        for target in bpy.data.scenes:
            if target in (scene, parent):
                continue
            row = ui.row(align=True)
            child = target.mr_native_board.origin == scene
            button(row, "go", ("子场景 · " if child else "") + target.name, target.name)
            if not child:
                button(row, "origin", "设为来源", target.name)


class MR_PT_notes(Sidebar, bpy.types.Panel):
    bl_label = "提示词库"

    def draw(self, context):
        ui = self.layout
        ui.prop(context.window_manager.mrelay, "prompt", text="提示词")
        ui.prop(context.scene.mr_native_board, "title")
        button(ui, "save", "保存卡片到当前场景")
        for scene in bpy.data.scenes:
            if scene.mr_native_board.cards:
                ui.label(text=scene.name)
                for i, card in enumerate(scene.mr_native_board.cards):
                    row = ui.row(align=True)
                    button(row, "use", card.title, scene.name, i)
                    if scene == context.scene:
                        button(row, "remove", "移除", index=i)


class MR_PT_views(Sidebar, bpy.types.Panel):
    bl_label = "镜头"

    def draw(self, context):
        ui = self.layout
        button(ui, "capture", "从当前视角新建相机")
        for obj in context.scene.objects:
            if obj.type == 'CAMERA':
                button(ui, "camera", ("当前 · " if obj == context.scene.camera else "") + obj.name, obj.name)
        if context.scene.camera:
            camera = context.scene.camera.data
            ui.prop(camera, "ortho_scale" if camera.type == 'ORTHO' else "lens")


classes = (MR_PG_note, MR_PG_native_board, MR_OT_board, MR_PT_sheet, MR_PT_spaces, MR_PT_notes, MR_PT_views)


def register():
    layers.register()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mr_native_board = PointerProperty(type=MR_PG_native_board)


def unregister():
    del bpy.types.Scene.mr_native_board
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    layers.unregister()
