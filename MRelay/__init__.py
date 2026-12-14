# SPDX-License-Identifier: GPL-3.0-only
"""MRelay's native Blender sidebar. The CLI can import this package without bpy."""

bl_info = {
    "name": "MRelay",
    "author": "MRelay contributors",
    "version": (0, 1, 0),
    "blender": (5, 0, 0),
    "location": "3D Viewport > Sidebar > MRelay",
    "description": "管理场景、保存本地素材、提交生成任务并导回结果",
    "category": "3D View",
}

from pathlib import Path
from tempfile import TemporaryDirectory

IMPORTABLE = {'.png', '.jpg', '.jpeg', '.webp', '.glb', '.obj', '.fbx', '.stl'}

try:
    import bpy
except ModuleNotFoundError:
    bpy = None


def project(settings):
    if not settings.root.strip():
        raise ValueError("请先选择项目目录")
    if settings.root.startswith("//") and not bpy.data.filepath:
        raise ValueError("使用相对目录前请保存 .blend 文件")
    return Path(bpy.path.abspath(settings.root)).expanduser().resolve()


def refresh(settings):
    records = relay.jobs(project(settings))
    previous = settings.history[settings.index].key if 0 <= settings.index < len(settings.history) else ""
    settings.history.clear()
    settings.index = 0
    for i, record in enumerate(records):
        row = settings.history.add()
        row.key = str(record["id"])
        row.status = record["status"]
        row.kind = record["kind"]
        row.title = record.get("prompt") or record.get("name") or Path(record.get("result") or "").name or row.key
        row.problem = record.get("error") or ""
        row.result = record.get("result") or ""
        if previous == row.key:
            settings.index = i


def snapshot(context, root, render):
    with TemporaryDirectory(prefix="MRelay-") as folder:
        scene = context.scene
        name = bpy.path.clean_name(scene.name) or "Scene"
        if render:
            if not scene.camera:
                raise ValueError("当前场景没有活动相机")
            path = Path(folder) / (name + ".png")
            if 'FINISHED' not in bpy.ops.render.render(write_still=False):
                raise RuntimeError("渲染已取消")
            options = scene.render.image_settings
            previous = options.file_format, options.color_mode, options.color_depth
            try:
                options.file_format = 'PNG'
                bpy.data.images["Render Result"].save_render(str(path), scene=scene)
            finally:
                options.file_format, options.color_mode, options.color_depth = previous
        else:
            if not context.selected_objects:
                raise ValueError("请先选中要导出的物体")
            path = Path(folder) / (name + ".glb")
            status = bpy.ops.export_scene.gltf(
                filepath=str(path), use_selection=True, use_active_scene=True,
                export_format='GLB', check_existing=False,
            )
            if 'FINISHED' not in status:
                raise RuntimeError("导出已取消")
        return relay.submit(root, 'asset', source=str(path))


def import_result(context, settings, separate):
    key = settings.history[settings.index].key
    root = project(settings)
    record = next((j for j in relay.jobs(root) if str(j["id"]) == key), None)
    if not record or not record.get("result"):
        raise ValueError("未找到结果，请刷新任务")
    path = Path(record["result"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("结果文件缺失或不在项目内")
    suffix = path.suffix.lower()
    if suffix not in IMPORTABLE:
        raise ValueError("暂不支持此格式，请打开项目目录查看")
    original = context.window.scene
    if separate:
        context.window.scene = bpy.data.scenes.new("Relay · " + path.stem)
    try:
        if suffix in {'.png', '.jpg', '.jpeg', '.webp'}:
            image = bpy.data.images.load(str(path), check_existing=True)
            obj = bpy.data.objects.new(path.stem, None)
            obj.empty_display_type = 'IMAGE'
            obj.data = image
            context.scene.collection.objects.link(obj)
        else:
            loader = {
                '.glb': bpy.ops.import_scene.gltf, '.obj': bpy.ops.wm.obj_import,
                '.fbx': bpy.ops.import_scene.fbx, '.stl': bpy.ops.wm.stl_import,
            }[suffix]
            if 'FINISHED' not in loader(filepath=str(path)):
                raise RuntimeError("导入已取消")
        context.window.scene["mrelay_last_source"] = f"{key} · {path.name}"
    except Exception:
        if separate:
            failed = context.window.scene
            context.window.scene = original
            bpy.data.scenes.remove(failed)
        raise


if bpy is not None:
    from bpy.utils import previews
    icons = None

    def make_mark():
        global icons
        icons = previews.new()
        logo=Path(__file__).parent/'workbench'/'mihoyo.png'
        if logo.is_file() and not bpy.app.background:
            icons.load("brand",str(logo),'IMAGE')
        mark = icons.new("M")
        for size, prop in [(32,'icon'),(96,'image')]:
            rgba=[]
            for y in range(size):
                for x in range(size):
                    a,b=(x+.5)/size,(y+.5)/size
                    ink=0.17<a<0.83 and 0.22<b<0.78 and (a<0.29 or a>0.71 or abs(b-0.46-abs(a-.5)*1.18)<.095)
                    rgba.extend((.97,.98,1,1) if ink else ((.216,.471,.898,1) if .03<a<.97 and .03<b<.97 else (0,0,0,0)))
            setattr(mark,prop+'_size',(size,size))
            setattr(mark,prop+'_pixels_float',rgba)

    from . import relay
    from .scene import space_map, board
    from .geometry import modeling,layout_tools
    from .lookdev import texture,imaging
    from .delivery import exchange,passes,usd_io,composition
    from .production import shots,crew,assistant_tools
    from .production import studio
    from . import automation,interaction,scheduling,conversation,generation
    from . import skills,mcp,workbench
    from .automation import replay
    modules=(studio,skills,mcp,conversation,automation,replay,scheduling,interaction,usd_io,composition,modeling,shots,passes,generation,space_map,board,layout_tools,texture,imaging,assistant_tools,exchange,workbench)
    from bpy.props import CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty

    class MR_PG_entry(bpy.types.PropertyGroup):
        key: StringProperty()
        kind: StringProperty()
        status: StringProperty()
        title: StringProperty()
        problem: StringProperty()
        result: StringProperty()

    def changed(settings, context):
        settings.history.clear()
        settings.index = 0

    class MR_PG_settings(bpy.types.PropertyGroup):
        target: PointerProperty(type=bpy.types.Scene, name="目标")
        root: StringProperty(name="项目", subtype='DIR_PATH', update=changed,
                             default=str(Path.home() / "MRelayProjects" / "default"))
        mode: EnumProperty(items=[('text3d', "文字转模型", ""), ('image3d', "图片转模型", "")])
        prompt: StringProperty(name="描述")
        source: StringProperty(name="图片", subtype='FILE_PATH')
        history: CollectionProperty(type=MR_PG_entry)
        index: IntProperty(default=0)

    class MR_OT_action(bpy.types.Operator):
        bl_idname = "mrelay.action"
        bl_label = "MRelay"
        bl_options = {'UNDO'}
        action: StringProperty(options={'HIDDEN'})

        def execute(self, context):
            settings = context.window_manager.mrelay
            action = self.action
            try:
                if action == 'copy_id':
                    context.window_manager.clipboard = settings.history[settings.index].key
                    self.report({'INFO'}, "已复制任务 ID")
                    return {'FINISHED'}
                if action == 'copy_path':
                    path = Path(settings.history[settings.index].result).resolve()
                    if not path.is_relative_to(project(settings)) or not path.is_file():
                        raise ValueError("结果文件缺失或不在项目内")
                    context.window_manager.clipboard = path.as_posix()
                    self.report({'INFO'}, "已复制结果路径")
                    return {'FINISHED'}
                if action == 'link':
                    target = settings.target
                    if not target or target == context.scene or not context.selected_objects:
                        raise ValueError("请选择物体并指定另一个目标场景")
                    count = 0
                    for obj in context.selected_objects:
                        if obj.name not in target.objects:
                            target.collection.objects.link(obj)
                            count += 1
                    if count:
                        try:
                            board.link_origin(target, context.scene)
                        except ValueError:
                            self.report({'WARNING'}, "物体已链接，保留原来源以避免循环")
                        target["mrelay_last_source"] = f"{context.scene.name} · 链接 {count} 个物体"
                    self.report({'INFO'}, f"已链接 {count} 个物体")
                    return {'FINISHED'}
                if action in {'import', 'separate'}:
                    import_result(context, settings, action == 'separate')
                    return {'FINISHED'}
                record = None
                if action in {'render', 'export'}:
                    record = snapshot(context, project(settings), action == 'render')
                elif action == 'queue':
                    if settings.mode == 'text3d':
                        record = relay.submit(project(settings), 'text3d', prompt=settings.prompt.strip())
                    else:
                        if not settings.source:
                            raise ValueError("请先选择图片")
                        record = relay.submit(project(settings), 'image3d', source=bpy.path.abspath(settings.source))
                elif action == 'open':
                    return bpy.ops.wm.path_open(filepath=str(project(settings)))
                elif action == 'refresh':
                    added = relay.ingest(project(settings))
                    if added:
                        record = added[-1]
                        self.report({'INFO'}, f"已从 inbox 收取 {len(added)} 份素材")
                else:
                    raise ValueError("未知操作")
                refresh(settings)
                if record:
                    settings.index = next((i for i, item in enumerate(settings.history)
                                           if item.key == str(record["id"])), 0)
                    if action != 'refresh':
                        self.report({'INFO'}, ("已加入本地队列 " if action == 'queue' else "已保存 ") + str(record["id"]))
                return {'FINISHED'}
            except Exception as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

    class MR_UL_history(bpy.types.UIList):
        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
            row = layout.split(factor=0.65)
            row.label(text=item.title, icon='IMAGE_DATA' if item.kind == 'image3d' else 'FILE')
            row.label(text={'queued':'待执行', 'submitting':'提交中', 'remote':'云端处理中',
                            'done':'已完成', 'failed':'失败', 'uncertain':'待核对',
                            'running':'运行中'}.get(item.status, item.status))

    def button(layout, action, label, icon='NONE'):
        layout.operator("mrelay.action", text=label, icon=icon).action = action

    class MR_PT_panel(bpy.types.Panel):
        bl_order=4
        bl_options={'DEFAULT_CLOSED'}
        bl_space_type = 'VIEW_3D'
        bl_region_type = 'UI'
        bl_category = 'MRelay'
        bl_label = "场景与资产"

        def draw_header(self, context):
            self.layout.label(text="", icon_value=icons["M"].icon_id)

        def draw(self, context):
            ui = self.layout
            settings = context.window_manager.mrelay
            header=ui.row(align=True)
            header.template_icon(icon_value=icons["M"].icon_id,scale=2.3)
            col=header.column(align=True)
            col.label(text="MRelay   /   0.1")
            col.label(text="场景与素材")
            ui.prop(settings, "root")
            box = ui.box()
            box.operator("mrelay.map", text="空间地图", icon="NODETREE")
            box.template_ID(context.window, "scene")
            row = box.row(align=True)
            row.operator("scene.new", text="新建", icon='ADD').type = 'NEW'
            row.operator("scene.new", text="独立副本", icon='DUPLICATE').type = 'FULL_COPY'
            if "mrelay_last_source" in context.scene:
                box.label(text="最近来源 · " + context.scene["mrelay_last_source"])
            box.prop(settings, "target")
            button(box, 'link', "链接选中物体到目标场景", 'LINKED')
            button(box, 'export', "保存选中物体 · GLB", 'EXPORT')
            button(box, 'render', "渲染当前相机 · PNG", 'RENDER_STILL')
            box = ui.box()
            box.prop(settings, "mode", expand=True)
            box.prop(settings, "prompt" if settings.mode == 'text3d' else "source")
            button(box, 'queue', "Tripo · 仅入队", 'ADD')
            box.label(text="Tripo 任务队列", icon='INFO')
            row = ui.row(align=True)
            button(row, 'refresh', "刷新并收取 inbox", 'FILE_REFRESH')
            button(row, 'open', "打开目录", 'FILE_FOLDER')
            ui.template_list("MR_UL_history", "", settings, "history", settings, "index", rows=4)
            if 0 <= settings.index < len(settings.history):
                selected = settings.history[settings.index]
                row = ui.row(align=True)
                row.label(text="ID · " + selected.key)
                button(row, 'copy_id', "复制 ID", 'COPYDOWN')
                if selected.problem:
                    ui.label(text=selected.problem, icon='ERROR')
                if selected.result:
                    ui.label(text=Path(selected.result).name)
                    button(ui, 'copy_path', "复制结果路径", 'COPYDOWN')
                    if Path(selected.result).suffix.lower() not in IMPORTABLE:
                        return
                    row = ui.row(align=True)
                    button(row, 'import', "导入当前场景", 'IMPORT')
                    button(row, 'separate', "新场景打开", 'SCENE_DATA')

    classes = (MR_PG_entry, MR_PG_settings, MR_OT_action, MR_UL_history, MR_PT_panel)

    def register():
        make_mark()
        for cls in classes:
            bpy.utils.register_class(cls)
        bpy.types.WindowManager.mrelay = PointerProperty(type=MR_PG_settings)

        for mod in modules: mod.register()

    def unregister():
        previews.remove(icons)
        for mod in reversed(modules): mod.unregister()
        del bpy.types.WindowManager.mrelay
        for cls in reversed(classes):
            bpy.utils.unregister_class(cls)

