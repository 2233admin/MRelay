# SPDX-License-Identifier: GPL-3.0-only
"""Native Blender 5.3 USD exchange. Each completed batch has a manifest."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from . import packages


FORMATS = ("usd", "usda", "usdc", "usdz")


def _batch(context):
    project = getattr(context.window_manager, "mrelay", None)
    raw = getattr(project, "root", "~/MRelayProjects/default").strip()
    if not raw or (raw.startswith("//") and not bpy.data.filepath):
        raise ValueError("请先设置项目目录，未保存工程请用绝对路径")
    root = Path(bpy.path.abspath(raw)).expanduser().resolve()
    return root / "exchange" / "USD" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])


def _digest(path):
    value = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def inspect_usd(path):
    """Inspect the authored stage, not the Blender source object list."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError("无法重新打开 USD 文件")
    types = Counter()
    instances = sampled = 0
    for prim in stage.Traverse():
        types[prim.GetTypeName() or "Untyped"] += 1
        instances += int(prim.IsInstance())
        sampled += sum(attr.GetNumTimeSamples() > 1 for attr in prim.GetAttributes())
    prototype_types = Counter(
        prim.GetTypeName() or "Untyped"
        for prototype in stage.GetPrototypes()
        for prim in Usd.PrimRange(prototype) if prim != prototype)
    if not types:
        raise ValueError("USD 场景为空，请检查选择和渲染可见性")
    return dict(prim_types=dict(types), prototype_types=dict(prototype_types),
                instances=instances, animated_attributes=sampled,
                start=stage.GetStartTimeCode(), end=stage.GetEndTimeCode(),
                time_codes_per_second=stage.GetTimeCodesPerSecond(),
                up_axis=str(UsdGeom.GetStageUpAxis(stage)),
                metres_per_unit=UsdGeom.GetStageMetersPerUnit(stage))


def export_usd(context, directory=None, fmt="usdc", selected=False, animation=False,
               materials=True, cameras=True, lights=True, instances=True):
    """Export to a fresh directory, validate with OpenUSD and return the stage path."""
    fmt = fmt.lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError("格式须为 USD、USDA、USDC 或 USDZ")
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式导出")
    if selected and not context.selected_objects:
        raise ValueError("请先选择要导出的对象")
    final = Path(directory).expanduser().resolve() if directory is not None else _batch(context)
    if final.exists():
        raise FileExistsError(f"请指定新目录，原目录将保留：{final}")
    stage = final.with_name(final.name + "." + uuid4().hex[:8] + ".partial")
    stage.mkdir(parents=True)
    path = stage / ("Scene." + fmt)
    scene = context.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    options = dict(selected_objects_only=selected, export_animation=animation,
                   export_materials=materials, export_lights=lights, export_cameras=cameras,
                   use_instancing=instances, generate_preview_surface=materials,
                   export_textures_mode="NEW", relative_paths=True, overwrite_textures=False,
                   convert_world_material=False, export_custom_properties=False,
                   export_meshes=True, export_uvmaps=True, export_normals=True,
                   evaluation_mode="RENDER", merge_parent_xform=False)
    try:
        status = bpy.ops.wm.usd_export(filepath=str(path), check_existing=False, **options)
    finally:
        if (scene.frame_current, scene.frame_subframe) != (frame, subframe):
            scene.frame_set(frame, subframe=subframe)
    if status != {"FINISHED"} or not path.is_file() or not path.stat().st_size:
        raise ValueError("Blender 未生成 USD 文件")
    check = inspect_usd(path)
    files = [{"path": p.relative_to(stage).as_posix(), "bytes": p.stat().st_size,
              "sha256": _digest(p)} for p in sorted(stage.rglob("*")) if p.is_file()]
    info = dict(version=1, file=path.name, format=fmt, blender=bpy.app.version_string,
                source_scene=scene.name, source_frame=frame, options=options, files=files,
                selected=[o.name for o in context.selected_objects] if selected else [],
                validation=check)
    (stage / "manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    if final.exists():
        raise FileExistsError(final)
    stage.rename(final)
    return final / path.name


def verify_batch(path):
    """Check the stage and every file listed in an MRelay export receipt."""
    source=Path(bpy.path.abspath(str(path))).expanduser().resolve()
    manifest=source.parent/"manifest.json"
    if not manifest.is_file() or manifest.resolve()!=manifest or manifest.stat().st_size>8*1024*1024:
        raise ValueError("未找到有效的 MRelay 交付清单")
    info=json.loads(manifest.read_text(encoding="utf8"))
    if info.get("version")!=1 or info.get("file")!=source.name:
        raise ValueError("清单与所选主文件不匹配")
    rows=info.get("files")
    if not isinstance(rows,list) or not 1<=len(rows)<=20000:
        raise ValueError("交付清单的文件数量无效")
    seen=set()
    for entry in rows:
        relative=Path(entry["path"])
        if relative.anchor or ".." in relative.parts or ":" in str(relative):
            raise ValueError("清单路径超出交付目录")
        asset=source.parent/relative
        if asset in seen or asset.resolve()!=asset or not asset.is_file():
            raise ValueError("文件缺失、指向链接或重复 · "+str(relative))
        if asset.stat().st_size!=entry["bytes"] or _digest(asset)!=entry["sha256"]:
            raise ValueError("文件内容变更 · "+str(relative))
        seen.add(asset)
    if source not in seen:raise ValueError("交付清单缺少主文件")
    return len(seen)


def import_usd(context, path):
    """Switch to a fresh scene. Restore the old scene if import fails."""
    source = Path(bpy.path.abspath(str(path))).expanduser().resolve()
    if source.suffix.lower().lstrip(".") not in FORMATS or not source.is_file():
        raise ValueError("请选择本地 USD、USDA、USDC 或 USDZ 文件")
    if context.mode != "OBJECT" or not context.window:
        raise ValueError("请在物体模式导入")
    window = context.window
    old = window.scene
    scene = bpy.data.scenes.new("USD · " + source.stem)
    try:
        window.scene = scene
        result = bpy.ops.wm.usd_import(
            filepath=str(source), relative_path=False, set_frame_range=True,
            import_cameras=True, import_lights=True, import_materials=True,
            import_meshes=True, import_usd_preview=True, import_visible_only=False,
            support_scene_instancing=True, import_textures_mode="IMPORT_PACK",
            mtl_name_collision_mode="MAKE_UNIQUE", merge_parent_xform=True,
            import_proxy=True, import_render=True, validate_meshes=True,
            property_import_mode="NONE", apply_unit_conversion_scale=True)
        if result != {"FINISHED"} or not scene.objects:
            raise ValueError("没有导入可用对象")
        if not scene.camera:
            scene.camera = next((o for o in scene.objects if o.type == "CAMERA"), None)
        scene.frame_set(scene.frame_start)
        return scene
    except Exception:
        window.scene = old
        bpy.data.scenes.remove(scene)
        raise


class MR_PG_usd(bpy.types.PropertyGroup):
    fmt: EnumProperty(name="容器", default="usdc", items=[
        ("usd", "USD", "默认编码"), ("usda", "USDA", "文本"),
        ("usdc", "USDC", "二进制"), ("usdz", "USDZ", "打包")])
    animation: BoolProperty(name="帧范围动画")
    materials: BoolProperty(name="材质", default=True)
    cameras: BoolProperty(name="相机", default=True)
    lights: BoolProperty(name="灯光", default=True)
    instances: BoolProperty(name="实例", default=True)
    source: StringProperty(name="导入文件", subtype="FILE_PATH", options={"SKIP_SAVE"})
    directory: StringProperty(options={"SKIP_SAVE"})
    summary: StringProperty(options={"SKIP_SAVE"})


class MR_OT_usd(bpy.types.Operator):
    bl_idname = "mrelay.usd"
    bl_label = "USD 场景交换"
    action: EnumProperty(items=[("SELECTION", "选择", ""), ("ALL", "全部", ""), ("IMPORT", "导入", ""),
                                ("VERIFY","校验清单","检查 MRelay 导出批次中的主文件及附件")])

    def execute(self, context):
        settings = context.window_manager.mrelay_usd
        try:
            if self.action == "VERIFY":
                count=verify_batch(settings.source)
                self.report({"INFO"},f"交付清单校验通过 · {count} 个文件")
            elif self.action == "IMPORT":
                scene = import_usd(context, settings.source)
                self.report({"INFO"}, f"新场景 {scene.name} · {len(scene.objects)} 个对象")
            else:
                path = export_usd(context, fmt=settings.fmt, selected=self.action == "SELECTION",
                                  animation=settings.animation, materials=settings.materials,
                                  cameras=settings.cameras, lights=settings.lights,
                                  instances=settings.instances)
                check = json.loads((path.parent / "manifest.json").read_text(encoding="utf8"))["validation"]
                settings.summary = (f"已回读 · {sum(check['prim_types'].values())} 个图元 · "
                                    f"{check['animated_attributes']} 个动画属性")
                settings.directory = str(path.parent)
                settings.source = str(path)
                self.report({"INFO"}, f"已导出 {path}")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class MR_PT_usd(bpy.types.Panel):
    bl_label = "USD 场景交换"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_order = 0

    def draw(self, context):
        ui = self.layout
        settings = context.window_manager.mrelay_usd
        ui.prop(settings, "fmt", expand=True)
        grid = ui.grid_flow(columns=2, align=True)
        for prop in ("materials", "instances", "cameras", "lights"):
            grid.prop(settings, prop)
        s = context.scene
        ui.prop(settings, "animation", text=f"动画 · {s.frame_start}–{s.frame_end} 帧")
        row = ui.row(align=True)
        selected = row.row(align=True)
        selected.enabled = bool(context.selected_objects)
        selected.operator("mrelay.usd", text="导出所选").action = "SELECTION"
        row.operator("mrelay.usd", text="导出全场景").action = "ALL"
        if settings.directory:
            ui.label(text=settings.summary)
            ui.operator("wm.path_open", text="查看文件与校验清单", icon="FILE_FOLDER").filepath = settings.directory
        ui.separator()
        ui.prop(settings, "source", text="")
        row = ui.row()
        row.enabled = bool(settings.source)
        row.operator("mrelay.usd",text="校验交付清单").action="VERIFY"
        row.operator("mrelay.usd", text="导入到新场景").action = "IMPORT"


_CLASSES = (MR_PG_usd, MR_OT_usd, MR_PT_usd)


def register():
    packages.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_usd = PointerProperty(type=MR_PG_usd)


def unregister():
    del bpy.types.WindowManager.mrelay_usd
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    packages.unregister()
