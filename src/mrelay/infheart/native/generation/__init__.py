# SPDX-License-Identifier: GPL-3.0-only
"""Local image/video creation and optional ComfyUI workflows."""
import json
from pathlib import Path
from queue import Queue, Empty
from threading import Thread

import bpy
from bpy.props import (StringProperty, FloatProperty, FloatVectorProperty, EnumProperty,
                       PointerProperty, CollectionProperty, IntProperty, BoolProperty)
from .. import project, relay, refresh
from . import local, comfy


def path(value):
    if not value.strip() or (value.startswith("//") and not bpy.data.filepath):
        raise ValueError("请选择文件，未保存工程需用绝对路径")
    return Path(bpy.path.abspath(value)).expanduser().resolve()


class MR_PG_checkpoint(bpy.types.PropertyGroup):
    name: StringProperty()


class MR_PG_generation(bpy.types.PropertyGroup):
    mode: EnumProperty(name="模式", items=[
        ("STILL", "相机出图 · 无需模型", ""), ("CLIP", "时间线短片 · 无需模型", ""),
        ("PAINT", "局部替换 · 无需模型", ""), ("WAND", "魔棒抠图与蒙版 · 本地", ""),
        ("BLUR", "局部模糊 · 本地", ""), ("TEXT", "文生图 · ComfyUI", ""),
        ("IMAGE", "图生图 · ComfyUI", ""), ("MASK", "蒙版重绘 · ComfyUI", ""),
        ("VIDEO", "图生视频 · ComfyUI / SVD", "")])
    source: StringProperty(name="原图", subtype="FILE_PATH")
    mask: StringProperty(name="蒙版", subtype="FILE_PATH")
    replace: StringProperty(name="替换图", subtype="FILE_PATH")
    color: FloatVectorProperty(name="颜色", subtype="COLOR_GAMMA", min=0, max=1, size=3, default=(1,.32,.08))
    x: FloatProperty(name="横向", min=0, max=1, default=.5, subtype="FACTOR")
    y: FloatProperty(name="纵向", min=0, max=1, default=.5, subtype="FACTOR")
    radius: FloatProperty(name="半径", min=.001, max=1, default=.2, subtype="FACTOR")
    feather: FloatProperty(name="羽化", min=0, max=1, default=.25, subtype="FACTOR")
    tolerance: IntProperty(name="色彩容差",default=32,min=0,max=255)
    contiguous: BoolProperty(name="只选相连区域",default=True)
    invert: BoolProperty(name="去掉选中颜色",default=False)
    sample: EnumProperty(name="采样范围",items=[(str(i), f"{i} × {i}", "") for i in (1,3,5)])
    wand_mask: StringProperty(options={"SKIP_SAVE"})
    blur_kind: EnumProperty(name="方式",items=[("gaussian","高斯",""),("motion","运动","")])
    amount: FloatProperty(name="像素",min=1,max=100,default=6)
    angle: FloatProperty(name="方向（度）",min=-180,max=180,default=0)
    frames: IntProperty(name="短片帧数", min=2, max=240, default=24)
    svd_frames: IntProperty(name="生成帧数", min=2, max=25, default=14)
    fps: IntProperty(name="帧率", min=1, max=30, default=6)
    models: CollectionProperty(type=MR_PG_checkpoint)
    videos: CollectionProperty(type=MR_PG_checkpoint)
    model: StringProperty(name="模型")
    video_model: StringProperty(name="SVD")
    prompt: StringProperty(name="提示词")
    negative: StringProperty(name="负面词")
    width: IntProperty(name="宽", default=512, min=128, max=2048, step=64)
    height: IntProperty(name="高", default=512, min=128, max=2048, step=64)
    seed: IntProperty(name="种子", min=0, default=42)
    steps: IntProperty(name="步数", min=1, max=100, default=20)
    strength: FloatProperty(name="重绘强度", min=0.01, max=1, default=.7)
    task: StringProperty(name="任务 ID", options={"SKIP_SAVE"})
    result: StringProperty(options={"SKIP_SAVE"})
    status: StringProperty(options={"SKIP_SAVE"})


def record(cfg, root, file, label):
    job = relay.submit(root, "asset", prompt=label, source=str(file))
    wm = bpy.context.window_manager
    if project(wm.mrelay) == root:
        refresh(wm.mrelay)
    cfg.result = str(file)
    cfg.status = "已入库 · " + job["id"]
    if file.suffix.lower() in {".png", ".jpg", ".webp"}:
        bpy.data.images.load(str(file), check_existing=True)
        if _preview is not None:
            _preview.clear()
            _preview.load("last", str(file), "IMAGE")


def offline(context, cfg, root):
    directory = local.folder(root)
    if cfg.mode == "WAND":
        file,mask=local.cutout(path(cfg.source),directory,cfg.x,cfg.y,cfg.tolerance,
                               cfg.contiguous,cfg.invert,int(cfg.sample))
        relay.submit(root,"asset",prompt="魔棒选区蒙版",source=str(mask))
        cfg.wand_mask=str(mask)
    elif cfg.mode == "BLUR":
        file=local.blur_image(path(cfg.source),directory/"blur.png",cfg.blur_kind,cfg.amount,
                              cfg.angle,path(cfg.mask) if cfg.mask else None)
    elif cfg.mode == "PAINT":
        file = local.paint(path(cfg.source), directory / "paint.png", tuple(cfg.color),
                           path(cfg.mask) if cfg.mask else None, path(cfg.replace) if cfg.replace else None,
                           cfg.x, cfg.y, cfg.radius, cfg.feather)
    else:
        file = local.render(context.scene, directory, cfg.mode == "CLIP", cfg.frames)
    record(cfg, root, file, {"CLIP": "时间线短片", "STILL": "相机出图", "PAINT": "局部替换",
                             "WAND":"魔棒抠图","BLUR":"局部模糊"}[cfg.mode])
    return file


def settings(cfg):
    video = cfg.mode == "VIDEO"
    model = cfg.video_model if video else cfg.model
    if not model:
        raise ValueError("请先刷新并选择已安装的模型")
    if not video and not cfg.prompt.strip():
        raise ValueError("请填写提示词")
    if cfg.mode in {"TEXT", "VIDEO"} and (cfg.width % 8 or cfg.height % 8):
        raise ValueError("宽高必须是 8 的倍数")
    image = str(path(cfg.source)) if cfg.mode != "TEXT" else ""
    mask = str(path(cfg.mask)) if cfg.mode == "MASK" else ""
    if mask and local.read(Path(image)).shape != local.read(Path(mask)).shape:
        raise ValueError("蒙版和原图必须同尺寸")
    return dict(mode=cfg.mode, model=model, prompt=cfg.prompt, negative=cfg.negative,
                width=cfg.width, height=cfg.height, seed=cfg.seed, steps=cfg.steps,
                strength=cfg.strength, image=image, mask=mask, frames=cfg.svd_frames, fps=cfg.fps)


# Only the timer accesses Blender. Background requests receive plain Python data.
_pending = None


def _worker(queue, action, args):
    try:
        if action == "LIST":
            answer = comfy.models()
        elif action == "POLL":
            answer = comfy.result(args["task"])
        else:
            answer = comfy.submit(**args)
        queue.put((answer, ""))
    except Exception as exc:
        queue.put((None, str(exc)[:240]))


def _tick():
    global _pending
    if not _pending:
        return None
    queue, action, args, root = _pending
    try:
        result, error = queue.get_nowait()
    except Empty:
        return .25
    _pending = None
    cfg = bpy.context.window_manager.mrelay_generation
    try:
        if error:
            raise ValueError(error)
        if action == "LIST":
            for collection, names in zip((cfg.models, cfg.videos), result):
                collection.clear()
                for name in names:
                    collection.add().name = name
            cfg.model = cfg.model if cfg.model in result[0] else ""
            cfg.video_model = cfg.video_model if cfg.video_model in result[1] else ""
            cfg.status = f"候选模型 {len(result[0])} · 视频候选 {len(result[1])}" if any(result) else "没有检查点，可使用无需模型的模式"
        elif action == "POLL":
            if result is None:
                cfg.status = "尚无结果，请稍后再查"
            else:
                suffix, data = result
                file = local.folder(root) / ("ComfyUI" + suffix)
                file.write_bytes(data)
                record(cfg, root, file, "ComfyUI · " + args["task"])
        else:
            cfg.task, graph = result
            output = local.folder(root) / "workflow.json"
            output.write_text(json.dumps({"task": cfg.task, "graph": graph}, ensure_ascii=False, indent=2), encoding="utf8")
            cfg.status = "已提交，稍后点查询并入库"
    except Exception as exc:
        cfg.status = str(exc)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None


class MR_OT_generation(bpy.types.Operator):
    bl_idname = "mrelay.generation"
    bl_label = "本地生成"
    action: EnumProperty(items=[(a, a, "") for a in ("RUN", "LIST", "POLL", "REUSE","USE_MASK")])

    def execute(self, context):
        global _pending
        wm = context.window_manager
        cfg = wm.mrelay_generation
        try:
            if _pending:
                raise ValueError("请等待上次本机请求结束")
            root = project(wm.mrelay)
            if self.action == "REUSE":
                cfg.source = cfg.result
                return {"FINISHED"}
            if self.action=="USE_MASK":
                mask=path(cfg.wand_mask)
                if not mask.is_file() or root not in mask.resolve().parents:
                    raise ValueError("请先在本项目生成选区蒙版")
                cfg.mask=str(mask)
                return {"FINISHED"}
            if self.action == "RUN" and cfg.mode in {"STILL", "CLIP", "PAINT","WAND","BLUR"}:
                self.report({"INFO"}, str(offline(context, cfg, root)))
                return {"FINISHED"}
            args = settings(cfg) if self.action == "RUN" else {"task": cfg.task.strip()}
            queue = Queue()
            _pending = queue, self.action, args, root
            cfg.status = "正在请求本机 ComfyUI…"
            Thread(target=_worker, args=(queue, self.action, args), daemon=True).start()
            bpy.app.timers.register(_tick, first_interval=.2)
            return {"FINISHED"}
        except Exception as exc:
            cfg.status = str(exc)
            self.report({"ERROR"}, cfg.status)
            return {"CANCELLED"}


class MR_PT_generation(bpy.types.Panel):
    bl_label = "图像与视频"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_order = 1

    def draw(self, context):
        cfg = context.window_manager.mrelay_generation
        ui = self.layout
        ui.prop(cfg, "mode", text="")
        mode = cfg.mode
        offline_mode = mode in {"STILL", "CLIP", "PAINT","WAND","BLUR"}
        if mode in {"STILL", "CLIP"}:
            sc = context.scene
            ui.label(text=f"{sc.camera.name if sc.camera else '缺少相机'} · 第 {sc.frame_current} 帧")
            if mode == "CLIP":
                ui.prop(cfg, "frames")
                ui.label(text="从当前帧起 · MP4 无声 · 渲染期间请等待")
        if mode in {"PAINT", "IMAGE", "MASK", "VIDEO","WAND","BLUR"}:
            ui.prop(cfg, "source")
        if mode in {"PAINT", "MASK","BLUR"}:
            ui.prop(cfg, "mask")
            if cfg.wand_mask:
                ui.operator("mrelay.generation",text="使用上次魔棒蒙版").action="USE_MASK"
            ui.label(text="同尺寸黑白蒙版 · 处理白色区域")
        if mode=="WAND":
            ui.label(text="采样点从左上角计，默认中心")
            row=ui.row(align=True)
            row.prop(cfg,"x")
            row.prop(cfg,"y")
            ui.prop(cfg,"sample")
            ui.prop(cfg,"tolerance")
            ui.prop(cfg,"contiguous")
            ui.prop(cfg,"invert")
            ui.label(text="分别入库透明图和黑白蒙版")
        if mode=="BLUR":
            if not cfg.mask:
                ui.label(text="未指定蒙版 · 处理整图")
            ui.prop(cfg,"blur_kind")
            ui.prop(cfg,"amount")
            if cfg.blur_kind=="motion":
                ui.prop(cfg,"angle")
        if mode == "PAINT":
            if not cfg.mask:
                ui.label(text="未选蒙版 · 圆形笔刷，左上为原点")
                for pair in (("x", "y"), ("radius", "feather")):
                    row = ui.row(align=True)
                    for attr in pair:
                        row.prop(cfg, attr)
            ui.prop(cfg, "replace")
            if not cfg.replace:
                ui.prop(cfg, "color")
        if not offline_mode:
            ui.operator("mrelay.generation", text="读取本机模型列表", icon="FILE_REFRESH").action = "LIST"
            if mode == "VIDEO":
                ui.prop_search(cfg, "video_model", cfg, "videos")
                ui.label(text="仅选择 SVD 图生视频检查点")
                row = ui.row(align=True)
                row.prop(cfg, "svd_frames")
                row.prop(cfg, "fps")
            else:
                ui.prop_search(cfg, "model", cfg, "models")
                ui.label(text="仅选择 SD / SDXL 完整检查点")
                ui.prop(cfg, "prompt")
                ui.prop(cfg, "negative")
            if mode in {"TEXT", "VIDEO"}:
                row = ui.row(align=True)
                row.prop(cfg, "width")
                row.prop(cfg, "height")
            else:
                ui.prop(cfg, "strength")
            row = ui.row(align=True)
            row.prop(cfg, "seed")
            row.prop(cfg, "steps")
        row = ui.row()
        row.enabled = not _pending
        row.operator("mrelay.generation", text="生成并入库" if offline_mode else "提交到本机 ComfyUI").action = "RUN"
        if not offline_mode:
            ui.prop(cfg, "task")
            row = ui.row()
            row.enabled = bool(cfg.task) and not _pending
            row.operator("mrelay.generation", text="查询并入库").action = "POLL"
        if cfg.status:
            for pos in range(0, min(140, len(cfg.status)), 32):
                ui.label(text=cfg.status[pos:pos+32])
        if cfg.result:
            p = Path(cfg.result)
            ui.operator("wm.path_open", text="打开上次输出目录", icon="FILE_FOLDER").filepath = str(p.parent)
            if p.suffix.lower() in {".png", ".jpg", ".webp"}:
                if _preview is not None and "last" in _preview:
                    ui.template_icon(icon_value=_preview["last"].icon_id, scale=7)
                ui.operator("mrelay.generation", text="把上次结果用作原图").action = "REUSE"


_CLASSES = (MR_PG_checkpoint, MR_PG_generation, MR_OT_generation, MR_PT_generation)


_preview = None


def register():
    global _preview
    if not bpy.app.background:
        from bpy.utils import previews
        _preview = previews.new()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_generation = PointerProperty(type=MR_PG_generation)


def unregister():
    global _pending, _preview
    if _preview is not None:
        from bpy.utils import previews
        previews.remove(_preview)
        _preview = None
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _pending = None
    del bpy.types.WindowManager.mrelay_generation
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

