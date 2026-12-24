# SPDX-License-Identifier: GPL-3.0-only
"""Explicit, native operations for specific skills. Skill prose is never executed."""
from datetime import datetime, timedelta
from pathlib import Path
import json

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, StringProperty)

from .. import project
from ..production import assistant_tools
from . import content, names


_LABEL = {
    "mesh-workflow":"检查选中网格并生成修复清单",
    "scene-health-check":"检查场景并生成报告",
    "render-troubleshooting":"检查相机与渲染设置",
    "uv-and-texture-baking":"在副本上展开 UV",
    "material-authoring":"为副本制作材质",
    "animation-keyframes":"为副本设置动画关键帧",
    "mesh-editing":"给副本添加修改器",
    "node-graph-editing":"创建可编辑纹理节点",
    "product-rendering":"渲染当前相机到项目",
    "scene-replication":"从参考图创建画板场景",
    "ai-studio-asset-loader":"导入所选资产到新场景",
    "blender-scripting-guidelines":"检查当前操作上下文",
    "create-agent-content":"保存对话中的协作定义",
    "create-role":"保存对话中的角色",
    "create-team":"保存对话中的团队",
    "create-command-set":"保存对话中的指令集",
    "create-workflow":"保存对话中的工作流",
}
_COPIES = {"uv-and-texture-baking","material-authoring","animation-keyframes",
           "mesh-editing","node-graph-editing"}
_READ = {"mesh-workflow","scene-health-check","render-troubleshooting","blender-scripting-guidelines"}


def _key(key):
    # A custom skill with a similar name cannot inherit a native action.
    return key.removeprefix("bundled/")


def available(key):
    return isinstance(key,str) and _key(key) in _LABEL and key in names()


def label(key):
    return _LABEL.get(_key(key),"查看技能说明")


def _report(ctx, key):
    scene, render = ctx.scene, ctx.scene.render
    if key=="mesh-workflow":
        from ..automation.pipeline_gate import pipeline_gate
        from ..automation.geometry_gate import summary
        ctx.view_layer.update()
        data = pipeline_gate(ctx, sorted(o.name for o in ctx.selected_objects if o.type=="MESH"),
                             closed=ctx.window_manager.mr_run.mesh_closed)
        rows = [summary(data)]
        rows.extend(f"{task['object']} · {task['fix']}" for task in data["routing"]["tasks"][:5])
    elif key=="scene-health-check":
        data = assistant_tools.describe(ctx)
        data.pop("example",None)
        rows=[f"{len(data['objects'])} 个对象，{len(data['issue_objects'])} 个需核查"]
        for kind,objects in data["issues"].items():
            if objects:
                rows.append(f"{assistant_tools.labels[kind]} {len(objects)} · " + "、".join(objects[:4]))
        rows.append("缺失图像 " + str(len(data["missing"])))
    elif key=="render-troubleshooting":
        camera=scene.camera
        missing=[i.name for i in bpy.data.images if i.source=="FILE" and not i.packed_file
                 and i.filepath and not Path(bpy.path.abspath(i.filepath,library=i.library)).is_file()]
        visible=[o for o in scene.objects if not o.hide_render and o.type in
                 {"MESH","CURVE","FONT","SURFACE","VOLUME","GREASEPENCIL","POINTCLOUD","META","CURVES"}]
        lamps=[o.name for o in scene.objects if o.type=="LIGHT" and not o.hide_render and o.data.energy>0]
        checks=[]
        if not camera or camera.type!="CAMERA":
            checks.append("未设置活动相机")
        elif camera.name not in scene.objects:
            checks.append("相机不在当前场景")
        if not visible:
            checks.append("未找到允许渲染的几何对象")
        if not lamps:
            checks.append("未找到开启的灯，请核对世界环境或自发光")
        if not any(layer.use for layer in scene.view_layers):
            checks.append("所有视图层均已停用")
        if render.use_border:
            checks.append("已开启局部渲染")
        if render.use_sequencer and scene.sequence_editor:
            checks.append("已启用序列编辑器，请核对输出来源")
        if missing:
            checks.append(f"文件内缺失图像 {len(missing)} 个")
        data=dict(scene=scene.name,camera=camera.name if camera else "",engine=render.engine,
                  resolution=[render.resolution_x*render.resolution_percentage//100,
                              render.resolution_y*render.resolution_percentage//100],
                  renderable_objects=[o.name for o in visible],lights=lamps,
                  missing=missing,checks=checks)
        rows=[f"{render.engine} · {len(checks)} 项提示"] + checks
    else:
        active=ctx.active_object
        data=dict(scene=scene.name,mode=ctx.mode,frame=scene.frame_current,view_layer=ctx.view_layer.name,
                  active=active.name if active else None,selected=[o.name for o in ctx.selected_objects],
                  units=scene.unit_settings.system,scale=scene.unit_settings.scale_length,
                  shared_data=[o.name for o in ctx.selected_objects if o.data and o.data.users>1],
                  linked=[o.name for o in ctx.selected_objects if o.library or (o.data and o.data.library)])
        rows=[f"{ctx.mode} · 选中 {len(data['selected'])} 个",
              "活动对象 · " + (data["active"] or "无"),
              f"共享数据 {len(data['shared_data'])} · 外链 {len(data['linked'])}"]
    root=project(ctx.window_manager.mrelay)
    folder=root / ("reports" if key=="scene-health-check" else "checks")
    folder.mkdir(parents=True,exist_ok=True)
    now=datetime.now()
    for attempt in range(100):
        path=folder/(now+timedelta(microseconds=attempt)).strftime("%Y%m%d-%H%M%S-%f.json")
        try:
            with path.open("x",encoding="utf8") as f:
                json.dump(data,f,ensure_ascii=False,indent=2)
            break
        except FileExistsError:
            continue
    else:
        raise ValueError("无法新建报告，请稍后重试")
    return "\n".join(rows),path


def _target(ctx):
    obj=ctx.active_object
    if ctx.mode!="OBJECT" or not obj or obj.type!="MESH" or not obj.select_get():
        raise ValueError("请在物体模式选中活动网格")
    if not len(obj.data.polygons):
        raise ValueError("活动网格没有可用面")
    if obj.constraints:
        raise ValueError("请先选择不受对象约束的网格，以免副本位置偏移")
    return obj


def _uv(obj,margin):
    mesh=obj.data
    uv=mesh.uv_layers.new(name="MRelay UV",do_init=False)
    if not uv:
        raise ValueError("无法新建 UV 层，请检查图层数量")
    mesh.uv_layers.active=uv
    uv.active_render=True
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.reveal()
        bpy.ops.mesh.select_all(action="SELECT")
        result=bpy.ops.uv.smart_project(island_margin=margin,scale_to_bounds=True)
        if result!={"FINISHED"}:
            raise ValueError("UV 展开未完成")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    return f"已展开 {len(mesh.polygons)} 个面 · {mesh.uv_layers.active.name}"


def _material(obj, op, graph):
    mat=bpy.data.materials.new("MRelay · "+("程序纹理" if graph else "表面"))
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if not mat.node_tree:
        mat.use_nodes=True
    mat.diffuse_color=(*op.color,1)
    mat.metallic=op.metallic
    mat.roughness=op.roughness
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    bsdf=next(n for n in nodes if n.type=="BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value=(*op.color,1)
    bsdf.inputs["Roughness"].default_value=op.roughness
    bsdf.inputs["Metallic"].default_value=op.metallic
    if graph:
        x,y=bsdf.location
        coord=nodes.new("ShaderNodeTexCoord")
        coord.location=(x-1000,y)
        mapping=nodes.new("ShaderNodeMapping")
        mapping.location=(x-800,y)
        noise=nodes.new("ShaderNodeTexNoise")
        noise.location=(x-570,y)
        noise.inputs["Scale"].default_value=op.scale
        ramp=nodes.new("ShaderNodeValToRGB")
        ramp.location=(x-320,y)
        ramp.color_ramp.elements[0].color=(*op.color,1)
        ramp.color_ramp.elements[1].color=(*op.accent,1)
        links.new(coord.outputs["Generated"],mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"],noise.inputs["Vector"])
        links.new(noise.outputs["Fac"],ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"],bsdf.inputs["Base Color"])
    return "材质 · "+mat.name


def _duplicate(ctx, op, key):
    source=_target(ctx)
    previous=list(ctx.selected_objects)
    copy=source.copy()
    copy.animation_data_clear()
    copy.data=source.data.copy()
    copy.name=source.name+" · "+_LABEL[key].replace("在副本上","").replace("为副本","").replace("给副本","")
    ctx.scene.collection.objects.link(copy)
    try:
        for obj in previous:
            obj.select_set(False)
        copy.hide_viewport=False
        copy.hide_set(False)
        copy.hide_select=False
        copy.hide_render=True
        copy.select_set(True)
        ctx.view_layer.objects.active=copy
        matrix=source.matrix_world.copy()
        matrix.translation.x+=max(source.dimensions.x*1.15,0.1)
        copy.matrix_world=matrix
        ctx.view_layer.update()
        if key=="uv-and-texture-baking":
            message=_uv(copy,op.margin)
        elif key in {"material-authoring","node-graph-editing"}:
            message=_material(copy,op,key=="node-graph-editing")
        elif key=="animation-keyframes":
            first=ctx.scene.frame_current
            last=first+op.duration
            if last>1048574 or not any(abs(v)>1e-7 for v in op.displacement):
                raise ValueError("请检查结束帧和位移")
            if not copy.keyframe_insert(data_path="location",frame=first):
                raise ValueError("无法写入关键帧")
            copy.location=tuple(v+d for v,d in zip(copy.location,op.displacement))
            if not copy.keyframe_insert(data_path="location",frame=last):
                raise ValueError("无法写入结束帧")
            copy.location=tuple(v-d for v,d in zip(copy.location,op.displacement))
            message=f"位移关键帧 · {first} 至 {last}"
        else:
            mod=copy.modifiers.new("MRelay · "+op.modifier,op.modifier)
            if op.modifier=="DECIMATE":
                mod.ratio=op.ratio
            elif op.modifier=="SUBSURF":
                mod.levels=mod.render_levels=op.levels
            elif op.modifier=="BEVEL":
                mod.width=op.width
                mod.segments=3
            message="修改器 · "+mod.name
        ctx.view_layer.update()
        return f"{copy.name}\n{message}\n副本默认不参与渲染",None
    except Exception:
        mesh=copy.data
        bpy.data.objects.remove(copy,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        for obj in previous:
            obj.select_set(True)
        ctx.view_layer.objects.active=source
        raise


def _document(ctx,key):
    raw=ctx.window_manager.mr_chat.reply.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw=raw.split("\n",1)[-1].rsplit("```",1)[0]
    try:
        doc=json.loads(raw)
    except ValueError:
        raise ValueError("请先在对话中准备一份完整 JSON 定义") from None
    root=project(ctx.window_manager.mrelay)
    content.validate(root,doc)
    if key!="create-agent-content" and doc["kind"]!=key.removeprefix("create-").replace("-","_"):
        raise ValueError("当前回复的内容类型与此技能不匹配")
    return doc


def _asset(ctx):
    settings=ctx.window_manager.mrelay
    if not 0<=settings.index<len(settings.history):
        raise ValueError("请先在项目历史中选择资产")
    return settings.history[settings.index]


def _signature(ctx, key):
    if key in _COPIES:
        item=_target(ctx)
        return (ctx.scene.name,item.name,item.data.name,ctx.scene.frame_current)
    if key.startswith("create-"):
        return (str(project(ctx.window_manager.mrelay)),json.dumps(_document(ctx,key),sort_keys=True))
    if key=="ai-studio-asset-loader":
        return (str(project(ctx.window_manager.mrelay)),_asset(ctx).key)
    if key=="product-rendering":
        if not ctx.scene.camera:
            raise ValueError("请先设置活动相机")
        return (ctx.scene.name,ctx.scene.camera.name,ctx.scene.frame_current)
    return (ctx.scene.name,)


def _execute(ctx,op,key):
    if key in _READ:
        return _report(ctx,key)
    if key in _COPIES:
        return _duplicate(ctx,op,key)
    if key=="product-rendering":
        from ..generation import local, record
        root=project(ctx.window_manager.mrelay)
        image=local.render(ctx.scene,local.folder(root))
        record(ctx.window_manager.mrelay_generation,root,image,"相机渲染")
        return "已渲染当前帧并入库",image
    if key=="ai-studio-asset-loader":
        from .. import import_result
        import_result(ctx,ctx.window_manager.mrelay,True)
        return "已导入 · "+ctx.scene.name,None
    if key=="scene-replication":
        from ..scene.board import add_picture
        if not op.filepath:
            raise ValueError("请选择本地参考图")
        path=Path(bpy.path.abspath(op.filepath)).resolve()
        if not path.is_file() or path.suffix.lower() not in {".png",".jpg",".jpeg",".webp"}:
            raise ValueError("请选择 PNG、JPEG 或 WebP 文件")
        image=bpy.data.images.load(str(path),check_existing=True)
        if not all(image.size):
            raise ValueError("无法读取图片")
        scene=bpy.data.scenes.new("参考 · "+path.stem)
        try:
            obj=add_picture(scene,image)
            ctx.window.scene=scene
            ctx.view_layer.objects.active=obj
            obj.select_set(True)
        except Exception:
            bpy.data.scenes.remove(scene)
            raise
        return "已建立参考画板 · "+scene.name,None
    if key.startswith("create-"):
        from .ui import sync
        root=project(ctx.window_manager.mrelay)
        path=content.save(root,_document(ctx,key))
        sync(ctx.window_manager.mrelay_skills,root)
        return "已保存协作定义",path
    raise ValueError("该技能仅提供操作指导")


class MR_OT_skill_action(bpy.types.Operator):
    bl_idname="mrelay.skill_action"
    bl_label="执行技能操作"
    bl_options={"UNDO"}
    key:StringProperty(options={"SKIP_SAVE"})
    approved:BoolProperty(default=False,options={"HIDDEN","SKIP_SAVE"})
    margin:FloatProperty(name="UV 岛间距",default=.02,min=.001,max=.15)
    color:FloatVectorProperty(name="底色",size=3,subtype="COLOR",min=0,max=1,default=(.2,.32,.46))
    accent:FloatVectorProperty(name="第二颜色",size=3,subtype="COLOR",min=0,max=1,default=(.85,.88,.94))
    scale:FloatProperty(name="纹理尺度",min=.01,max=500,default=5)
    metallic:FloatProperty(name="金属度",default=0,min=0,max=1)
    roughness:FloatProperty(name="粗糙度",default=.45,min=0,max=1)
    duration:IntProperty(name="间隔帧数",default=24,min=1,max=10000)
    displacement:FloatVectorProperty(name="局部位移",size=3,subtype="TRANSLATION",default=(0,0,1))
    modifier:EnumProperty(name="类型",items=[("BEVEL","倒角",""),("DECIMATE","减面",""),
                        ("SUBSURF","细分",""),("TRIANGULATE","三角化","")])
    width:FloatProperty(name="倒角宽度",min=.00001,default=.02,subtype="DISTANCE")
    ratio:FloatProperty(name="保留比例",default=.5,min=.001,max=1)
    levels:IntProperty(name="细分级别",default=1,min=1,max=3)
    filepath:StringProperty(name="参考图",subtype="FILE_PATH",options={"SKIP_SAVE"})

    def invoke(self,ctx,event):
        key=_key(self.key)
        if not available(self.key):
            self.report({"WARNING"},"技能未启用或没有原生操作")
            return {"CANCELLED"}
        if key in _READ:
            return self.execute(ctx)
        try:
            self._target=_signature(ctx,key)
            self.approved=True
            return ctx.window_manager.invoke_props_dialog(self,width=390,title=label(self.key),
                                                         confirm_text="确认执行",cancel_default=True)
        except Exception as exc:
            self.report({"WARNING"},str(exc))
            return {"CANCELLED"}

    def draw(self,ctx):
        key=_key(self.key)
        ui=self.layout
        if key in _COPIES:
            ui.label(text="活动网格 · "+ctx.active_object.name)
            ui.label(text="在右侧创建独立副本，保留原件。")
            ui.label(text="副本默认关闭渲染，不继承对象动画。")
            if key=="mesh-editing":
                ui.prop(self,"modifier")
                field={"BEVEL":"width","DECIMATE":"ratio","SUBSURF":"levels"}.get(self.modifier)
                if field:
                    ui.prop(self,field)
            elif key=="uv-and-texture-baking":
                ui.prop(self,"margin")
                ui.label(text="新建 UV 层并智能展开。原 UV 保留。")
            elif key=="animation-keyframes":
                ui.prop(self,"displacement")
                ui.prop(self,"duration")
                ui.label(text=f"帧范围 {ctx.scene.frame_current} 至 {ctx.scene.frame_current+self.duration}")
            else:
                ui.prop(self,"color")
                if key=="node-graph-editing":
                    ui.prop(self,"accent")
                    ui.prop(self,"scale")
                ui.prop(self,"metallic")
                ui.prop(self,"roughness")
        elif key=="scene-replication":
            ui.prop(self,"filepath")
            ui.label(text="在新场景放置图片平面，不生成模型。")
        elif key=="product-rendering":
            ui.label(text="使用场景相机渲染当前帧并另存 PNG。")
            ui.label(text="项目文件和入库记录不会随场景撤销。")
        elif key=="ai-studio-asset-loader":
            ui.label(text="将在新场景导入当前历史结果")
            ui.label(text=_asset(ctx).key+" · "+_asset(ctx).title[:36])
        elif key.startswith("create-"):
            doc=_document(ctx,key)
            ui.label(text=content.KINDS[doc["kind"]]+" · "+doc["name"])
            ui.label(text="另存项目定义文件，场景撤销不删除此文件。")

    def execute(self,ctx):
        key=_key(self.key)
        ui=ctx.window_manager.mrelay_skills
        try:
            if not available(self.key):
                raise ValueError("技能未启用或没有原生操作")
            if key not in _READ and not self.approved:
                raise ValueError("请从技能面板确认操作")
            if hasattr(self,"_target") and _signature(ctx,key)!=self._target:
                raise ValueError("目标已变更，请重新确认")
            message,path=_execute(ctx,self,key)
            ui.status=message
            ui.last_file=str(path) if path else ""
            self.report({"INFO"},message.splitlines()[0])
            return {"FINISHED"}
        except Exception as exc:
            ui.status="同名文件已存在，原文件保留" if isinstance(exc,FileExistsError) else str(exc)[:240]
            ui.last_file=""
            self.report({"WARNING"},ui.status)
            return {"CANCELLED"}


def register():
    bpy.utils.register_class(MR_OT_skill_action)


def unregister():
    bpy.utils.unregister_class(MR_OT_skill_action)
