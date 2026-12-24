# SPDX-License-Identifier: GPL-3.0-only
"""Native OpenUSD stage inspection and non-destructive layered compositions."""
import os,uuid,json
from collections import Counter
from pathlib import Path
import bpy
from bpy.props import StringProperty,EnumProperty,PointerProperty

def opened(file):
    from pxr import Usd
    path=Path(file).resolve()
    if not path.is_file() or path.suffix.lower() not in ('.usd','.usda','.usdc','.usdz'):
        raise ValueError('请选择 USD 文件')
    stage=Usd.Stage.Open(str(path))
    if not stage:raise ValueError('无法读取场景')
    return stage

def describe(path):
    from pxr import UsdGeom
    stage=opened(path)
    prim=stage.GetDefaultPrim()
    return dict(default=str(prim.GetPath()) if prim else '',roots=[str(x.GetPath()) for x in stage.GetPseudoRoot().GetChildren()],
        axis=str(UsdGeom.GetStageUpAxis(stage)),meters=UsdGeom.GetStageMetersPerUnit(stage),
        frames=[stage.GetStartTimeCode(),stage.GetEndTimeCode()],fps=stage.GetTimeCodesPerSecond(),
        types=dict(Counter(str(p.GetTypeName()) or 'over' for p in stage.Traverse())),
        layers=[relative(l.realPath,Path(path).parent) for l in stage.GetUsedLayers() if l.realPath],
        variants={str(p.GetPath()):{k:p.GetVariantSet(k).GetVariantNames() for k in p.GetVariantSets().GetNames()} for p in stage.Traverse() if p.GetVariantSets().GetNames()},
        errors=[str(e) for e in stage.GetCompositionErrors()])

def relative(path,directory):
    try:return Path(os.path.relpath(path,directory)).as_posix()
    except ValueError:return Path(path).resolve().as_posix()

def compose(directory,source,second=None,kind='REFERENCE'):
    from pxr import Usd,UsdGeom
    directory=Path(directory).resolve()
    paths=[Path(source).resolve()]
    if second:paths.append(Path(second).resolve())
    if kind=='VARIANT' and len(paths)!=2: raise ValueError('变体需要两份资产')
    if kind not in ('REFERENCE','PAYLOAD','VARIANT'):raise ValueError('未知组合类型')
    stages=[opened(f) for f in paths]
    meta=[(UsdGeom.GetStageUpAxis(s),UsdGeom.GetStageMetersPerUnit(s),s.GetTimeCodesPerSecond()) for s in stages]
    if meta[0]!=meta[-1]: raise ValueError('请先统一资产上轴、长度单位和时间码速率')
    if any(s.GetCompositionErrors() for s in stages):raise ValueError('输入存在无法解析的引用')
    directory.mkdir(parents=True,exist_ok=False)
    target=directory/'Shot.usda'
    base=Usd.Stage.CreateNew(str(directory/'Assembly.usda'))
    root=UsdGeom.Xform.Define(base,'/World').GetPrim()
    base.SetDefaultPrim(root)
    def settings(stage):
        UsdGeom.SetStageUpAxis(stage,meta[0][0])
        UsdGeom.SetStageMetersPerUnit(stage,meta[0][1])
        stage.SetTimeCodesPerSecond(meta[0][2])
        stage.SetFramesPerSecond(stages[0].GetFramesPerSecond())
        timed=[s for s in stages if s.HasAuthoredTimeCodeRange()]
        if timed:
            stage.SetStartTimeCode(min(s.GetStartTimeCode() for s in timed))
            stage.SetEndTimeCode(max(s.GetEndTimeCode() for s in timed))
    settings(base)
    def link(i,label):
        s=stages[i]
        prim=s.GetDefaultPrim()
        children=[prim] if prim else list(s.GetPseudoRoot().GetChildren())
        if not children:raise ValueError('资产中没有可引用的根节点')
        for child in children:
            name='/World/'+label+('/'+child.GetName() if len(children)>1 else '')
            p=base.DefinePrim(name)
            asset=relative(paths[i],directory)
            if kind=='PAYLOAD':p.GetPayloads().AddPayload(asset,child.GetPath())
            else:p.GetReferences().AddReference(asset,child.GetPath())
    if kind=='VARIANT':
        choices=root.GetVariantSets().AddVariantSet('design')
        for i,key in enumerate(('A','B')):
            choices.AddVariant(key)
            choices.SetVariantSelection(key)
            with choices.GetVariantEditContext():link(i,'Asset')
        choices.SetVariantSelection('A')
    else:
        for i in range(len(paths)):link(i,'Asset_'+str(i+1))
    base.GetRootLayer().Save()
    stage=Usd.Stage.CreateNew(str(target))
    stage.GetRootLayer().subLayerPaths=['./Assembly.usda']
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    settings(stage)
    stage.GetRootLayer().Save()
    report=describe(target)
    (directory/'stage.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    if report['errors']: raise ValueError('组合存在错误，请查看 stage.json')
    return target

class MRStage(bpy.types.PropertyGroup):
    primary:StringProperty(name='资产 A',subtype='FILE_PATH')
    secondary:StringProperty(name='资产 B',subtype='FILE_PATH')
    kind:EnumProperty(name='组合',items=[('REFERENCE','引用',''),('PAYLOAD','载荷',''),('VARIANT','A / B 变体','')])
    result:StringProperty(subtype='FILE_PATH',name='镜头层')
    summary:StringProperty()

class MR_OT_stage(bpy.types.Operator):
    bl_idname='mrelay.stage'
    bl_label='USD 场景组合'
    mode:StringProperty()
    def execute(self,ctx):
        from .. import project
        st=ctx.window_manager.mr_stage
        try:
            path=bpy.path.abspath(st.primary)
            if self.mode=='compose':
                path=compose(project(ctx.window_manager.mrelay)/'usd'/uuid.uuid4().hex,path,
                             bpy.path.abspath(st.secondary) if st.secondary else None,st.kind)
                st.result=str(path)
            elif self.mode in ('A','B'):
                from pxr import Usd
                path=Path(bpy.path.abspath(st.result)).resolve()
                if not path.is_relative_to(project(ctx.window_manager.mrelay)/'usd') or path.name!='Shot.usda':
                    raise ValueError('仅修改本项目生成的镜头层')
                scene=opened(path)
                variants=scene.GetPrimAtPath('/World').GetVariantSet('design')
                if self.mode not in variants.GetVariantNames():raise ValueError('当前组合没有此变体')
                scene.SetEditTarget(scene.GetRootLayer())
                variants.SetVariantSelection(self.mode)
                scene.GetRootLayer().Save()
            report=describe(path)
            txt=bpy.data.texts.new('USD · '+Path(path).name)
            txt.write(json.dumps(report,indent=2,ensure_ascii=False))
            st.summary=f"{report['axis']}  ·  {report['meters']:g} m  ·  {report['types'].get('Mesh',0)} 网格  ·  {len(report['errors'])} 错误"
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc)[:240])
            return {'CANCELLED'}

class MR_PT_stage(bpy.types.Panel):
    bl_label='USD 场景组合'
    bl_category='MRelay'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,ctx):
        ui=self.layout
        s=ctx.window_manager.mr_stage
        ui.prop(s,'primary')
        ui.operator('mrelay.stage',text='检查资产 A').mode='inspect'
        ui.prop(s,'secondary')
        ui.prop(s,'kind')
        ui.operator('mrelay.stage',text='创建镜头层').mode='compose'
        if s.summary:ui.label(text=s.summary)
        if s.result:
            ui.prop(s,'result')
            if s.kind=='VARIANT':
                row=ui.row()
                for key in ('A','B'):row.operator('mrelay.stage',text='切换到 '+key).mode=key

classes=(MRStage,MR_OT_stage,MR_PT_stage)
def register():
    for c in classes:bpy.utils.register_class(c)
    bpy.types.WindowManager.mr_stage=PointerProperty(type=MRStage)
def unregister():
    del bpy.types.WindowManager.mr_stage
    for c in reversed(classes):bpy.utils.unregister_class(c)
