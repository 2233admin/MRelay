# SPDX-License-Identifier: GPL-3.0-only
"""Editable local geometry. Positions are cursor offsets, rotations are XYZ degrees."""
import math
import bpy
import bmesh
from mathutils import Matrix, Vector

_SHAPES = [('box','长方体',''), ('sphere','球体',''), ('cylinder','圆柱',''),
           ('cone','圆锥',''), ('torus','圆环','')]
_NAMES = {key:name for key,name,_ in _SHAPES}


def _validate(part):
    if not isinstance(part,dict) or set(part) != {'shape','size','position','rotation','color'}:
        raise ValueError('部件字段不完整或包含未知参数')
    if not isinstance(part['shape'],str) or part['shape'] not in _NAMES:
        raise ValueError('未知几何形状')
    for key in ('size','position','rotation','color'):
        vec = part[key]
        if not isinstance(vec,(list,tuple)) or len(vec)!=3:
            raise ValueError(f'{key} 需要三个分量')
        if not all(type(n) in (float,int) and -1e6<=n<=1e6 and math.isfinite(n) for n in vec):
            raise ValueError(f'{key} 含有无效数值')
    if min(part['size'])<=0:
        raise ValueError('尺寸必须大于零')
    if min(part['color'])<0 or max(part['color'])>1:
        raise ValueError('颜色分量需在 0 到 1 之间')


def _build(mesh,shape,size):
    bm = bmesh.new()
    try:
        if shape=='box':
            bmesh.ops.create_cube(bm,size=1)
        elif shape=='sphere':
            bmesh.ops.create_uvsphere(bm,u_segments=32,v_segments=16,radius=.5)
        elif shape in {'cylinder','cone'}:
            bmesh.ops.create_cone(bm,segments=32,cap_ends=True,cap_tris=False,
                                  radius1=.5,radius2=.5 if shape=='cylinder' else 0,depth=1)
        else:
            rings, sides = 40,16
            loops=[]
            for i in range(rings):
                u = math.tau*i/rings
                ring=[]
                for j in range(sides):
                    v = math.tau*j/sides
                    radius = .375+.125*math.cos(v)
                    ring.append(bm.verts.new((radius*math.cos(u),radius*math.sin(u),.5*math.sin(v))))
                loops.append(ring)
            for i in range(rings):
                for j in range(sides):
                    bm.faces.new((loops[i-1][j-1],loops[i][j-1],loops[i][j],loops[i-1][j]))
        bm.transform(Matrix.Diagonal((*size,1.0)))
        if shape in {'sphere','torus','cylinder'}:
            for face in bm.faces:
                face.smooth = len(face.verts)==4
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def generate(ctx,parts,*,origin=None):
    """Validate the complete request before editing; return objects in input order."""
    if ctx.mode!='OBJECT' or ctx.scene.library:
        raise ValueError('请使用可编辑场景的物体模式')
    if not isinstance(parts,list) or not 1<=len(parts)<=256:
        raise ValueError('请提供 1–256 个几何部件')
    for part in parts:
        _validate(part)
    selection, active = list(ctx.selected_objects),ctx.view_layer.objects.active
    meshes, objects, materials = [],[],{}
    templates = {}
    try:
        for part in parts:
            name = _NAMES[part['shape']]
            key = part['shape'], tuple(part['size'])
            template = templates.get(key)
            mesh = template.copy() if template else bpy.data.meshes.new(name)
            meshes.append(mesh)
            if template:
                mesh.materials.clear()
            else:
                _build(mesh,part['shape'],part['size'])
                templates[key] = mesh
            rgb = tuple(part['color'])
            if rgb not in materials:
                mat = materials[rgb] = bpy.data.materials.new("MRelay · RGB")
                mat.diffuse_color = (*rgb,1)
                mat.use_nodes = True
                shader = next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
                shader.inputs['Base Color'].default_value = (*rgb,1)
            mesh.materials.append(materials[rgb])
            ob = bpy.data.objects.new(name,mesh)
            objects.append(ob)
            ob.location = (ctx.scene.cursor.location if origin is None else Vector(origin)) + Vector(part['position'])
            ob.rotation_euler = tuple(math.radians(v) for v in part['rotation'])
            ctx.scene.collection.objects.link(ob)
            if ctx.area and ctx.area.type=='VIEW_3D' and ctx.space_data.local_view:
                ob.local_view_set(ctx.space_data,True)
        ctx.view_layer.update()
        for old in selection:
            old.select_set(False)
        for ob in objects:
            ob.select_set(True)
        ctx.view_layer.objects.active = objects[0]
        return objects
    except Exception:
        for ob in objects:
            bpy.data.objects.remove(ob,do_unlink=True)
        for mesh in meshes:
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        for mat in materials.values():
            if not mat.users:
                bpy.data.materials.remove(mat)
        for old in selection:
            old.select_set(True)
        ctx.view_layer.objects.active = active
        raise


class MRELAY_PG_model(bpy.types.PropertyGroup):
    shape: bpy.props.EnumProperty(name="形状",items=_SHAPES)
    size: bpy.props.FloatVectorProperty(name="尺寸",subtype="XYZ",default=(1,1,1),min=.0001)
    position: bpy.props.FloatVectorProperty(name="游标偏移",subtype="TRANSLATION")
    rotation: bpy.props.FloatVectorProperty(name="旋转",subtype="EULER")
    color: bpy.props.FloatVectorProperty(name="颜色",subtype="COLOR",default=(.5,.5,.5),min=0,max=1)
    axis: bpy.props.EnumProperty(name="轴向", items=[(a,a,a) for a in "XYZ"])
    bevel: bpy.props.FloatProperty(name="倒角宽度", min=.0001, default=.025, subtype="DISTANCE")
    shell: bpy.props.FloatProperty(name="厚度", default=.04, subtype="DISTANCE")
    copies: bpy.props.IntProperty(name="数量", default=3, min=2, max=128)
    offset: bpy.props.FloatProperty(name="相对偏移", default=1.18, min=-100, max=100)
    boolean: bpy.props.EnumProperty(name="布尔", items=[
        ("DIFFERENCE","差集",""), ("UNION","并集",""), ("INTERSECT","交集","")])



class MRELAY_OT_generate_model(bpy.types.Operator):
    bl_idname = "mrelay.generate_model"
    bl_label = "在游标处添加网格"
    bl_options = {"UNDO"}

    def execute(self,context):
        cfg = context.scene.mrelay_model
        try:
            generate(context,[dict(shape=cfg.shape,size=list(cfg.size),position=list(cfg.position),
                                   rotation=list(map(math.degrees,cfg.rotation)),color=list(cfg.color))])
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"},str(exc))
            return {"CANCELLED"}


class MRELAY_OT_modifier(bpy.types.Operator):
    bl_idname = "mrelay.modifier"
    bl_label = "添加可编辑修改器"
    bl_options = {"UNDO"}
    kind: bpy.props.EnumProperty(items=[
        ("MIRROR","镜像",""),("SOLIDIFY","实体化",""),("BEVEL","倒角",""),
        ("ARRAY","阵列",""),("BOOLEAN","布尔","")])

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (context.mode=="OBJECT" and ob is not None and ob.type=="MESH"
                and ob.is_editable and ob.select_get())

    def execute(self, context):
        ob, conf = context.active_object, context.scene.mrelay_model
        axis = "XYZ".index(conf.axis)
        if self.kind == "BOOLEAN":
            tools = [item for item in context.selected_objects if item != ob]
            if len(tools)!=1 or tools[0].type!="MESH" or not tools[0].is_editable:
                self.report({"WARNING"}, "先选一个可编辑网格作刀具，再选目标网格为活动物体")
                return {"CANCELLED"}
            cutter = tools[0]
        label = {"MIRROR":"镜像", "BEVEL":"倒角", "ARRAY":"阵列",
                 "SOLIDIFY":"实体化", "BOOLEAN":"布尔"}[self.kind]
        mod = ob.modifiers.new("MRelay · " + label, self.kind)
        if self.kind == "MIRROR":
            mod.use_axis = tuple(i==axis for i in range(3))
            mod.use_clip = True
        elif self.kind == "BEVEL":
            mod.width, mod.segments, mod.limit_method = conf.bevel, 3, "ANGLE"
            mod.harden_normals = True
        elif self.kind == "SOLIDIFY":
            mod.thickness = conf.shell
            mod.use_even_offset = True
        elif self.kind == "ARRAY":
            mod.count = conf.copies
            mod.relative_offset_displace = tuple(conf.offset if i==axis else 0 for i in range(3))
        elif self.kind == "BOOLEAN":
            mod.operation, mod.solver, mod.object = conf.boolean, "EXACT", cutter
            cutter.display_type = "WIRE"
            cutter.hide_render = True
        return {"FINISHED"}


class MRELAY_PT_modeling(bpy.types.Panel):
    bl_label = "建模"
    bl_order=0
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"

    def draw(self, context):
        layout, opts = self.layout, context.scene.mrelay_model

        for key in ("shape","size","position","rotation","color"):
            layout.prop(opts,key)
        layout.operator("mrelay.generate_model",icon="ADD")
        layout.separator()
        layout.label(text="活动网格 · 添加修改器")
        row = layout.row(align=True)
        row.prop(opts,"axis",expand=True)
        row.operator("mrelay.modifier", text="镜像").kind = "MIRROR"
        for field, label, kind in [("bevel","倒角","BEVEL"),("shell","实体化","SOLIDIFY")]:
            row = layout.row(align=True)
            row.prop(opts,field)
            row.operator("mrelay.modifier", text=label).kind = kind
        row = layout.row(align=True)
        row.prop(opts,"copies")
        row.prop(opts,"offset")
        layout.operator("mrelay.modifier", text="添加线性阵列").kind = "ARRAY"
        layout.label(text="先选刀具，再选目标")
        layout.label(text="刀具改线框，渲染时隐藏")
        row = layout.row(align=True)
        row.prop(opts,"boolean",text="")
        row.operator("mrelay.modifier",text="添加布尔").kind = "BOOLEAN"


_CLASSES = (MRELAY_PG_model, MRELAY_OT_generate_model, MRELAY_OT_modifier, MRELAY_PT_modeling)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_model = bpy.props.PointerProperty(type=MRELAY_PG_model)


def unregister():
    del bpy.types.Scene.mrelay_model
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


