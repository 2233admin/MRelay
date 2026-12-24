# SPDX-License-Identifier: GPL-3.0-only
"""MRelay's XY board adapter for InfHeartOS's XZ rectangle solver."""
import bpy
from mathutils import Vector
from .board_snap import Rect, SnapField, snap_move, union


def pictures(scene):
    return sorted((o for o in scene.objects if o.get("mrelay_picture") and o.type=='MESH'),
                  key=lambda o:(o.location.z,o.name), reverse=True)


def bounds(obj):
    xy = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return Rect(obj.name,min(v.x for v in xy),min(v.y for v in xy),
                max(v.x for v in xy),max(v.y for v in xy))


def editable(items):
    for obj in items:
        if (not obj.is_editable or obj.parent or obj.constraints or obj.hide_select
                or any(obj.lock_location) or obj.animation_data or len(obj.users_scene)>1):
            raise ValueError(f"{obj.name} 已锁定、动画驱动或跨场景共享，请先创建独立副本")


def snap(ctx):
    ctx.view_layer.update()
    items = [o for o in pictures(ctx.scene) if o.visible_get()]
    chosen = [o for o in items if o.select_get()]
    others = [o for o in items if not o.select_get()]
    if not chosen or not others:
        raise ValueError("选中待吸附的图片，并保留至少一张未选图片作为参照")
    editable(chosen)
    mover=union('selection',[bounds(o) for o in chosen])
    result=snap_move(mover,SnapField.of([bounds(o) for o in others]),ctx.scene.mr_snap_distance)
    for obj in chosen:
        obj.location.x += result.rect.left-mover.left
        obj.location.y += result.rect.bottom-mover.bottom
    return result


def reorder(scene,obj,direction):
    items = pictures(scene)
    i=items.index(obj)
    j=i+direction
    if not 0<=j<len(items):
        raise ValueError("已经位于边界")
    editable([obj])
    items.pop(i)
    items.insert(j,obj)
    # Keep all other layers fixed whenever a depth slot is available.
    above=items[j-1].location.z if j else None
    below=items[j+1].location.z if j+1<len(items) else None
    if above is None:obj.location.z=below+.001
    elif below is None:obj.location.z=above-.001
    elif above-below>1e-5:obj.location.z=(above+below)/2
    else:
        editable(items)
        top=items[0].location.z
        for rank,picture in enumerate(items):picture.location.z=top-rank*.001


class MR_OT_layer_edit(bpy.types.Operator):
    bl_idname='mrelay.layer_edit'
    bl_label='画板图层'
    bl_options={'UNDO'}
    action:bpy.props.StringProperty(options={'HIDDEN'})
    target:bpy.props.StringProperty(options={'HIDDEN'})

    def execute(self,ctx):
        try:
            if ctx.mode!='OBJECT':raise ValueError('请先切换至物体模式')
            if self.action=='snap':
                result=snap(ctx)
                if not result.x and not result.z:self.report({'INFO'},'容差内没有吸附目标')
                return {'FINISHED'}
            obj=ctx.view_layer.objects.get(self.target)
            if not obj or obj not in pictures(ctx.scene):
                raise ValueError('找不到画板图层')
            if self.action in {'up','down'}:
                reorder(ctx.scene,obj,-1 if self.action=='up' else 1)
            elif self.action=='select':
                if obj.hide_select or not obj.visible_get():raise ValueError('请先解锁并显示该层')
                for old in ctx.selected_objects:old.select_set(False)
                obj.select_set(True)
                ctx.view_layer.objects.active=obj
            else:raise ValueError('未知操作')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


def draw(ui,ctx):
    items=pictures(ctx.scene)
    if not items:return
    box=ui.box()
    box.label(text=f"画板图层 · {len(items)}")
    box.prop(ctx.scene,'mr_snap_distance')
    box.operator("mrelay.layer_edit",text="吸附选中图片 · 对齐或等距").action='snap'
    for index,obj in enumerate(items):
        if ctx.view_layer.objects.get(obj.name)!=obj:continue
        row=box.row(align=True)
        op=row.operator("mrelay.layer_edit",text=obj.name,depress=obj.select_get())
        op.action,op.target='select',obj.name
        row.prop(obj,'hide_viewport',text='',icon_only=True)
        row.prop(obj,'hide_render',text='',icon_only=True)
        row.prop(obj,'hide_select',text='',icon_only=True)
        for action,icon,enabled in [('up','TRIA_UP',index>0),('down','TRIA_DOWN',index<len(items)-1)]:
            part=row.row(align=True)
            part.enabled=enabled and not obj.hide_select
            op=part.operator('mrelay.layer_edit',text='',icon=icon)
            op.action,op.target=action,obj.name
    obj=ctx.active_object
    if obj and obj in items and obj.active_material and obj.active_material.use_nodes:
        nodes=obj.active_material.node_tree.nodes
        if 'MR_Opacity' in nodes:
            box.prop(nodes['MR_Opacity'].inputs[0],'default_value',text='不透明度',slider=True)
            box.label(text='在材质预览或渲染视图查看透明度')


def register():
    bpy.utils.register_class(MR_OT_layer_edit)
    bpy.types.Scene.mr_snap_distance=bpy.props.FloatProperty(name='吸附距离',min=.0001,default=.15,subtype='DISTANCE')


def unregister():
    del bpy.types.Scene.mr_snap_distance
    bpy.utils.unregister_class(MR_OT_layer_edit)
