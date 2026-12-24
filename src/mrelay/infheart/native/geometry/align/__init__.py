# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/align_object/__init__.py
# MRelay 2026-12-14: native registration and settings, no global keymaps.
import bpy
from bpy.props import BoolProperty,EnumProperty,PointerProperty,StringProperty
from .align_internal import MRELAY_OT_align_object
from .align_menu import MRELAY_MT_object_align_more
from .align_object_by_view import MRELAY_OT_object_align_by_view
from .pack_by_view import MRELAY_OT_pack_object
from .match_size import MRELAY_OT_match_asset_size
from . import arrange_operator, groups
from ..utils import object_group as unit
from ..utils.object_lock import locked_roots, set_locked, asset_members, lock_roots

class MRELAY_PG_align(bpy.types.PropertyGroup):
    plane:EnumProperty(name='排列平面',items=[('GROUND','地面',''),('VIEW','视图','')])
    ui_reduce_motion:BoolProperty(name='即时排列',default=True)
    mrelay_show_group_empties:BoolProperty(name='显示新组原点',default=True)

class MRELAY_OT_group_select(bpy.types.Operator):
    bl_idname='mrelay.group_select'
    bl_label='选择组'
    bl_options={'REGISTER','UNDO'}
    enter:BoolProperty()
    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='OBJECT' and bool(ctx.active_object and unit.group_chain(ctx.active_object))
    def execute(self,ctx):
        obj=ctx.active_object
        root=unit.selection_unit(obj,unit.entered_group(ctx.view_layer.objects))
        if not unit.is_group(root):
            root=unit.group_chain(obj)[-1]
        if root.name not in ctx.view_layer.objects:return {'CANCELLED'}
        for member in tuple(ctx.selected_objects):member.select_set(False)
        if self.enter:
            unit.enter_group(root)
            choices=[o for o in root.children if o.name in ctx.view_layer.objects and not o.hide_select and o.visible_get()]
            if not choices:
                unit.leave_group()
                unit.select_unit(root)
                self.report({'WARNING'},'组内没有可编辑的可见物体')
                return {'CANCELLED'}
            focus=obj if obj in choices else choices[0]
            focus.select_set(True)
        else:
            unit.select_unit(root)
            focus=root
        ctx.view_layer.objects.active=focus
        return {'FINISHED'}

class MRELAY_OT_lock_assets(bpy.types.Operator):
    bl_idname='mrelay.lock_assets'
    bl_label='锁定或解锁资产'
    bl_options={'REGISTER','UNDO'}
    unlock:StringProperty(options={'SKIP_SAVE'})
    @classmethod
    def poll(cls,ctx):return ctx.mode=='OBJECT'
    def execute(self,ctx):
        objects=tuple(ctx.selected_objects)
        if self.unlock:
            obj=ctx.view_layer.objects.get(self.unlock)
            if obj is None or obj not in locked_roots(ctx.view_layer.objects,ctx.view_layer):
                return {'CANCELLED'}
            objects=(obj,)
        if not objects:return {'CANCELLED'}
        members=[obj for root in lock_roots(objects) for obj in asset_members(root)]
        if any(not obj.is_editable or obj.name not in ctx.view_layer.objects for obj in members):
            self.report({'WARNING'},'资产含只读或不在当前视图层的成员')
            return {'CANCELLED'}
        if not self.unlock and any(obj.hide_select for obj in members):
            self.report({'WARNING'},'请先解除已有的局部锁定')
            return {'CANCELLED'}
        set_locked(objects,not self.unlock,ctx.view_layer)
        return {'FINISHED'}

class MRELAY_PT_alignment(bpy.types.Panel):
    bl_label='对齐、匹配与编组'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,ctx):
        ui=self.layout
        ui.operator_context='INVOKE_DEFAULT'
        opt=ctx.window_manager.mrelay_align
        row=ui.row(align=True)
        row.operator('mrelay.group_objects',text='编组')
        row.operator('mrelay.ungroup_objects',text='解组')
        row.operator('mrelay.group_rename',text='改名')
        row=ui.row(align=True)
        row.operator('mrelay.group_select',text='选择组').enter=False
        row.operator('mrelay.group_select',text='进组').enter=True
        row.operator('mrelay.group_exit',text='退出')
        ui.prop(opt,'mrelay_show_group_empties')
        ui.label(text='按视图对齐')
        grid=ui.grid_flow(columns=3,even_columns=True,align=True)
        for key,label in zip(('Left_Up','Up','Right_Up','Left','Center','Right','Left_Down','Down','Right_Down'),
                             ('左上','上','右上','左','居中','右','左下','下','右下')):
            grid.operator('mrelay.object_align_by_view',text=label).align_mode='Align_'+key
        ui.label(text='紧密排列')
        row=ui.row(align=True)
        for mode,label in [('ROW','横排'),('COLUMN','竖排'),('GRID','网格')]:
            row.operator('mrelay.pack_object',text=label).pack_mode=mode
        ui.label(text='匹配活动物体尺寸')
        row=ui.row(align=True)
        for axis,label in [('LENGTH','长度'),('WIDTH','宽度'),('OVERALL','整体')]:
            row.operator('mrelay.match_asset_size',text=label).axis=axis
        row=ui.row(align=True)
        row.operator('mrelay.align_object',text='包围盒对齐').align_mode='ALIGN'
        row.operator('mrelay.align_object',text='等距分布').align_mode='DISTRIBUTION'
        ui.menu('MRELAY_MT_object_align_more',text='原点、活动物体与游标')
        ui.separator()
        ui.label(text='按资产层级排列')
        ui.row(align=True).prop(opt,'plane',expand=True)
        ui.prop(opt,'ui_reduce_motion')
        row=ui.row(align=True)
        for mode,label in [('ROW','横排'),('COLUMN','竖排'),('GRID','网格')]:
            op=row.operator('mrelay.arrange_assets',text=label)
            op.mode,op.plane=mode,opt.plane
        ui.separator()
        ui.operator('mrelay.lock_assets',text='锁定选中资产',icon='LOCKED').unlock=''
        for root in locked_roots(ctx.view_layer.objects,ctx.view_layer):
            ui.operator('mrelay.lock_assets',text=root.name,icon='UNLOCKED').unlock=root.name

_classes=(MRELAY_PG_align,MRELAY_OT_align_object,MRELAY_OT_object_align_by_view,MRELAY_OT_pack_object,
          MRELAY_MT_object_align_more,arrange_operator.MRELAY_OT_arrange_assets,
          arrange_operator.MRELAY_OT_adjust_arrangement,MRELAY_OT_match_asset_size,*groups.classes,
          MRELAY_OT_group_select,MRELAY_OT_lock_assets,MRELAY_PT_alignment)

def register():
    for cls in _classes:bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_align=PointerProperty(type=MRELAY_PG_align,options={'SKIP_SAVE'})
    arrange_operator.register_handlers()

def unregister():
    arrange_operator.unregister_handlers()
    unit.leave_group()
    del bpy.types.WindowManager.mrelay_align
    for cls in reversed(_classes):bpy.utils.unregister_class(cls)
