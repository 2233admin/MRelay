# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/scatter_tool/tool.py
# MRelay 2026-12-14: ported names, viewport and scene-scoped operations.


import bpy
from bpy.props import BoolProperty, FloatProperty, EnumProperty, PointerProperty
from bpy.types import PropertyGroup

def draw_random_toggle(layout,data,prop_name,**kwargs):
    layout.prop(data,prop_name,text="",icon="MOD_NOISE",toggle=True,**kwargs)

def draw_random_operator(layout,op_idname,**kwargs):
    layout.operator(op_idname,icon="MOD_NOISE",**kwargs)

from ..support import PROP_TCTX, DEFAULT_TCTX


class MRelayScatterToolSceneProps(PropertyGroup):
    # 笔刷
    radius: FloatProperty(name="半径", description="Brush radius",
                          default=1.0, min=0.001, soft_max=20.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    use_random_radius: BoolProperty(name="随机半径",
                                    description="Randomize the brush radius per stamp between Radius and Max Radius",
                                    default=False, translation_context=PROP_TCTX)
    radius_max: FloatProperty(name="最大半径",
                              description="Upper bound of the random brush radius",
                              default=2.0, min=0.001, soft_max=20.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    use_pressure_radius: BoolProperty(name="压感半径",
                                      description="Use tablet pen pressure to drive brush radius between "
                                                  "Min and Max Radius (shown live at the brush)",
                                      default=False, translation_context=PROP_TCTX)
    pressure_radius_min: FloatProperty(name="Pressure Min Radius",
                                         description="Brush radius at the lightest pressure",
                                         default=0.2, min=0.001, soft_max=20.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    pressure_radius_max: FloatProperty(name="Pressure Max Radius",
                                       description="Brush radius at the firmest pressure",
                                       default=2.0, min=0.001, soft_max=20.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    density: FloatProperty(name="密度",
                           description="Target number of instances per square unit of brush area. "
                                       "The tool keeps trying placements to reach this density, "
                                       "so a large Min Distance no longer starves the result",
                           default=5.0, min=0.01, soft_max=50.0, translation_context=PROP_TCTX)
    use_random_density: BoolProperty(name="随机密度",
                                     description="Randomize the density per stamp between Density and Max Density",
                                     default=False, translation_context=PROP_TCTX)
    density_max: FloatProperty(name="最大密度",
                               description="Upper bound of the random density",
                               default=10.0, min=0.01, soft_max=50.0, translation_context=PROP_TCTX)
    use_pressure_density: BoolProperty(name="压感密度",
                                       description="Use tablet pen pressure to drive density: "
                                                   "pressure is mapped between Min and Max Density "
                                                   "(the current pressure is shown at the brush)",
                                       default=False, translation_context=PROP_TCTX)
    pressure_density_min: FloatProperty(name="Pressure Min Density",
                                        description="Density at the lightest pressure",
                                        default=0.5, min=0.0, soft_max=50.0, translation_context=PROP_TCTX)
    pressure_density_max: FloatProperty(name="Pressure Max Density",
                                        description="Density at the firmest pressure",
                                        default=10.0, min=0.01, soft_max=50.0, translation_context=PROP_TCTX)
    min_dist: FloatProperty(name="最小距离",
                            description="Minimum distance between scattered objects (0 = off)",
                            default=0.0, min=0.0, soft_max=10.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    use_random_min_dist: BoolProperty(name="随机间隔",
                                      description="Randomize the spacing between objects, picking a value "
                                                  "between Min Distance and Max Distance for each placement",
                                      default=False, translation_context=PROP_TCTX)
    min_dist_max: FloatProperty(name="最大距离",
                                description="Upper bound of the random spacing",
                                default=0.5, min=0.0, soft_max=10.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    use_stacking: BoolProperty(name="叠加",
                               description="Allow scattering on top of already scattered objects, "
                                           "stacking them up like a tower",
                               default=False, translation_context=PROP_TCTX)

    # 防穿插
    avoid_overlap: BoolProperty(name="避免重叠",
                                description="Keep instances apart based on their bounding size",
                                default=False, translation_context=PROP_TCTX)
    overlap_factor: FloatProperty(name="间距倍率",
                                  description="Multiplier on the combined bounding radius",
                                  default=0.8, min=0.0, soft_max=2.0, translation_context=PROP_TCTX)

    # 变换随机
    scale_min: FloatProperty(name="最小缩放", default=0.8, min=0.001, soft_max=10.0, translation_context=PROP_TCTX)
    scale_max: FloatProperty(name="最大缩放", default=1.2, min=0.001, soft_max=10.0, translation_context=PROP_TCTX)
    use_random_scale: BoolProperty(name="随机缩放",
                                   description="Randomize scale between Scale Min and Scale Max. "
                                               "When off, every instance uses the fixed Scale (Min) value",
                                   default=True, translation_context=PROP_TCTX)
    use_pressure_scale: BoolProperty(name="压感缩放",
                                     description="Use tablet pen pressure to drive scale between "
                                                 "Scale Min and Scale Max (the current pressure is shown at the brush)",
                                     default=False, translation_context=PROP_TCTX)
    random_scale_axis: BoolProperty(name="各轴独立随机",
                                    description="Randomize each axis independently for non-uniform (stretched) scaling. "
                                                "When off, scaling is uniform across all axes",
                                    default=False, translation_context=PROP_TCTX)
    z_offset: FloatProperty(name="高度",
                            description="Distance from the surface along its normal",
                            default=0.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    use_random_height: BoolProperty(name="随机高度",
                                    description="Randomize the normal height between Height and Max Height",
                                    default=False, translation_context=PROP_TCTX)
    z_offset_max: FloatProperty(name="最大高度",
                                description="Upper bound of the random normal height",
                                default=0.5, subtype="DISTANCE", translation_context=PROP_TCTX)
    align_normal: BoolProperty(name="沿法线对齐",
                               description="Align scattered objects to the surface normal",
                               default=True, translation_context=PROP_TCTX)
    random_rotation: BoolProperty(name="随机旋转",
                                  description="Randomize rotation around the surface normal",
                                  default=True, translation_context=PROP_TCTX)
    tilt_max: FloatProperty(name="随机倾斜",
                            description="Maximum random tilt away from the normal (degrees)",
                            default=0.0, min=0.0, max=90.0, subtype="ANGLE", translation_context=PROP_TCTX)

    # 过滤
    limit_to_surface: BoolProperty(name="限制在表面",
                                   description="Only place objects where the brush actually overlaps a surface. "
                                               "Samples that fall outside the surface are skipped, so a brush "
                                               "larger than the surface will not scatter objects beyond its edge",
                                   default=True, translation_context=PROP_TCTX)
    use_slope_limit: BoolProperty(name="限制坡度",
                                  description="Only scatter on surfaces flatter than the limit",
                                  default=False, translation_context=PROP_TCTX)
    slope_limit: FloatProperty(name="最大坡度",
                               description="Maximum surface slope angle (degrees)",
                               default=30.0, min=0.0, max=90.0, subtype="ANGLE", translation_context=PROP_TCTX)
    use_height_limit: BoolProperty(name="限制高度",
                                   description="Only scatter within a world Z range",
                                   default=False, translation_context=PROP_TCTX)
    height_min: FloatProperty(name="最小高度", default=0.0, subtype="DISTANCE", translation_context=PROP_TCTX)
    height_max: FloatProperty(name="最大高度", default=10.0, subtype="DISTANCE", translation_context=PROP_TCTX)

    # 遮罩
    use_mask: BoolProperty(name="密度蒙版",
                           description="Use an image texture (via UV) to control density",
                           default=False, translation_context=PROP_TCTX)
    mask_image: PointerProperty(name="蒙版", type=bpy.types.Image, translation_context=DEFAULT_TCTX)
    mask_invert: BoolProperty(name="反转蒙版", default=False, translation_context=PROP_TCTX)

    # 复制方式
    duplicate: EnumProperty(name="复制方式",
                            items=[("INSTANCE", "Instance", "Create linked instances (share mesh data)"),
                                   ("COPY", "Object", "Create full copies (independent mesh data)")],
                            default="INSTANCE", translation_context=DEFAULT_TCTX)


class MRELAY_TL_ScatterTool(bpy.types.WorkSpaceTool):
    bl_idname = "mrelay.scatter_tool"
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_label = "MRelay 散布笔刷"
    bl_description = "在表面绘制散布实例"
    bl_icon = "brush.draw"
    bl_keymap = (
        ("mrelay.native_scatter_brush",
         {"type": "MOUSEMOVE", "value": "ANY"},
         {"properties": []}),
        ("mrelay.native_scatter_brush",
         {"type": "LEFTMOUSE", "value": "PRESS"},
         {"properties": []}),
        # Esc hands control back to the tool the Studio chooses for the selection.
        ("mrelay.scatter_exit",
         {"type": "ESC", "value": "PRESS"},
         {"properties": []}),
    )

    def draw_settings(context, layout, tool):
        layout.prop(context.window_manager, "mrelay_show_scatter_tool_help", text="", icon="QUESTION", toggle=True)
        prop = context.scene.mrelay_scatter_tool

        # 半径：压感 + 随机（范围在折叠弹窗）
        row = layout.row(align=True)
        row.prop(prop, "radius")
        row.prop(prop, "use_pressure_radius", text="", icon="STYLUS_PRESSURE", toggle=True)
        if prop.use_pressure_radius:
            row.popover(panel="MRELAY_PT_ScatterPressureRadius", text="")
        draw_random_toggle(row, prop, "use_random_radius")
        if prop.use_random_radius:
            row.popover(panel="MRELAY_PT_ScatterRandRadius", text="")

        # 密度：压感 + 随机
        row = layout.row(align=True)
        row.prop(prop, "density")
        row.prop(prop, "use_pressure_density", text="", icon="STYLUS_PRESSURE", toggle=True)
        if prop.use_pressure_density:
            row.popover(panel="MRELAY_PT_ScatterPressure", text="")
        draw_random_toggle(row, prop, "use_random_density")
        if prop.use_random_density:
            row.popover(panel="MRELAY_PT_ScatterRandDensity", text="")

        # 最小距离 + 随机
        row = layout.row(align=True)
        row.prop(prop, "min_dist")
        draw_random_toggle(row, prop, "use_random_min_dist")
        if prop.use_random_min_dist:
            row.popover(panel="MRELAY_PT_ScatterRandDist", text="")

        # 缩放 + 压感 + 随机
        row = layout.row(align=True)
        row.prop(prop, "scale_min", text="缩放")
        row.prop(prop, "use_pressure_scale", text="", icon="STYLUS_PRESSURE", toggle=True)
        if prop.use_pressure_scale:
            row.popover(panel="MRELAY_PT_ScatterScale", text="")
        draw_random_toggle(row, prop, "use_random_scale")
        if prop.use_random_scale:
            row.popover(panel="MRELAY_PT_ScatterScale", text="")

        row = layout.row(align=True)
        row.prop(prop, "use_stacking", text="", icon="MOD_ARRAY", toggle=True)
        row.popover(panel="MRELAY_PT_ScatterSource", text="", icon="OBJECT_DATA")
        row.popover(panel="MRELAY_PT_ScatterTool", text="", icon="PREFERENCES")
        row.operator("mrelay.scatter_apply", text="", icon="CHECKMARK")
        row.operator("mrelay.scatter_clear", text="", icon="TRASH")


class _MRelayScatterPopover:
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"


class MRELAY_PT_ScatterPressureRadius(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "压感半径"
    bl_idname = "MRELAY_PT_ScatterPressureRadius"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "pressure_radius_min", text="最小")
        col.prop(prop, "pressure_radius_max", text="最大")
        layout.label(text="Live pressure is shown at the brush", icon="INFO")


class MRELAY_PT_ScatterRandRadius(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "随机半径"
    bl_idname = "MRELAY_PT_ScatterRandRadius"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "radius", text="最小")
        col.prop(prop, "radius_max", text="最大")


class MRELAY_PT_ScatterPressure(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "压感密度"
    bl_idname = "MRELAY_PT_ScatterPressure"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "pressure_density_min", text="最小")
        col.prop(prop, "pressure_density_max", text="最大")
        layout.label(text="Live pressure is shown at the brush", icon="INFO")


class MRELAY_PT_ScatterRandDensity(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "随机密度"
    bl_idname = "MRELAY_PT_ScatterRandDensity"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "density", text="最小")
        col.prop(prop, "density_max", text="最大")


class MRELAY_PT_ScatterScale(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "缩放"
    bl_idname = "MRELAY_PT_ScatterScale"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "scale_min", text="最小")
        col.prop(prop, "scale_max", text="最大")
        layout.prop(prop, "random_scale_axis")


class MRELAY_PT_ScatterRandDist(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "随机间隔"
    bl_idname = "MRELAY_PT_ScatterRandDist"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "min_dist", text="最小")
        col.prop(prop, "min_dist_max", text="最大")


class MRELAY_PT_ScatterRandHeight(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "随机高度"
    bl_idname = "MRELAY_PT_ScatterRandHeight"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        prop = context.scene.mrelay_scatter_tool
        col = layout.column(align=True)
        col.prop(prop, "z_offset", text="最小")
        col.prop(prop, "z_offset_max", text="最大")


class MRELAY_PT_ScatterSource(_MRelayScatterPopover, bpy.types.Panel):
    bl_label = "散布来源"
    bl_idname = "MRELAY_PT_ScatterSource"

    def draw(self, context):
        layout = self.layout
        from .op import _SOURCE_TYPES
        srcs = [o for o in context.selected_objects if o.type in _SOURCE_TYPES]
        layout.label(text="来源权重", icon="OBJECT_DATA")
        if srcs:
            col = layout.column(align=True)
            for o in srcs:
                row = col.row(align=True)
                row.label(text=o.name)
                row.prop(o, "mr_native_scatter_weight", text="")
            draw_random_operator(layout, "mrelay.scatter_random_weights")
        else:
            layout.label(text="选中物体以设置散布权重", icon="INFO")


class MRELAY_PT_ScatterTool(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_label = "MRelay 散布笔刷"
    bl_description = "在表面绘制散布实例"
    bl_idname = "MRELAY_PT_ScatterTool"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        prop = context.scene.mrelay_scatter_tool

        layout.label(text="笔刷", icon="BRUSH_DATA")
        layout.prop(prop, "radius")
        layout.prop(prop, "use_pressure_radius")
        if prop.use_pressure_radius:
            col = layout.column(align=True)
            col.prop(prop, "pressure_radius_min", text="Pressure Min")
            col.prop(prop, "pressure_radius_max", text="最大")
        layout.prop(prop, "use_random_radius")
        if prop.use_random_radius:
            layout.prop(prop, "radius_max")
        layout.prop(prop, "density")
        layout.prop(prop, "use_pressure_density")
        if prop.use_pressure_density:
            col = layout.column(align=True)
            col.prop(prop, "pressure_density_min", text="Pressure Min")
            col.prop(prop, "pressure_density_max", text="最大")
        layout.prop(prop, "use_random_density")
        if prop.use_random_density:
            layout.prop(prop, "density_max")
        layout.prop(prop, "min_dist")
        layout.prop(prop, "use_random_min_dist")
        if prop.use_random_min_dist:
            layout.prop(prop, "min_dist_max")
        layout.prop(prop, "avoid_overlap")
        if prop.avoid_overlap:
            layout.prop(prop, "overlap_factor")
        layout.prop(prop, "use_stacking")

        layout.separator()
        layout.label(text="变换", icon="ORIENTATION_GLOBAL")
        layout.prop(prop, "use_pressure_scale")
        layout.prop(prop, "use_random_scale")
        col = layout.column(align=True)
        if prop.use_random_scale or prop.use_pressure_scale:
            col.prop(prop, "scale_min", text="最小缩放")
            col.prop(prop, "scale_max", text="最大缩放")
            if prop.use_random_scale:
                layout.prop(prop, "random_scale_axis")
        else:
            col.prop(prop, "scale_min", text="缩放")
        layout.prop(prop, "z_offset")
        layout.prop(prop, "use_random_height")
        if prop.use_random_height:
            layout.prop(prop, "z_offset_max")
        layout.prop(prop, "align_normal")
        layout.prop(prop, "random_rotation")
        layout.prop(prop, "tilt_max")

        layout.separator()
        layout.label(text="Filter", icon="FILTER")
        layout.prop(prop, "limit_to_surface")
        layout.prop(prop, "use_slope_limit")
        if prop.use_slope_limit:
            layout.prop(prop, "slope_limit")
        layout.prop(prop, "use_height_limit")
        if prop.use_height_limit:
            col = layout.column(align=True)
            col.prop(prop, "height_min")
            col.prop(prop, "height_max")

        layout.separator()
        layout.label(text="密度蒙版", icon="TEXTURE")
        layout.prop(prop, "use_mask")
        if prop.use_mask:
            layout.template_ID(prop, "mask_image", open="image.open")
            layout.prop(prop, "mask_invert")

        layout.separator()
        layout.label(text="来源权重", icon="OBJECT_DATA")
        from .op import _SOURCE_TYPES
        srcs = [o for o in context.selected_objects if o.type in _SOURCE_TYPES]
        if srcs:
            col = layout.column(align=True)
            col.use_property_split = False
            for o in srcs:
                row = col.row(align=True)
                row.label(text=o.name)
                row.prop(o, "mr_native_scatter_weight", text="")
            draw_random_operator(layout, "mrelay.scatter_random_weights")
        else:
            layout.label(text="选中物体以设置散布权重", icon="INFO")

        layout.separator()
        layout.prop(prop, "duplicate")


_POPOVERS = (
    MRELAY_PT_ScatterPressureRadius,
    MRELAY_PT_ScatterRandRadius,
    MRELAY_PT_ScatterPressure,
    MRELAY_PT_ScatterRandDensity,
    MRELAY_PT_ScatterScale,
    MRELAY_PT_ScatterRandDist,
    MRELAY_PT_ScatterRandHeight,
    MRELAY_PT_ScatterSource,
)


def register():
    bpy.types.WindowManager.mrelay_show_scatter_tool_help = BoolProperty(
        name="Show Scatter Tool Help",
        description="Show the scatter tool's keys above the bottom of the viewport",
        default=True,
        translation_context=PROP_TCTX,
    )
    bpy.utils.register_class(MRelayScatterToolSceneProps)
    for cls in _POPOVERS:
        bpy.utils.register_class(cls)
    bpy.utils.register_class(MRELAY_PT_ScatterTool)
    bpy.types.Scene.mrelay_scatter_tool = bpy.props.PointerProperty(type=MRelayScatterToolSceneProps)
    bpy.types.Object.mr_native_scatter_weight = bpy.props.FloatProperty(
        name="散布权重",
        description="Relative probability of this object when scattering multiple sources",
        default=1.0, min=0.0, soft_max=10.0, translation_context=PROP_TCTX)

    if not bpy.app.background:bpy.utils.register_tool(MRELAY_TL_ScatterTool,separator=True)


def unregister():
    if not bpy.app.background:bpy.utils.unregister_tool(MRELAY_TL_ScatterTool)
    bpy.utils.unregister_class(MRELAY_PT_ScatterTool)
    for cls in reversed(_POPOVERS):
        bpy.utils.unregister_class(cls)

    del bpy.types.Scene.mrelay_scatter_tool
    del bpy.types.Object.mr_native_scatter_weight
    del bpy.types.WindowManager.mrelay_show_scatter_tool_help
    bpy.utils.unregister_class(MRelayScatterToolSceneProps)
