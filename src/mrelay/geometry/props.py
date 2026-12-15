# Ported from InfHeartOS src/place_tool/tool.py, src/property/transform_tool_props.py, src/preferences/place_tool_prefs.py, src/scatter_tool/tool.py
# SPDX-License-Identifier: GPL-3.0-only
"""Settings of the transform and scatter tools: per scene, as the tool header shows them, plus per-object axes."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)

_AXES = [("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")]
_DUPLICATE = [
    ("INSTANCE", "实例", "创建共享数据的实例"),
    ("COPY", "物体", "创建完整副本"),
]


def _redraw(self, context):
    for window in getattr(context.window_manager, "windows", ()):
        for area in window.screen.areas if window.screen else ():
            if area.type == "VIEW_3D":
                area.tag_redraw()


class MRELAY_PG_place(bpy.types.PropertyGroup):
    orient: EnumProperty(
        name="朝向",
        items=[
            ("OBJECT", "默认", "保持物体旋转", "ORIENTATION_GLOBAL", 0),
            ("NORMAL", "表面", "放置时把物体朝向对齐到命中点的表面法线", "SNAP_NORMAL", 1),
        ],
        default="NORMAL",
    )
    axis: EnumProperty(name="轴向", items=_AXES, default="Z", update=_redraw)
    invert_axis: BoolProperty(name="反转轴向", default=False, update=_redraw)
    setting_axis: BoolProperty(name="设置轴向", default=False, update=_redraw)
    use_object_axis: BoolProperty(
        name="按物体轴对齐", description="使用每个物体自己的上轴，而不是场景轴", default=True, update=_redraw
    )
    coll_stop: BoolProperty(name="碰撞停止", description="相交时停止移动", default=False)
    ground_place: BoolProperty(name="不低于地面", description="禁止物体穿过地面 Z=0", default=False)
    other_bbox_calc_mode: EnumProperty(
        name="其他物体包围盒",
        items=[
            ("ACCURATE", "精确", "使用物体可见的包围盒（较慢）"),
            ("FAST", "快速", "使用网格基础包围盒（较快）"),
        ],
        default="ACCURATE",
    )
    build_other_inst: BoolProperty(name="包含几何节点实例的包围盒", default=False)
    align_mode: EnumProperty(
        name="表面贴合",
        description="放置的物体如何贴合光标下的表面",
        items=[
            ("AUTO", "自动", "贴合模型表面；在画板和地面上保持直立"),
            ("ALWAYS", "总是", "贴合光标下的所有表面"),
            ("OFF", "关闭", "始终保持直立"),
        ],
        default="AUTO",
    )
    snap_surface: BoolProperty(
        name="吸附到表面", description="拖动物体会放到光标下的表面上；按住 Ctrl 改为移动", default=False
    )
    corner_drag: EnumProperty(
        name="拖动角",
        description="拖动边界框的角时的默认行为；按住 Shift 切换为另一种",
        items=[
            ("EVEN", "等比", "拖角等比缩放；按住 Shift 自由拉伸"),
            ("FREE", "自由拉伸", "拖角自由拉伸；按住 Shift 等比缩放"),
        ],
        default="EVEN",
    )
    duplicate: EnumProperty(name="复制方式", items=_DUPLICATE, default="COPY")
    gizmo_show: BoolProperty(
        name="显示变换手柄", description="显示平移箭头与平面手柄", default=False, update=_redraw
    )
    gizmo_alpha_vary: BoolProperty(name="手柄透明度随视角变化", default=True)
    gizmo_alpha: FloatProperty(name="手柄不透明度", default=0.5, min=0.1, max=1.0, update=_redraw)
    gizmo_color: FloatVectorProperty(
        name="手柄颜色", subtype="COLOR", size=3, default=(0.48, 0.4, 1.0), min=0.0, max=1.0, update=_redraw
    )
    gizmo_scale: FloatProperty(name="手柄大小", default=0.5, min=0.1, max=2.0, update=_redraw)
    move_event_count: IntProperty(
        name="拖动判定次数", description="快速点选时不会误触移动；需要时调大", default=6, min=1, max=15
    )
    angle_step: IntProperty(name="吸附角度", default=15, min=1, max=180)
    angle_step_shift: IntProperty(name="Shift 吸附角度", default=1, min=1, max=180)
    angle_step_alt: IntProperty(name="Alt 吸附角度", default=45, min=1, max=180)
    offset_step: FloatProperty(name="抬高步长", default=1.0, min=0.01, max=180)
    offset_step_shift: FloatProperty(name="Shift 抬高步长", default=0.1, min=0.01, max=180)
    offset_step_alt: FloatProperty(name="Alt 抬高步长", default=5.0, min=0.01, max=180)
    box_color: FloatVectorProperty(
        name="包围盒颜色", subtype="COLOR", size=4, default=(0.56, 0.57, 1.0, 1.0), min=0.0, max=1.0
    )
    box_alert: BoolProperty(name="碰撞提示", default=False)
    box_width: FloatProperty(name="线宽", default=2.0, min=1.0, max=5.0)
    show_image_hud: BoolProperty(
        name="图片平面标注", description="在图片平面的顶边显示名称和像素尺寸", default=True
    )

    def angle_steps(self) -> dict:
        return {"normal": self.angle_step, "shift": self.angle_step_shift, "alt": self.angle_step_alt}

    def offset_steps(self) -> dict:
        return {"normal": self.offset_step, "shift": self.offset_step_shift, "alt": self.offset_step_alt}


class MRELAY_PG_scatter(bpy.types.PropertyGroup):
    radius: FloatProperty(
        name="半径", description="笔刷半径", default=1.0, min=0.001, soft_max=20.0, subtype="DISTANCE"
    )
    use_random_radius: BoolProperty(
        name="随机半径", description="每次落笔在半径与最大半径之间随机", default=False
    )
    radius_max: FloatProperty(name="最大半径", default=2.0, min=0.001, soft_max=20.0, subtype="DISTANCE")
    use_pressure_radius: BoolProperty(name="压感半径", description="用数位笔压感控制半径", default=False)
    pressure_radius_min: FloatProperty(
        name="压感最小半径", default=0.2, min=0.001, soft_max=20.0, subtype="DISTANCE"
    )
    pressure_radius_max: FloatProperty(
        name="压感最大半径", default=2.0, min=0.001, soft_max=20.0, subtype="DISTANCE"
    )
    density: FloatProperty(
        name="密度", description="笔刷面积内每平方单位的目标数量", default=5.0, min=0.01, soft_max=50.0
    )
    use_random_density: BoolProperty(name="随机密度", default=False)
    density_max: FloatProperty(name="最大密度", default=10.0, min=0.01, soft_max=50.0)
    use_pressure_density: BoolProperty(
        name="压感密度", description="用压感在最小与最大密度之间取值", default=False
    )
    pressure_density_min: FloatProperty(name="压感最小密度", default=0.5, min=0.0, soft_max=50.0)
    pressure_density_max: FloatProperty(name="压感最大密度", default=10.0, min=0.01, soft_max=50.0)
    min_dist: FloatProperty(
        name="最小间距",
        description="副本之间的最小距离（0 为关闭）",
        default=0.0,
        min=0.0,
        soft_max=10.0,
        subtype="DISTANCE",
    )
    use_random_min_dist: BoolProperty(name="随机间距", default=False)
    min_dist_max: FloatProperty(name="最大间距", default=0.5, min=0.0, soft_max=10.0, subtype="DISTANCE")
    use_stacking: BoolProperty(
        name="堆叠", description="允许在已散布的物体上继续散布，像塔一样叠起", default=False
    )
    avoid_overlap: BoolProperty(name="避免重叠", description="按包围尺寸保持间距", default=False)
    overlap_factor: FloatProperty(
        name="重叠间距", description="合并包围半径的倍数", default=0.8, min=0.0, soft_max=2.0
    )
    scale_min: FloatProperty(name="最小缩放", default=0.8, min=0.001, soft_max=10.0)
    scale_max: FloatProperty(name="最大缩放", default=1.2, min=0.001, soft_max=10.0)
    use_random_scale: BoolProperty(name="随机缩放", description="关闭时每个副本都用最小缩放", default=True)
    use_pressure_scale: BoolProperty(name="压感缩放", default=False)
    random_scale_axis: BoolProperty(name="按轴随机缩放", description="各轴独立随机（非等比）", default=False)
    z_offset: FloatProperty(name="高度", description="沿法线离开表面的距离", default=0.0, subtype="DISTANCE")
    use_random_height: BoolProperty(name="随机高度", default=False)
    z_offset_max: FloatProperty(name="最大高度", default=0.5, subtype="DISTANCE")
    align_normal: BoolProperty(name="对齐法线", description="副本朝向表面法线", default=True)
    random_rotation: BoolProperty(name="随机旋转", description="绕法线随机旋转", default=True)
    tilt_max: FloatProperty(
        name="随机倾斜",
        description="偏离法线的最大随机倾斜",
        default=0.0,
        min=0.0,
        max=1.5707963,
        subtype="ANGLE",
    )
    limit_to_surface: BoolProperty(name="表面限制", description="笔刷超出表面的部分不散布", default=True)
    use_slope_limit: BoolProperty(name="坡度限制", default=False)
    slope_limit: FloatProperty(name="最大坡度", default=0.5235988, min=0.0, max=1.5707963, subtype="ANGLE")
    use_height_limit: BoolProperty(name="高度范围限制", default=False)
    height_min: FloatProperty(name="最小高度", default=0.0, subtype="DISTANCE")
    height_max: FloatProperty(name="最大高度", default=10.0, subtype="DISTANCE")
    use_mask: BoolProperty(name="密度蒙版", description="用图像（按 UV）控制密度", default=False)
    mask_image: PointerProperty(name="蒙版", type=bpy.types.Image)
    mask_invert: BoolProperty(name="反相蒙版", default=False)
    duplicate: EnumProperty(name="副本方式", items=_DUPLICATE, default="INSTANCE")
    ring_color: FloatVectorProperty(
        name="笔刷颜色", subtype="COLOR", size=4, default=(0.2, 0.7, 1.0, 0.9), min=0, max=1
    )
    ring_color_erase: FloatVectorProperty(
        name="擦除颜色", subtype="COLOR", size=4, default=(1.0, 0.25, 0.2, 0.9), min=0, max=1
    )
    show_help: BoolProperty(name="显示按键提示", default=True)


classes = (MRELAY_PG_place, MRELAY_PG_scatter)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_place = PointerProperty(type=MRELAY_PG_place)
    bpy.types.Scene.mrelay_scatter = PointerProperty(type=MRELAY_PG_scatter)
    bpy.types.Object.mrelay_place_axis = EnumProperty(name="上轴", items=_AXES, default="Z", update=_redraw)
    bpy.types.Object.mrelay_place_invert_axis = BoolProperty(name="反转上轴", default=False, update=_redraw)
    bpy.types.Object.mrelay_scatter_weight = FloatProperty(
        name="散布权重", description="多个散布源时此物体的相对概率", default=1.0, min=0.0, soft_max=10.0
    )


def unregister():
    for name in ("mrelay_place_axis", "mrelay_place_invert_axis", "mrelay_scatter_weight"):
        delattr(bpy.types.Object, name)
    del bpy.types.Scene.mrelay_scatter
    del bpy.types.Scene.mrelay_place
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
