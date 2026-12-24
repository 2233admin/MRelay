# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable camera rigs, camera cuts and local still previews for Blender."""

from math import atan, pi, radians, sin, cos, hypot
from pathlib import Path
from tempfile import mkdtemp

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Vector


MODES = {'static': '定机', 'orbit': '环绕', 'dolly': '推拉', 'truck': '横移'}


class MR_PG_shots(bpy.types.PropertyGroup):
    lens: FloatProperty(name="焦距 (mm)", default=50, min=5, max=1200)
    frames: IntProperty(name="时长（帧）", default=96, min=2, max=100000)
    azimuth: FloatProperty(name="水平角", subtype='ANGLE', default=radians(30))
    elevation: FloatProperty(name="俯角", subtype='ANGLE', default=radians(12),
                             min=radians(-89), max=radians(89))
    arc: FloatProperty(name="环绕角度", subtype='ANGLE', default=radians(100),
                       min=-4*pi, max=4*pi)
    margin: FloatProperty(name="留白", subtype='PERCENTAGE', default=12, min=0, max=80)
    travel: FloatProperty(name="推拉 / 横移幅度", subtype='PERCENTAGE', default=40, min=1, max=200)
    reverse: BoolProperty(name="拉远 / 向左", default=False)
    fit_mesh: BoolProperty(name="按网格紧凑构图",default=False,
                          description="环绕时按静态网格顶点计算整圈留白，动态变形请关闭")
    focus: BoolProperty(name="对焦主体中心", default=True)
    fstop: FloatProperty(name="光圈 f/", min=0.1, max=128, default=5.6)
    last_preview: StringProperty(name="最近预览", subtype='FILE_PATH', options={'SKIP_SAVE'})


def _bounds(ctx):
    deps = ctx.evaluated_depsgraph_get()
    points = []
    for obj in ctx.selected_objects:
        if obj.type in {'EMPTY', 'LIGHT', 'CAMERA', 'SPEAKER', 'ARMATURE'}:
            continue
        evaluated = obj.evaluated_get(deps)
        if all(tuple(v) == (-1, -1, -1) for v in evaluated.bound_box):
            continue
        points.extend(evaluated.matrix_world @ Vector(v) for v in evaluated.bound_box)
    if not points:
        raise ValueError("请先选择有几何边界的主体")
    center = Vector([(min(c) + max(c)) / 2 for c in zip(*points)])
    radius = max((p - center).length for p in points)
    if radius < 1e-6:
        raise ValueError("选中主体的尺寸过小")
    return center, radius


def _animate(obj, prop, axis, start, end, a, b):
    value = getattr(obj, prop)
    for frame, number in ((start, a), (end, b)):
        value[axis] = number
        obj.keyframe_insert(data_path=prop, index=axis, frame=frame)
    value[axis] = a


def orbit_clearance(ctx,center,frame,opts,limit=250000):
    """Bound the entire orbit analytically. Skip dense or non-mesh selections."""
    graph=ctx.evaluated_depsgraph_get()
    slope_x,slope_y=[abs(v/frame.z)*(1-opts.margin/100) for v in (frame.x,frame.y)]
    c,s=cos(opts.elevation),sin(opts.elevation)
    horizontal=hypot(c,1/slope_x)
    top,bottom=abs(c-s/slope_y),abs(c+s/slope_y)
    distance=0.
    for obj in ctx.selected_objects:
        if obj.type!='MESH' or obj.is_instancer:return None
        evaluated=obj.evaluated_get(graph)
        vertices=evaluated.data.vertices
        limit-=len(vertices)
        if limit<0 or not vertices:return None
        matrix=evaluated.matrix_world
        for v in vertices:
            x,y,z=matrix@v.co-center
            r=hypot(x,y)
            # Maximize camera depth plus signed screen extent over all azimuths.
            distance=max(distance,r*horizontal+z*s,
                         r*top+z*(s+c/slope_y),r*bottom+z*(s-c/slope_y))
    return distance*1.002


def create_shot(ctx, mode):
    """Frame the evaluated selection and return an editable camera. No render or cut."""
    if mode not in MODES:
        raise ValueError("未知运镜模式")
    scene = ctx.scene
    if scene.library:
        raise ValueError("请在本地可编辑场景中创建镜头")
    opts = scene.mrelay_shots
    start = scene.frame_current
    end = start + opts.frames - 1
    if end > 1048574:
        raise ValueError("镜头结束帧超出 Blender 范围")
    center, radius = _bounds(ctx)
    title = f"{MODES[mode]} · {start:04d}"
    data = bpy.data.cameras.new(title)
    data.lens = opts.lens
    frame = data.view_frame(scene=scene)[0]
    half_slope = min(abs(frame.x), abs(frame.y)) / abs(frame.z)
    clearance = radius / sin(atan(half_slope * (1 - opts.margin / 100)))
    if mode=='orbit' and opts.fit_mesh:
        clearance=orbit_clearance(ctx,center,frame,opts) or clearance
    travel = opts.travel / 100
    distance = clearance * (1 + travel if mode == 'truck' else 1)
    data.clip_start = max(0.00001, min(radius * 0.01, (distance - radius) / 2))
    data.clip_end = max(100, distance * (1 + travel) + radius * 3)
    pivot = bpy.data.objects.new("构图中心 · " + title, None)
    pivot.empty_display_type = 'PLAIN_AXES'
    pivot.empty_display_size = radius * 0.15
    pivot.location = center
    pivot.rotation_euler = (-opts.elevation, 0, opts.azimuth)
    scene.collection.objects.link(pivot)
    cam = bpy.data.objects.new(title, data)
    scene.collection.objects.link(cam)
    cam.parent = pivot
    cam.location = (0, -distance, 0)
    cam.rotation_euler = (pi / 2, 0, 0)
    data.dof.focus_object = pivot
    data.dof.use_dof = opts.focus
    data.dof.aperture_fstop = opts.fstop
    cam["mrelay_shot"] = mode
    cam["mrelay_start"], cam["mrelay_end"] = start, end
    if mode == 'orbit':
        _animate(pivot, 'rotation_euler', 2, start, end, opts.azimuth, opts.azimuth + opts.arc)
    elif mode == 'dolly':
        near, far = -distance, -distance * (1 + travel)
        _animate(cam, 'location', 1, start, end, *((near, far) if opts.reverse else (far, near)))
    elif mode == 'truck':
        delta = radius * travel * (-1 if opts.reverse else 1)
        _animate(cam, 'location', 0, start, end, -delta, delta)
    scene.camera = cam
    ctx.view_layer.update()
    return cam


def cut(scene, camera):
    """Bind a timeline cut without replacing any existing camera marker."""
    if camera is None or camera.type != 'CAMERA' or camera.name not in scene.objects:
        raise ValueError("请先选择当前场景中的相机")
    for marker in scene.timeline_markers:
        if marker.frame == scene.frame_current and marker.camera:
            if marker.camera == camera:
                return marker
            raise ValueError("该帧已有其他切镜，请移动时间线或先移除旧标记")
    marker = scene.timeline_markers.new(camera.name, frame=scene.frame_current)
    marker.camera = camera
    return marker


def preview(ctx):
    """Render one still to a new project folder, isolating all render settings."""
    scene = ctx.scene
    if not scene.camera:
        raise ValueError("当前场景没有活动相机")
    from .. import project
    folder = project(ctx.window_manager.mrelay) / "shots"
    folder.mkdir(parents=True, exist_ok=True)
    temp = scene.copy()
    try:
        for marker in list(temp.timeline_markers):
            temp.timeline_markers.remove(marker)
        temp.camera = scene.camera
        render = temp.render
        render.use_compositing = render.use_sequencer = False
        render.use_border = False
        render.use_multiview = False
        render.image_settings.file_format = 'PNG'
        render.image_settings.color_mode = 'RGB'
        render.image_settings.color_depth = '8'
        render.resolution_percentage = min(render.resolution_percentage,
            max(1, int(100 * 1280 / max(render.resolution_x, render.resolution_y))))
        if render.engine == 'CYCLES':
            temp.cycles.samples = min(temp.cycles.samples, 16)
        if 'FINISHED' not in bpy.ops.render.render(scene=temp.name, write_still=False):
            raise RuntimeError("渲染已取消")
        take = Path(mkdtemp(prefix=f"{scene.frame_current:04d}-", dir=folder))
        path = take / (bpy.path.clean_name(scene.camera.name) + ".png")
        bpy.data.images["Render Result"].save_render(str(path), scene=temp)
        scene.mrelay_shots.last_preview = str(path)
        return path
    finally:
        bpy.data.scenes.remove(temp)


def _view(ctx, cam):
    if not cam:
        raise ValueError("请选择相机")
    ctx.scene.camera = cam
    if ctx.area and ctx.area.type == 'VIEW_3D':
        if ctx.space_data.use_local_camera:
            ctx.space_data.camera = cam
        ctx.space_data.region_3d.view_perspective = 'CAMERA'


class MR_OT_shots(bpy.types.Operator):
    bl_idname = "mrelay.shot"
    bl_label = "镜头制作"
    bl_options = {'UNDO'}
    action: StringProperty(options={'HIDDEN'})
    target: StringProperty(options={'HIDDEN'})

    def execute(self, ctx):
        try:
            scene, cmd = ctx.scene, self.action
            if cmd in MODES:
                _view(ctx, create_shot(ctx, cmd))
            elif cmd == 'switch':
                _view(ctx, scene.objects[self.target])
            elif cmd == 'cut':
                cut(scene, scene.camera)
            elif cmd == 'range':
                cam = scene.camera
                start, end = cam["mrelay_start"], cam["mrelay_end"]
                scene.use_preview_range = True
                scene.frame_preview_start, scene.frame_preview_end = start, end
                scene.frame_set(start)
                _view(ctx, cam)
            elif cmd == 'preview':
                self.report({'INFO'}, str(preview(ctx)))
            elif cmd == 'open':
                return bpy.ops.wm.path_open(filepath=str(Path(scene.mrelay_shots.last_preview).parent))
            elif cmd == 'jump':
                scene.frame_set(int(self.target))
                _view(ctx, scene.camera)
            else:
                raise ValueError("未知镜头操作")
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def _button(layout, action, text, target=""):
    op = layout.operator("mrelay.shot", text=text)
    op.action, op.target = action, target


class MR_PT_shots(bpy.types.Panel):
    bl_order=0
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "MRelay"
    bl_label = "镜头制作"

    def draw(self, ctx):
        ui, scene = self.layout, ctx.scene
        cfg = scene.mrelay_shots
        box = ui.box()
        box.label(text="选中主体，从当前帧开始")
        narrow = ctx.region.width < 320 * ctx.preferences.system.ui_scale
        for first, second in (('lens','frames'), ('azimuth','elevation'), ('margin','arc')):
            row = box.row(align=True)
            row.prop(cfg, first)
            (box if narrow else row).prop(cfg, second)
        box.prop(cfg, "travel")
        box.prop(cfg, "reverse")
        row = box.row(align=True)
        row.prop(cfg, "focus")
        box.prop(cfg,"fit_mesh")
        (box if narrow else row).prop(cfg, "fstop")
        row = box.row(align=True)
        for mode, label in MODES.items():
            _button(row, mode, label)
        for cam in scene.objects:
            if cam.type == 'CAMERA':
                title = ("当前 · " if scene.camera == cam else "") + cam.name
                if "mrelay_start" in cam:
                    title += f"   {cam['mrelay_start']}–{cam['mrelay_end']}"
                _button(ui, "switch", title, cam.name)
        if scene.camera:
            cam = scene.camera
            box = ui.box()
            box.prop(cam.data, "ortho_scale" if cam.data.type == 'ORTHO' else "lens")
            box.prop(cam.data.dof, "use_dof", text="景深")
            if cam.data.dof.use_dof:
                box.prop(cam.data.dof, "focus_object", text="焦点")
                if not cam.data.dof.focus_object:
                    box.prop(cam.data.dof, "focus_distance")
                box.prop(cam.data.dof, "aperture_fstop", text="光圈 f/")
            if "mrelay_start" in cam:
                _button(box, "range", "设置本镜头预览区间")
            _button(box, "cut", "在当前帧绑定切镜")
            for mark in sorted(scene.timeline_markers, key=lambda m:m.frame):
                if mark.camera:
                    _button(box, "jump", f"{mark.frame}  →  {mark.camera.name}", str(mark.frame))
            _button(ui, "preview", "渲染当前帧 · 新建 PNG")
        if cfg.last_preview:
            _button(ui, "open", "打开最近预览目录")


classes = (MR_PG_shots, MR_OT_shots, MR_PT_shots)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_shots = bpy.props.PointerProperty(type=MR_PG_shots)


def unregister():
    del bpy.types.Scene.mrelay_shots
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
