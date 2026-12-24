"""UV and viewport actions for static models and native annotation layers."""
import math
import bpy
from .mesh_trial import edit_copy

def result(kind, **values):
    return dict(passed=True, issues=[], geometry_checked=False, operation=dict(kind=kind, **values))

def mesh_object(ctx, name):
    obj = ctx.scene.objects.get(name)
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
        raise ValueError('Expected mesh in Object Mode')
    return obj

def checked_faces(mesh, faces):
    indices = set(range(len(mesh.polygons))) if faces is None else set(faces)
    if not indices or any(type(i) is not int or not 0 <= i < len(mesh.polygons) for i in indices):
        raise ValueError('Invalid face selection')
    return indices

def uv_island_align(ctx, target, faces=None, axis='U', anchor='MIN', value=None, respect_pins=True):
    """Translate connected UV islands containing seed faces without scaling or rotating."""
    obj = mesh_object(ctx, target)
    dim = ('U', 'V').index(axis.upper())
    anchor = anchor.upper()
    if anchor not in {'MIN','MAX','CENTER','DISTRIBUTE'} or value is not None and not math.isfinite(value):
        raise ValueError('Invalid UV anchor or value')

    def edit(mesh):
        seeds = checked_faces(mesh, faces)
        layer = mesh.uv_layers.active
        if not layer:
            raise ValueError('Active UV layer required')
        parent = list(range(len(mesh.polygons)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        edges = {}
        for face in mesh.polygons:
            corners = [(mesh.loops[i].vertex_index, *[round(c,6) for c in layer.data[i].uv])
                       for i in face.loop_indices]
            for a,b in zip(corners,corners[1:]+corners[:1]):
                neighbor = edges.setdefault(tuple(sorted((a,b))), face.index)
                parent[root(face.index)] = root(neighbor)
        groups = {root(i):[] for i in seeds}
        for face in mesh.polygons:
            r = root(face.index)
            if r in groups:
                groups[r].extend(face.loop_indices)
        bounds = []
        for loops in groups.values():
            coords = [layer.data[i].uv[dim] for i in loops]
            if not all(map(math.isfinite,coords)):
                raise ValueError('Invalid UV coordinate')
            lo, hi = min(coords), max(coords)
            bounds.append((lo,hi,loops))
        low, high = min(x[0] for x in bounds), max(x[1] for x in bounds)
        if anchor == 'DISTRIBUTE':
            if value is not None or len(bounds)<2:
                raise ValueError('Distribution needs two or more islands and no explicit anchor')
            bounds.sort()
            gap = (high-low-sum(b-a for a,b,_ in bounds))/(len(bounds)-1)
            if gap < -1e-6:
                raise ValueError('Insufficient space between outer bounds')
            pos = low
        def coord(a,b):
            return a if anchor=='MIN' else b if anchor=='MAX' else (a+b)*0.5
        offsets = []
        for a,b,loops in bounds:
            if anchor == 'DISTRIBUTE':
                offset = pos-a
                pos += b-a+gap
            else:
                offset = (coord(low,high) if value is None else value)-coord(a,b)
            if abs(offset)>1e-8:
                if respect_pins and len(layer.pin) and any(layer.pin[i].value for i in loops):
                    raise ValueError('Pinned island would move')
                for i in loops:
                    layer.data[i].uv[dim] += offset
            offsets.append(offset)
        mesh.update()
        return dict(kind='uv_island_align', islands=len(bounds), offsets=offsets, anchor=anchor, axis=axis)
    return edit_copy(ctx, obj, edit, closed=False, scope=[obj])

def annotation_stroke(ctx, points, layer='Review', frame=None, color=(1,0.2,0.05), thickness=3):
    """Add a native Blender scene annotation, using world coordinates."""
    points = [tuple(map(float,p)) for p in points]
    if len(points)<2 or any(len(p)!=3 or not all(map(math.isfinite,p)) for p in points):
        raise ValueError('Expected 3D points')
    if not layer or len(layer.encode())>63 or len(color)!=3 or not all(0<=x<=1 for x in color) or not 1<=thickness<=10:
        raise ValueError('Invalid annotation style')
    scene = ctx.scene
    frame = scene.frame_current if frame is None else int(frame)
    if not -1048574<=frame<=1048574:
        raise ValueError('Invalid frame')
    if scene.annotation is None:
        scene.annotation = bpy.data.annotations.new('MRelay')
    layers = scene.annotation.layers
    ink = layers.get(layer)
    if ink and ink.lock:
        raise ValueError('Annotation layer locked')
    if ink is None:
        ink = layers.new(layer, set_active=True)
        ink.color = color
        ink.thickness = thickness
    key = next((k for k in ink.frames if k.frame_number==frame), None)
    if key is None:
        key = ink.frames.new(frame)
    stroke = key.strokes.new()
    stroke.display_mode = '3DSPACE'
    stroke.points.add(count=len(points))
    for p,xyz in zip(stroke.points, points):
        p.co = xyz
    scene.annotation.update_tag()
    if ctx.screen:
        for area in ctx.screen.areas:
            area.tag_redraw()
    return result('annotation_stroke', layer=layer, frame=frame, points=len(points), strokes=len(key.strokes))

_saved = {}
def dual_matcap(ctx, first='basic_bright.exr', second='basic_dark.exr', restore=False):
    from .workspace_ops import viewport
    area,space = viewport(ctx)
    shade = space.shading
    ident = space.as_pointer()
    if restore:
        if ident not in _saved:
            raise ValueError('No prior shading saved for this viewport')
        mode,light,name = _saved.pop(ident)
        shade.type = 'SOLID'
        shade.light = light
        if light != 'FLAT':
            shade.studio_light = name
        shade.type = mode
    else:
        names = {s.name for s in ctx.preferences.studio_lights if s.type=='MATCAP'}
        if first==second or first not in names or second not in names:
            raise ValueError('Choose two distinct installed matcaps')
        mode = shade.type
        shade.type = 'SOLID'
        _saved.setdefault(ident, (mode,shade.light,shade.studio_light))
        switch = mode=='SOLID' and shade.light=='MATCAP' and shade.studio_light==first
        shade.light = 'MATCAP'
        shade.studio_light = second if switch else first
    area.tag_redraw()
    return result('dual_matcap', mode=shade.type, light=shade.light, name=shade.studio_light)

def face_material(obj, face):
    checked_faces(obj.data, [face])
    slot = obj.data.polygons[face].material_index
    if slot>=len(obj.material_slots) or not obj.material_slots[slot].material:
        raise ValueError('Source face has no material')
    return obj.material_slots[slot].material

def material_drop(ctx, target, source, face=0, faces=None):
    material = face_material(mesh_object(ctx, source), face)
    obj = mesh_object(ctx, target)
    slot = next((i for i,s in enumerate(obj.material_slots) if s.material==material), None)
    def edit(mesh):
        chosen = checked_faces(mesh,faces)
        index = slot
        if index is None:
            if not mesh.materials and len(chosen)<len(mesh.polygons):
                mesh.materials.append(None)
            index = len(mesh.materials)
            mesh.materials.append(material)
        for i in chosen:
            mesh.polygons[i].material_index = index
        mesh.update()
        return dict(kind='material_drop', material=material.name, faces=len(chosen), slot=index)
    return edit_copy(ctx,obj,edit,closed=False,scope=[obj])

def ray_face(ctx, origin, direction):
    hit,_,_,index,obj,_ = ctx.scene.ray_cast(ctx.evaluated_depsgraph_get(), origin, direction)
    if not hit or index<0 or obj.type!='MESH' or obj.modifiers:
        raise ValueError('Pick a visible unmodified mesh face')
    return obj.original,index

_active = []
class MR_OT_material_picker(bpy.types.Operator):
    """Pick a material from a face, then click a mesh to apply. Shift limits the drop to one face"""
    bl_idname = 'mrelay.material_picker'
    bl_label = 'MRelay Material Picker'
    bl_options = {'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.area and ctx.area.type=='VIEW_3D' and ctx.mode=='OBJECT' and ctx.region.type=='WINDOW')

    def invoke(self,ctx,event):
        self.source_hit = None
        self.window, self.area = ctx.window,ctx.area
        self.window.cursor_modal_set('EYEDROPPER')
        self.area.header_text_set('Click material source   |   Esc cancel')
        ctx.window_manager.modal_handler_add(self)
        _active.append(self)
        return {'RUNNING_MODAL'}

    def finish(self):
        if self in _active:
            _active.remove(self)
            self.window.cursor_modal_restore()
            self.area.header_text_set(None)

    def cancel(self,ctx):
        self.finish()

    def modal(self,ctx,event):
        if self not in _active or event.type in {'ESC','RIGHTMOUSE'}:
            self.finish()
            return {'CANCELLED'}
        if event.type!='LEFTMOUSE' or event.value!='PRESS':
            return {'PASS_THROUGH'} if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE','MIDDLEMOUSE'} else {'RUNNING_MODAL'}
        from bpy_extras import view3d_utils as vu
        args = ctx.region, ctx.region_data, (event.mouse_region_x,event.mouse_region_y)
        try:
            obj,face = ray_face(ctx,vu.region_2d_to_origin_3d(*args),vu.region_2d_to_vector_3d(*args))
            if self.source_hit is None:
                mat = face_material(obj,face)
                self.source_hit = obj.name, face
                self.area.header_text_set(f'{mat.name}   |   Click target   |   Shift single face   |   Esc cancel')
                return {'RUNNING_MODAL'}
            report = material_drop(ctx,obj.name,*self.source_hit,faces=[face] if event.shift else None)
            if not report['passed']:
                raise ValueError(str(report['issues']))
        except Exception as err:
            self.report({'WARNING'},str(err))
            return {'RUNNING_MODAL'}
        self.finish()
        return {'FINISHED'}

def register():
    bpy.utils.register_class(MR_OT_material_picker)

def unregister():
    for op in list(_active):
        op.finish()
    _saved.clear()
    bpy.utils.unregister_class(MR_OT_material_picker)

TOOLS = dict(uv_island_align=uv_island_align, annotation_stroke=annotation_stroke,
             dual_matcap=dual_matcap, material_drop=material_drop)
