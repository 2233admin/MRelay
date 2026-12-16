# SPDX-License-Identifier: GPL-3.0-only
"""Generate a rounded cube by recursive Blender mesh refinement."""
import math
import bpy
from . import geometry_gate


def sphere_subdivision(ctx,subdivisions=4,shade_smooth=True,align_rotation=True,
                       unwrap='CROSS',radius=None):
    """Create in object mode. Radius defaults to the refined unit cube's corner radius."""
    if ctx.mode!='OBJECT' or type(subdivisions)!=int or subdivisions not in range(1,5):
        raise ValueError('物体模式下使用 1 至 4 级，5 级会超过 12000 三角形预算')
    if radius is not None and (not math.isfinite(radius) or radius<=0):
        raise ValueError('半径需为有限正数')
    if unwrap not in {'CROSS','NONE','CUBIC','CYLINDRICAL','SPHERICAL'}:
        raise ValueError('不支持的 UV 展开模式')
    saved=ctx.view_layer.objects.active
    selected=list(ctx.selected_objects)
    settings=ctx.tool_settings
    pivot=settings.transform_pivot_point
    select_mode=tuple(settings.mesh_select_mode)
    prop=settings.use_proportional_edit
    cursor=ctx.scene.cursor
    obj=None
    keep=False
    try:
        settings.transform_pivot_point='MEDIAN_POINT'
        settings.use_proportional_edit=False
        status=bpy.ops.mesh.primitive_cube_add(size=2.,enter_editmode=False,align='WORLD',
                                               location=cursor.location,calc_uvs=unwrap!='NONE')
        if 'FINISHED' not in status:
            raise RuntimeError('无法建立细分起点')
        obj=ctx.object
        obj.name='MRelay_RefinedSphere'
        rotation=cursor.matrix.to_3x3().to_quaternion() if align_rotation else None
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        for _ in range(subdivisions):
            bpy.ops.mesh.subdivide(number_cuts=1,smoothness=1.,quadcorner='STRAIGHT_CUT')
            if 'FINISHED' not in bpy.ops.transform.tosphere(value=1.):
                raise RuntimeError('球面投射失败')
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh=obj.data
        if len(mesh.polygons)!=6*4**subdivisions:
            raise RuntimeError('意外的网格分段')
        if radius is not None:
            for v in mesh.vertices:
                v.co=v.co.normalized()*radius
        if rotation is not None:
            obj.rotation_euler=rotation.to_euler()
        for f in mesh.polygons:
            f.use_smooth=shade_smooth
        if unwrap=='NONE':
            while mesh.uv_layers:
                mesh.uv_layers.remove(mesh.uv_layers[0])
        elif unwrap!='CROSS':
            _project(mesh,unwrap)
        mesh.update()
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,[obj],True)
        report['operation']=dict(kind='sphere_subdivision',object=obj.name,
                                 subdivisions=subdivisions,unwrap=unwrap,
                                 radius=sum(v.co.length for v in mesh.vertices)/len(mesh.vertices))
        keep=report['passed']
        return report
    finally:
        settings.transform_pivot_point=pivot
        settings.use_proportional_edit=prop
        if obj and obj.mode=='EDIT':
            bpy.ops.object.mode_set(mode='OBJECT')
        settings.mesh_select_mode=select_mode
        if not keep and obj:
            mesh=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
            for old in selected:
                old.select_set(True)
            ctx.view_layer.objects.active=saved


def _project(mesh,mode):
    layer=mesh.uv_layers.active or mesh.uv_layers.new()
    for f in mesh.polygons:
        axis=max(range(3),key=lambda k:abs(f.normal[k]))
        coords=[]
        for j in f.loop_indices:
            x=mesh.vertices[mesh.loops[j].vertex_index].co.normalized()
            if mode=='CUBIC':
                sign=1 if f.normal[axis]>0 else -1
                scale=abs(x[axis])
                u=(axis+.5+.5*x[(axis+1)%3]*sign/scale)/3
                v=((sign+1)/2+.5+.5*x[(axis+2)%3]/scale)/2
            else:
                u=math.atan2(x.y,x.x)/math.tau+.5 if math.hypot(x.x,x.y)>1e-5 else None
                v=(.5+math.asin(max(-1,min(1,x.z)))/math.pi) if mode=='SPHERICAL' else (1+x.z)/2
            coords.append([u,v])
        if mode!='CUBIC':
            us=[u for u,v in coords if u is not None]
            if max(us)-min(us)>.5:
                for p in coords:
                    if p[0] is not None and p[0]<.5:
                        p[0]+=1
            mean=sum(p[0] for p in coords if p[0] is not None)/len(us)
            for p in coords:
                if p[0] is None:
                    p[0]=mean
        for j,p in zip(f.loop_indices,coords):
            layer.data[j].uv=p


TOOLS={'sphere_subdivision':sphere_subdivision}
