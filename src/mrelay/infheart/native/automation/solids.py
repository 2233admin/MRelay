# SPDX-License-Identifier: GPL-3.0-only
"""Local operations using Blender mesh data, its dependency graph and BVH queries."""
import math
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import mesh_trial, geometry_gate


def _pair(ctx, target, source):
    mesh_trial.validate(target)
    if source is None or source == target or source.type!='MESH' or source.name not in ctx.view_layer.objects:
        raise ValueError('请选择不同的源网格和活动目标网格')
    for obj in (source,target):
        if abs(obj.matrix_world.to_3x3().determinant())<1e-12:
            raise ValueError('对象变换不可逆')


def boolean(ctx,target,source,mode='DIFFERENCE'):
    _pair(ctx,target,source)
    if mode not in {'DIFFERENCE','UNION','INTERSECT'}:
        raise ValueError('未知布尔操作')
    check=geometry_gate.inspect(ctx,[source],True)
    if not check['passed']:
        raise ValueError('布尔工具体未通过检查 '+geometry_gate.summary(check))
    def evaluate(bm):
        temp=bpy.data.objects.new('MRelay_boolean_trial',target.data)
        try:
            ctx.scene.collection.objects.link(temp)
            temp.matrix_world=target.matrix_world
            op=temp.modifiers.new('CSG','BOOLEAN')
            op.solver='EXACT'
            op.operation=mode
            op.object=source
            ctx.view_layer.update()
            result=temp.evaluated_get(ctx.evaluated_depsgraph_get())
            try:
                mesh=result.to_mesh()
                bm.clear()
                bm.from_mesh(mesh)
            finally:
                result.to_mesh_clear()
        finally:
            bpy.data.objects.remove(temp,do_unlink=True)
        return dict(kind='boolean',mode=mode,source=source.name)
    return mesh_trial.trial(ctx,target,evaluate,scope=[target])


def normals(ctx,target,source,limit=0.0):
    """Project each target vertex onto a source triangle in world coordinates."""
    _pair(ctx,target,source)
    if not math.isfinite(limit) or limit<0:
        raise ValueError('距离上限不能为负')
    ref=source.evaluated_get(ctx.evaluated_depsgraph_get())
    try:
        mesh=ref.to_mesh()
        mesh.calc_loop_triangles()
        verts=[ref.matrix_world @ v.co for v in mesh.vertices]
        triangles=[(tuple(t.vertices),tuple(t.loops)) for t in mesh.loop_triangles]
        corners=[c.vector.copy() for c in mesh.corner_normals]
        if not triangles:
            raise ValueError('源网格没有三角形')
        tree=BVHTree.FromPolygons(verts,[t[0] for t in triangles],all_triangles=True)
        matrix=target.matrix_world.to_3x3().transposed() @ ref.matrix_world.to_3x3().inverted().transposed()
    finally:
        ref.to_mesh_clear()


    def project(out):
        values=[]
        max_dist=0.
        for vert in out.vertices:
            p=target.matrix_world @ vert.co
            hit,_,index,distance=tree.find_nearest(p)
            if index is None or (limit and distance>limit):
                raise ValueError('找不到距离内的源表面')
            t=triangles[index]
            a,b,c=(verts[k] for k in t[0])
            u,v=b-a,c-a
            axis=u.cross(v)
            if axis.length_squared<1e-24:
                raise ValueError('源三角形退化')
            w1=(hit-a).cross(v).dot(axis)/axis.length_squared
            w2=u.cross(hit-a).dot(axis)/axis.length_squared
            n=Vector((0,0,0))
            for corner,w in zip(t[1],(1-w1-w2,w1,w2)):
                n+=corners[corner]*w
            if n.length<1e-8:
                raise ValueError('源法线相互抵消')
            values.append((matrix@n).normalized())
            max_dist=max(max_dist,distance)
        for poly in out.polygons:
            poly.use_smooth=True
        out.normals_split_custom_set_from_vertices(values)
        out.update()
        return dict(kind='normal_projection',source=source.name,max_distance=max_dist,
                    vertices=len(values))
    return mesh_trial.edit_copy(ctx,target,project)


def quad_sphere(ctx,steps=8,radius=1.0):
    if ctx.mode!='OBJECT' or type(steps)!=int or not 1<=steps<=31 or not math.isfinite(radius) or radius<=0:
        raise ValueError('请在物体模式使用 1 到 31 的整数细分和正半径')
    # The six grids share integer lattice keys on every seam.
    positions={}
    faces=[]
    for axis in range(3):
        for side in (0,steps):
            def point(i,j):
                key=[0,0,0]
                key[axis],key[(axis+1)%3],key[(axis+2)%3]=side,i,j
                return positions.setdefault(tuple(key),len(positions))
            for i in range(steps):
                for j in range(steps):
                    face=[point(i,j),point(i+1,j),point(i+1,j+1),point(i,j+1)]
                    faces.append(face if side else face[::-1])
    coords=[Vector(tuple(2*x-steps for x in k)).normalized()*radius for k in positions]
    mesh=bpy.data.meshes.new('MRelay_QuadSphere')
    obj=None
    keep=False
    try:
        mesh.from_pydata(coords,[],faces)
        for f in mesh.polygons:
            f.use_smooth=True
        mesh.update()
        obj=bpy.data.objects.new('MRelay_QuadSphere',mesh)
        obj.location=ctx.scene.cursor.location
        ctx.collection.objects.link(obj)
        ctx.view_layer.update()
        r=geometry_gate.inspect(ctx,[obj],True)
        keep=r['passed']
        r['operation']=dict(kind='quad_sphere',object=obj.name,steps=steps,radius=radius)
        return r
    finally:
        if not keep:
            if obj is not None:
                bpy.data.objects.remove(obj,do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)


class PairTool:
    bl_options={'REGISTER','UNDO'}

    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self,ctx):
        try:
            args={k:getattr(self,k) for k in type(self).__annotations__}
            if self.operation is quad_sphere:
                r=quad_sphere(ctx,**args)
            else:
                targets=list(ctx.selected_objects)
                if len(targets)!=2 or ctx.object not in targets:
                    raise ValueError('请先选源网格，最后选目标网格')
                targets.remove(ctx.object)
                r=self.operation(ctx,ctx.object,targets[0],**args)
        except (RuntimeError,ValueError) as err:
            self.report({'WARNING'},str(err))
            return {'CANCELLED'}
        self.report({'INFO'} if r['passed'] else {'WARNING'},geometry_gate.summary(r))
        return {'FINISHED'} if r['passed'] else {'CANCELLED'}


class MR_OT_csg(PairTool,bpy.types.Operator):
    bl_idname='mrelay.csg'
    bl_label='MRelay · 布尔运算（保留工具体）'
    operation=staticmethod(boolean)
    mode: bpy.props.EnumProperty(name='运算',items=[('DIFFERENCE','差集',''),('UNION','并集',''),('INTERSECT','交集','')])


class MR_OT_normals(PairTool,bpy.types.Operator):
    bl_idname='mrelay.project_normals'
    bl_label='MRelay · 投射顶点法线'
    operation=staticmethod(normals)
    limit: bpy.props.FloatProperty(name='最大距离（0 不限）',min=0)


class MR_OT_sphere(PairTool,bpy.types.Operator):
    bl_idname='mrelay.quad_sphere'
    bl_label='MRelay · 四边球'
    operation=staticmethod(quad_sphere)
    steps: bpy.props.IntProperty(name='每边分段',min=1,max=31,default=8)
    radius: bpy.props.FloatProperty(name='半径',min=.00001,default=1)


classes=(MR_OT_csg,MR_OT_normals,MR_OT_sphere)
