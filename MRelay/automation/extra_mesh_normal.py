# SPDX-License-Identifier: GPL-3.0-only
"""Corner-aware shading, seam-preserving cleanup and edge-oriented wedge placement."""
import math
import bpy
import bmesh
from mathutils import Vector,Matrix
from mathutils.geometry import barycentric_transform
from mathutils.bvhtree import BVHTree
from . import extra_mesh as xm,mesh_trial,solids
from .hard_surface import require


def _sample(ctx,source,obj,limit):
    ref=source.evaluated_get(ctx.evaluated_depsgraph_get())
    mesh=ref.data
    mesh.calc_loop_triangles()
    points=[ref.matrix_world@v.co for v in mesh.vertices]
    triangles=[(tuple(t.vertices),tuple(t.loops)) for t in mesh.loop_triangles]
    require(triangles,'Source has no triangles')
    tree=BVHTree.FromPolygons(points,[t[0] for t in triangles],all_triangles=True)
    normals=[c.vector.copy() for c in mesh.corner_normals]
    transform=obj.matrix_world.to_3x3().transposed()@ref.matrix_world.to_3x3().inverted().transposed()
    def sample(f,v):
        # Query just inside this face to distinguish coincident corners across a sharp edge.
        p=obj.matrix_world@v.co.lerp(f.center,.0001)
        hit,_,idx,d=tree.find_nearest(p)
        require(idx is not None and (not limit or d<=limit),'Source surface beyond limit')
        verts,loops=triangles[idx]
        a,b,c=[points[j] for j in verts]
        return transform@barycentric_transform(hit,a,b,c,*(normals[j] for j in loops))
    return sample


def normal_regions(ctx,target,mode,faces=None,source=None,axis=(0,0,1),edge=None,
                   strength=1.,limit=0.,sharps='keep',angle=30.,closed=True):
    obj=xm._mesh(ctx,target)
    require(mode in ('clear','flat','average','straight','transfer'),'Invalid normal mode')
    require(sharps in ('keep','clear','boundary','angle','seam') and 0<=strength<=1 and
            0<=angle<=180 and 0<=limit<math.inf,'Invalid shading controls')
    ids=sorted(set(range(len(obj.data.polygons)) if faces is None else faces))
    require(ids and 0<=ids[0] and ids[-1]<len(obj.data.polygons),'Invalid faces')
    if mode=='transfer':
        require(source and source!=target,'Select another mesh')
        sample=_sample(ctx,xm._mesh(ctx,source),obj,limit)
    if mode=='straight':
        if edge is not None:
            require(0<=edge<len(obj.data.edges),'Invalid reference edge')
            a,b=obj.data.edges[edge].vertices
            axis=obj.data.vertices[a].co-obj.data.vertices[b].co
        axis=Vector(axis).normalized()
        require(axis.length>.99,'Zero direction')
    def apply(mesh):
        values=[n.vector.copy() for n in mesh.corner_normals]
        chosen=[mesh.polygons[i] for i in ids]
        marked=0
        if sharps!='keep':
            affected={mesh.loops[i].edge_index for f in chosen for i in f.loop_indices}
            sides={i:[] for i in affected}
            for f in mesh.polygons:
                for i in f.loop_indices:
                    j=mesh.loops[i].edge_index
                    if j in sides:sides[j].append(f)
            selected=set(ids)
            for j,fs in sides.items():
                e=mesh.edges[j]
                if sharps=='angle':
                    e.use_edge_sharp=len(fs)!=2 or fs[0].normal.angle(fs[1].normal)>=math.radians(angle)
                elif sharps=='boundary':
                    if sum(f.index in selected for f in fs)==1:e.use_edge_sharp=True
                else:e.use_edge_sharp=sharps=='seam' and e.use_seam
                marked+=int(e.use_edge_sharp)
        if mode=='clear' and len(chosen)==len(mesh.polygons) and strength==1:
            for name in ('custom_normal','.custom_normal'):
                attr=mesh.attributes.get(name)
                if attr is not None:mesh.attributes.remove(attr)
            require(not mesh.has_custom_normals,'Could not clear custom normals')
        else:
            if mode=='average':
                average=sum((f.area*f.normal for f in chosen),Vector()).normalized()
            for f in chosen:
                if mode!='clear':f.use_smooth=True
                for i in f.loop_indices:
                    old=values[i]
                    if mode=='transfer':v=sample(f,mesh.vertices[mesh.loops[i].vertex_index])
                    elif mode=='straight':v=old-old.dot(axis)*axis
                    elif mode=='flat':v=f.normal
                    elif mode=='average':v=average
                    else:v=Vector()
                    if mode=='clear':
                        require(strength==1.,'Clear requires full strength')
                        values[i]=v
                    else:
                        require(v.length>1e-8,'Ambiguous normal')
                        values[i]=old.lerp(v.normalized(),strength).normalized()
                        require(values[i].length>.99,'Opposed normals cancel')
            mesh.normals_split_custom_set(values)
        mesh.update()
        return dict(kind='normal_regions',mode=mode,faces=ids,marked=marked)
    return mesh_trial.edit_copy(ctx,obj,apply,closed,scope=[obj])


def cleanup_crossings(ctx,target,resolve_self=False,protect_seams=True,protect_sharp=True,
                      angle=.5,distance=0.,mark_seams=False,closed=True):
    obj=xm._mesh(ctx,target)
    require(0<=angle<=15 and 0<=distance<=1,'Invalid cleanup controls')
    def apply(bm):
        before=(len(bm.verts),len(bm.edges),len(bm.faces))
        if resolve_self:
            temp=bpy.data.objects.new('MRelay crossing check',obj.data)
            try:
                ctx.scene.collection.objects.link(temp)
                op=temp.modifiers.new('Self union','BOOLEAN')
                op.operation='UNION'
                op.operand_type='COLLECTION'
                op.solver='EXACT'
                op.use_self=True
                ctx.view_layer.update()
                evaluated=temp.evaluated_get(ctx.evaluated_depsgraph_get())
                bm.clear()
                bm.from_mesh(evaluated.data)
                require(bm.faces,'Self union empty')
            finally:
                bpy.data.objects.remove(temp,do_unlink=True)
        def protected(e):
            return (protect_seams and e.seam) or (protect_sharp and not e.smooth)
        if distance:
            free=[v for v in bm.verts if not any(protected(e) for e in v.link_edges)]
            if free:bmesh.ops.remove_doubles(bm,verts=free,dist=distance)
        bm.normal_update()
        edges=[e for e in bm.edges if e.is_contiguous and not protected(e)]
        delimit={'NORMAL','MATERIAL','UV'}
        if protect_seams:delimit.add('SEAM')
        if protect_sharp:delimit.add('SHARP')
        if edges and angle:
            bmesh.ops.dissolve_limit(bm,verts=[],edges=edges,delimit=delimit,
                                     angle_limit=math.radians(angle),use_dissolve_boundaries=False)
        if mark_seams:
            for e in bm.edges:
                if e.seam:e.smooth=False
        after=(len(bm.verts),len(bm.edges),len(bm.faces))
        return dict(kind='cleanup_crossings',before=before,after=after,seams=sum(e.seam for e in bm.edges))
    return mesh_trial.trial(ctx,obj,apply,closed,scope=[obj])


def _frame(obj,edge,face,width,flip,reverse,slide,depth):
    mesh=obj.data
    require(all(math.isfinite(x) for x in (width,slide,depth)),'Invalid alignment')
    require(0<=edge<len(mesh.edges),'Invalid edge')
    a,b=mesh.edges[edge].vertices
    supports=[f for f in mesh.polygons if a in f.vertices and b in f.vertices and
              edge in [mesh.loops[i].edge_index for i in f.loop_indices] and (face is None or f.index==face)]
    require(supports,'Pick a face adjacent to the edge')
    f=supports[0]
    p,q=[obj.matrix_world@mesh.vertices[i].co for i in (a,b)]
    x=(q-p).normalized()
    z=(obj.matrix_world.to_3x3().inverted().transposed()@f.normal).normalized()
    y=z.cross(x).normalized()
    center=(p+q)*.5
    if (obj.matrix_world@f.center-center).dot(y)<0:y.negate()
    if flip:y.negate()
    if reverse:x.negate()
    pos=center+y*(width*.5)+x*slide-z*depth
    # Keep a right-handed basis even when the placement side changes.
    y=z.cross(x).normalized()
    z=x.cross(y).normalized()
    return Matrix.Translation(pos)@Matrix((x,y,z)).transposed().to_4x4(),(p-q).length


def edge_wedge(ctx,target,edge,face=None,width=.25,height=.25,tip=.025,flip=False,
               reverse=False,slide=0.,depth=0.,mode='PLACE'):
    obj=xm._mesh(ctx,target)
    require(mode in ('PLACE','DIFFERENCE','UNION'),'Unknown wedge action')
    matrix,length=_frame(obj,edge,face,width,flip,reverse,slide,depth)
    result=xm.wedge(ctx,length,width,height,tip)
    if not result['passed']:return result
    tool=bpy.data.objects[result['operation']['object']]
    try:
        tool.matrix_world=matrix
        ctx.view_layer.update()
        if mode!='PLACE':return solids.boolean(ctx,obj,tool,mode)
        result['operation'].update(kind='edge_wedge',edge=edge)
        return result
    finally:
        if mode!='PLACE':xm._remove(tool)

_sessions=set()


class WedgeSession:
    def __init__(self,ctx,obj,edge,face,x,y,width,height,tip):
        require(not _sessions,'Wedge session active')
        self.obj,self.edge,self.face=obj,edge,face
        self.x,self.y=x,y
        self.width=width
        self.flip=self.reverse=False
        self.slide=self.depth=0.
        report=edge_wedge(ctx,obj.name,edge,face,width,height,tip)
        require(report['passed'],'Invalid wedge')
        self.tool=bpy.data.objects[report['operation']['object']]
        self.tool.display_type='WIRE'
        self.tool.show_in_front=True
        self.unit=self.tool.data.vertices[1].co.x*2/300
        _sessions.add(self)

    def close(self,keep=False):
        if self not in _sessions:return
        _sessions.remove(self)
        try:
            if keep:
                self.tool.display_type='TEXTURED'
                self.tool.show_in_front=False
            else:xm._remove(self.tool)
        except ReferenceError:pass

    def handle(self,event):
        if event.type in ('ESC','RIGHTMOUSE'):
            self.close()
            return {'CANCELLED'}
        if event.value=='PRESS':
            if event.type in ('LEFTMOUSE','RET','NUMPAD_ENTER'):
                self.close(True)
                return {'FINISHED'}
            if event.type=='F':self.flip=not self.flip
            if event.type=='R':self.reverse=not self.reverse
        if event.type=='MOUSEMOVE':
            self.slide=(event.mouse_x-self.x)*self.unit
            self.depth=(event.mouse_y-self.y)*self.unit
        self.tool.matrix_world=_frame(self.obj,self.edge,self.face,self.width,self.flip,
                                      self.reverse,self.slide,self.depth)[0]
        return {'RUNNING_MODAL'}


class MR_OT_edge_wedge(bpy.types.Operator):
    """Pick edge under pointer. Move X to slide, Y to sink. F flips side, R reverses slope"""
    bl_idname='mrelay.edge_wedge'
    bl_label='MRelay · 沿边放置楔体'
    bl_options={'REGISTER','UNDO'}
    width:bpy.props.FloatProperty(default=.25,min=.00001)
    height:bpy.props.FloatProperty(default=.25,min=.00001)
    tip:bpy.props.FloatProperty(default=.025,min=.000001)

    def invoke(self,ctx,event):
        from bpy_extras import view3d_utils as vu
        try:
            require(ctx.region_data and ctx.mode=='OBJECT','Use 3D viewport object mode')
            args=ctx.region,ctx.region_data,(event.mouse_region_x,event.mouse_region_y)
            ray=vu.region_2d_to_vector_3d(*args)
            origin=vu.region_2d_to_origin_3d(*args)
            ok,hit,_,face,obj,_=ctx.scene.ray_cast(ctx.evaluated_depsgraph_get(),origin,ray)
            require(ok and obj and obj.type=='MESH' and not obj.modifiers and face>=0,'Point at a static mesh')
            def distance(i):
                a,b=[obj.matrix_world@obj.data.vertices[j].co for j in obj.data.edges[i].vertices]
                d=b-a
                t=(hit-a).dot(d)/max(1e-12,d.length_squared)
                return (a+d*min(1,max(0,t))-hit).length_squared
            edge=min((obj.data.loops[i].edge_index for i in obj.data.polygons[face].loop_indices),key=distance)
            self.session=WedgeSession(ctx,obj,edge,face,event.mouse_x,event.mouse_y,self.width,self.height,self.tip)
            ctx.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def modal(self,ctx,event):
        try:return self.session.handle(event)
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def cancel(self,ctx):
        if getattr(self,'session',None):self.session.close()


def register():
    bpy.utils.register_class(MR_OT_edge_wedge)


def unregister():
    for s in tuple(_sessions):s.close()
    bpy.utils.unregister_class(MR_OT_edge_wedge)


TOOLS={fn.__name__:fn for fn in (edge_wedge,normal_regions,cleanup_crossings)}
