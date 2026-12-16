# SPDX-License-Identifier: GPL-3.0-only
"""Directional manifold punching with a bounded preview and one target transaction."""
import math
import bmesh
import bpy
from mathutils import Vector
from .hard_surface import require
from . import mesh_trial, geometry_gate, suite


def choose(mesh,faces,vertices,edges):
    if faces:
        require(not vertices and not edges and min(faces)>=0 and max(faces)<len(mesh.polygons),'Invalid or mixed face selection')
        return sorted(set(faces))
    verts=set(vertices)
    if edges:
        require(min(edges)>=0 and max(edges)<len(mesh.edges),'Unknown edge')
    pairs={tuple(sorted(mesh.edges[i].vertices)) for i in edges}
    require(verts or pairs,'Select faces, vertices or edges')
    matches=[f.index for f in mesh.polygons if verts.issubset(f.vertices) and pairs.issubset(f.edge_keys)]
    require(len(matches)==1,'Partial selection must resolve to exactly one face')
    return matches


def _fold(points,dirs,t0,t1):
    # Twice projected triangle area is quadratic in travel. Include its interior minimum.
    p,q,r=points
    a,b,c=dirs
    x,y=q-p,r-p
    dx,dy=b-a,c-a
    normal=x.cross(y).normalized()
    c0=x.cross(y).dot(normal)
    c1=(dx.cross(y)+x.cross(dy)).dot(normal)
    c2=dx.cross(dy).dot(normal)
    probes=[t0,t1]
    if c2>0:
        probes.append(max(t0,min(t1,-c1/(2*c2))))
    return min(c0+t*(c1+t*c2) for t in probes)<=max(1e-15,c0*1e-7)


class Sweep:
    def __init__(self,ctx,obj,ref,faces,mode,edge,direction,margin):
        self.ids=faces
        mesh=ref.data
        selected=set(faces)
        self.margin=margin
        require(math.isfinite(margin) and margin>0,'Expected positive surface clearance')
        polys=[mesh.polygons[i] for i in faces]
        ids=sorted({j for f in polys for j in f.vertices})
        require(3<=len(ids)<=2900,'Invalid cutter size')
        idx={v:i for i,v in enumerate(ids)}
        self.points=[ref.matrix_world@mesh.vertices[i].co for i in ids]
        basis=ref.matrix_world.to_3x3().inverted().transposed()
        normal=(basis@sum((f.area*f.normal for f in polys),Vector())).normalized()
        require(normal.length>.99,'Average direction is undefined')
        self.normal=normal
        if mode=='vertex':
            self.dirs=[-(basis@mesh.vertices[i].normal).normalized() for i in ids]
        else:
            if mode=='average':
                d=-normal
            elif mode=='vector':
                require(direction is not None and len(direction)==3,'Expected direction vector')
                d=Vector(direction).normalized()
            elif mode in ('X','Y','Z'):
                d=ctx.scene.cursor.matrix.to_3x3().col['XYZ'.index(mode)].normalized()
            elif mode=='edge':
                require(isinstance(edge,int) and 0<=edge<len(mesh.edges),'Expected a source edge index')
                i,j=mesh.edges[edge].vertices
                d=(ref.matrix_world.to_3x3()@(mesh.vertices[j].co-mesh.vertices[i].co)).normalized()
            else:
                raise ValueError('Invalid direction mode')
            if mode!='vector' and d.dot(normal)>0:
                d=-d
            self.dirs=[d]*len(ids)
        require(all(d.dot(normal)<-1e-4 for d in self.dirs),'Grazing or outward sweep')
        self.tris=[]
        mesh.calc_loop_triangles()
        for t in mesh.loop_triangles:
            if t.polygon_index in selected:
                triangle=tuple(idx[i] for i in t.vertices)
                n=(basis@t.normal).normalized()
                require(all(self.dirs[j].dot(n)<-1e-4 for j in triangle),'Sweep folds across source faces')
                self.tris.append(triangle)
        self.n=len(ids)
        self.boundary=set()
        for f in polys:
            ring=[idx[v] for v in f.vertices]
            for a,b in zip(ring,ring[1:]+ring[:1]):
                if (b,a) in self.boundary:
                    self.boundary.remove((b,a))
                else:
                    require((a,b) not in self.boundary,'Conflicting winding')
                    self.boundary.add((a,b))
        require(self.boundary,'No selectable boundary')
        # Conservative far slab, including a positive clearance at the exit.
        far=min((obj.matrix_world@v.co).dot(normal) for v in obj.data.vertices)
        self.through=max((p.dot(normal)-far+margin)/(-d.dot(normal)) for p,d in zip(self.points,self.dirs))
        self.mode=mode

    def geometry(self,depth):
        require(math.isfinite(depth) and depth>0,'Invalid depth')
        n=self.n
        faces=[]
        for tri in self.tris:
            require(not _fold([self.points[i] for i in tri],[self.dirs[i] for i in tri],-self.margin,depth),
                    'Vertex sweep would collapse or invert a face. Reduce depth or switch directions.')
            faces.extend([tri,tuple(i+n for i in reversed(tri))])
        for a,b in sorted(self.boundary):
            faces.extend([(a,a+n,b+n),(a,b+n,b)])
        verts=[p+t*d for t in (-self.margin,depth) for p,d in zip(self.points,self.dirs)]
        return verts,faces


def _edge_key(e):
    return tuple(sorted(tuple(v.co) for v in e.verts))


def commit(ctx,obj,tool,cleanup,allow_self):
    mesh_trial.validate(obj,scaled=True)
    def edit(bm):
        original={_edge_key(e) for e in bm.edges}
        volume=abs(bm.calc_volume())
        temp=bpy.data.objects.new('MR_CutTransaction',obj.data)
        try:
            ctx.scene.collection.objects.link(temp)
            temp.matrix_world=obj.matrix_world
            mod=temp.modifiers.new('Cut','BOOLEAN')
            mod.solver='EXACT'
            mod.operation='DIFFERENCE'
            mod.object=tool
            mod.use_self=allow_self
            ctx.view_layer.update()
            evaluated=temp.evaluated_get(ctx.evaluated_depsgraph_get())
            bm.clear()
            bm.from_mesh(evaluated.data)
        finally:
            bpy.data.objects.remove(temp,do_unlink=True)
        bm.normal_update()
        before=len(bm.edges)
        if cleanup:
            edges=[e for e in bm.edges if _edge_key(e) not in original and
                   e.is_contiguous and e.smooth and not e.seam and
                   e.calc_face_angle()<1e-4 and len({p.material_index for p in e.link_faces})==1]
            if edges:
                bmesh.ops.dissolve_limit(bm,edges=edges,verts=[],angle_limit=.001,
                            use_dissolve_boundaries=False,delimit={'NORMAL','MATERIAL','SEAM','SHARP','UV'})
            bm.normal_update()
        after=abs(bm.calc_volume())
        require(volume-after>volume*1e-8,'Cut missed the object or removed no measurable volume')
        return dict(kind='punch_sweep',cleanup=cleanup,removed_edges=before-len(bm.edges),
                    removed_world_volume=(volume-after)*obj.matrix_world.to_3x3().determinant(),removed_volume=volume-after,allow_self=allow_self)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj],scaled=True)


def punch_sweep(ctx,target,faces=(),source=None,vertices=(),edges=(),depth=None,mode='average',
                edge=None,direction=None,margin=.0001,overshoot=0.,cleanup=True,allow_self=False,preview=False):
    from . import extra_mesh as xm
    obj=xm._mesh(ctx,target)
    ref=xm._mesh(ctx,source or target)
    mesh_trial.validate(obj,scaled=True)
    mesh_trial.validate(ref,scaled=True)
    ids=choose(ref.data,faces,vertices,edges)
    sweep=Sweep(ctx,obj,ref,ids,mode,edge,direction,margin)
    require(math.isfinite(overshoot) and overshoot>=0,'Invalid overshoot')
    require(depth is None or depth>0,'Invalid depth')
    distance=(sweep.through if depth is None else depth)+overshoot
    report=suite._make(ctx,'MR_Sweep',sweep.geometry(distance))
    if not report['passed']:
        return report
    tool=bpy.data.objects[report['operation']['object']]
    retain=False
    try:
        xm._reject_disjoint(obj,tool)
        if preview:
            tool.hide_render=True
            tool.display_type='WIRE'
            tool.show_in_front=True
            tool['_mr_sweep_cleanup']=bool(cleanup)
            tool['_mr_sweep_self']=bool(allow_self)
            xm.extra_mesh_delta._tag_preview(tool,obj)
            retain=True
        else:
            report=commit(ctx,obj,tool,cleanup,allow_self)
        report['operation'].update(kind='punch_sweep',target=target,faces=ids,depth=distance,mode=mode,
            through_depth=sweep.through,preview=preview,direction=tuple(sweep.dirs[0]))
        return report
    finally:
        if not retain:
            xm._remove(tool)
