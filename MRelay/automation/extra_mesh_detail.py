# SPDX-License-Identifier: GPL-3.0-only
"""Geometry fitted to existing objects, with explicit mesh transactions."""
import math
import bpy
import bmesh
from mathutils import Vector
from . import extra_mesh as xm, mesh_trial
from .hard_surface import require, patch


def mirror_axes(ctx,target,axes='X',pivot=None,bisect='',flip='',clip=True,merge=True,
                distance=.001,bisect_distance=.001,uv='',uv_offset=(0.,0.),
                mirror_offset=(0.,0.),udim=False,groups=True):
    """Create a live mirror, with independent UV reflection and tile translation."""
    obj=xm._mesh(ctx,target)
    require(obj.is_editable and obj.mode=='OBJECT','Editable object required')
    axes,bisect,flip,uv=(s.upper() for s in (axes,bisect,flip,uv))
    require(axes and set(flip)<=set(bisect)<=set(axes)<=set('XYZ') and set(uv)<=set('UV'),'Invalid axis mask')
    require(0<=distance<=1 and 0<=bisect_distance<=1,'Invalid threshold')
    for pair,limit in ((uv_offset,10000),(mirror_offset,1)):
        require(len(pair)==2 and all(abs(v)<=limit for v in pair),'Invalid UV transform')
    ref=ctx.view_layer.objects.get(pivot) if pivot else None
    require(not pivot or (ref is not None and ref!=obj),'Invalid mirror reference')
    mod=obj.modifiers.new('MRelay Mirror','MIRROR')
    try:
        mod.mirror_object=ref
        mod.use_axis,mod.use_bisect_axis,mod.use_bisect_flip_axis=[
            tuple(c in mask for c in 'XYZ') for mask in (axes,bisect,flip)]
        mod.use_clip=clip
        mod.use_mirror_merge=merge
        mod.merge_threshold=distance
        mod.bisect_threshold=bisect_distance
        mod.use_mirror_vertex_groups=groups
        mod.use_mirror_u,mod.use_mirror_v='U' in uv,'V' in uv
        mod.use_mirror_udim=udim
        mod.offset_u,mod.offset_v=uv_offset
        mod.mirror_offset_u,mod.mirror_offset_v=mirror_offset
        ctx.view_layer.update()
        obj['_mr_mirror']=mod.name
        return xm._done('mirror_axes',object=obj.name,modifier=mod.name,axes=axes)
    except Exception:
        obj.modifiers.remove(mod)
        raise


def _rims(region):
    adjacency={}
    cross=set()
    edges={e for f in region for e in f.edges}
    for e in edges:
        require(len(e.link_faces)<=2,'Nonmanifold wall')
        if sum(f in region for f in e.link_faces)==2:
            cross.add(e)
        else:
            for v in e.verts:adjacency.setdefault(v,[]).append(e.other_vert(v))
    require(adjacency and all(len(n)==2 for n in adjacency.values()),'Invalid wall rims')
    unseen=set(adjacency)
    rims=[]
    while unseen:
        v=min(unseen,key=lambda a:a.index)
        rim=[]
        while v in unseen:
            unseen.remove(v)
            rim.append(v)
            v=next((q for q in adjacency[v] if q in unseen),v)
        rims.append(rim)
    require(len(rims)==2 and len(rims[0])==len(rims[1])==len(region)>=6,'Select a single complete cylindrical wall row')
    side=set(rims[0])
    require(all(sum(v in side for v in e.verts)==1 for e in cross),'Twisted wall')
    return rims,cross


def thread_wall(ctx,target,faces,pitch,depth,left=False,steps=12,crest=.125,
                root=.125,taper=.5,phase=0.,smooth=True,closed=True):
    """Form a tapered inward ridge on a selected cylindrical bore in local units."""
    obj=xm._mesh(ctx,target)
    ids=sorted(set(faces))
    require(math.isfinite(pitch) and pitch>0 and depth>0 and math.isfinite(phase),'Invalid thread dimensions')
    require(type(steps) is int and 6<=steps<=64 and 0<=crest<1 and 0<=root<1-crest
            and 0<=taper<=4,'Invalid sampling or profile')
    def edit(bm):
        region=patch(bm,ids)
        require(all(len(f.verts)==4 for f in region),'Quad wall required')
        rims,cross=_rims(region)
        p,q=[sum((v.co for v in rim),Vector())/len(rim) for rim in rims]
        h=(q-p).length
        require(h>=pitch,'Bore shorter than one turn')
        axis=(q-p)/h
        u=rims[0][0].co-p
        radius=u.length
        require(0<depth<radius*.75,'Thread exceeds bore radius')
        eps=max(radius,h)*1e-5
        for center,rim in zip((p,q),rims):
            for v in rim:
                d=v.co-center
                require(abs(d.dot(axis))<eps and abs(d.length-radius)<eps,'Noncircular or nonplanar rim')
        require(all(abs(e.calc_length()-h)<eps for e in cross),'Skewed wall edges')
        require(all(f.normal.dot(f.calc_center_median()-p)<0 for f in region),'Select inward-facing bore faces')
        u.normalize()
        v=axis.cross(u)
        require(h/pitch<=200000/steps/len(ids),'Thread resolution too high')
        count=math.ceil(h/pitch*steps)
        require(count*len(ids)<=200000,'Thread resolution too high')
        before=len(bm.verts)
        bmesh.ops.subdivide_edges(bm,edges=list(cross),cuts=count-1,use_grid_fill=True)
        added=list(bm.verts)[before:]
        require(len(added)==len(ids)*(count-1),f'Unexpected wall subdivision {len(added)}/{len(bm.verts)} expected {len(ids)*(count-1)}')
        for a in added:
            d=a.co-p
            z=d.dot(axis)
            radial=d-z*axis
            turn=math.atan2(radial.dot(v),radial.dot(u))/math.tau
            fraction=(z/pitch+(turn if left else -turn)+phase)%1
            profile=max(0,min(1,(1-root-abs(2*fraction-1))/(1-crest-root)))
            fade=min(1,z/(pitch*taper),(h-z)/(pitch*taper)) if taper else 1
            a.co-=radial.normalized()*depth*profile*fade
            for f in a.link_faces:f.smooth=smooth
        return dict(kind='thread_wall',turns=h/pitch,radius=radius,steps=count,added=len(added),left=left)
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


def mesh_intersection(ctx,target,source,solver='EXACT',threshold=.000001,
                      seam=False,sharp=False,closed=True):
    """Imprint the evaluated cutter surface on a disposable copy without subtracting volume."""
    obj=xm._mesh(ctx,target)
    src=xm._mesh(ctx,source)
    require(obj!=src and ctx.mode=='OBJECT' and solver in ('EXACT','FLOAT') and
            0<threshold<=.01,'Invalid cut parameters')
    evaluated=src.evaluated_get(ctx.evaluated_depsgraph_get())
    transform=obj.matrix_world.inverted() @ evaluated.matrix_world
    def edit(candidate):
        previous=list(ctx.selected_objects)
        active=ctx.view_layer.objects.active
        select_mode=tuple(ctx.tool_settings.mesh_select_mode)
        holder=bpy.data.objects.new('MRelay intersection trial',candidate)
        try:
            ctx.scene.collection.objects.link(holder)
            for o in previous:o.select_set(False)
            holder.select_set(True)
            ctx.view_layer.objects.active=holder
            bpy.ops.object.mode_set(mode='EDIT')
            bm=bmesh.from_edit_mesh(candidate)
            layer=bm.faces.layers.int.new('_mr_cut_part')
            key=layer.name
            for f in bm.faces:f.select_set(False)
            for e in bm.edges:e.select_set(False)
            for v in bm.verts:v.select_set(False)
            verts={}
            for poly in evaluated.data.polygons:
                for i in poly.vertices:
                    if i not in verts:verts[i]=bm.verts.new(transform @ evaluated.data.vertices[i].co)
                f=bm.faces.new([verts[i] for i in poly.vertices])
                f[layer]=1
                f.select_set(True)
            bm.normal_update()
            bmesh.update_edit_mesh(candidate)
            result=bpy.ops.mesh.intersect(mode='SELECT_UNSELECT',separate_mode='CUT',
                                          solver=solver,threshold=threshold)
            require('FINISHED' in result,'No mesh intersection')
            bm=bmesh.from_edit_mesh(candidate)
            layer=bm.faces.layers.int.get(key)
            require(layer is not None,'Cutter identity lost')
            cutter=[f for f in bm.faces if f[layer]]
            require(cutter,'Cutter identity lost')
            bmesh.ops.delete(bm,geom=cutter,context='FACES')
            bm.faces.layers.int.remove(layer)
            cuts=[e for e in bm.edges if e.select]
            require(cuts and len(bm.faces)>len(obj.data.polygons),'No intersection edges')
            for e in cuts:
                if seam:e.seam=True
                if sharp:e.smooth=False
            bm.edges.index_update()
            indices=sorted(e.index for e in cuts)
            bmesh.update_edit_mesh(candidate)
            return dict(kind='mesh_intersection',source=src.name,edges=indices,solver=solver)
        finally:
            if holder.mode=='EDIT':bpy.ops.object.mode_set(mode='OBJECT')
            bpy.data.objects.remove(holder,do_unlink=True)
            ctx.tool_settings.mesh_select_mode=select_mode
            for o in previous:o.select_set(True)
            ctx.view_layer.objects.active=active
    return mesh_trial.edit_copy(ctx,obj,edit,closed,scope=[obj])


TOOLS={fn.__name__:fn for fn in (thread_wall,mesh_intersection,mirror_axes)}
