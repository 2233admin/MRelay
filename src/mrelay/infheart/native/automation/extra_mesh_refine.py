# SPDX-License-Identifier: GPL-3.0-only
"""Scoped mesh refinements with staged validation."""
import bpy
import bmesh
import math
import json
from mathutils import Vector,Matrix
from . import extra_mesh as xm,hard_surface as hs,mesh_trial,workflows,geometry_gate,solids
from .hard_surface import require


def frame_stashes(ctx,targets,names,source=None,action='copy',prefix='',world=True):
    """Copy snapshots preserving world placement, or prune a validated batch of named entries."""
    objs=[xm._mesh(ctx,n) for n in targets]
    require(objs and len(objs)==len(set(objs)) and names and len(names)==len(set(names)),'Invalid batch')
    require(action in ('copy','drop'),'Invalid action')
    src=xm._mesh(ctx,source) if action=='copy' else None
    batch=[]
    for obj in objs:
        require(obj.is_editable and obj.mode=='OBJECT','Editable objects required')
        for n in names:
            key=hs.PREFIX+n
            ref=src or obj
            require(n in hs.snapshots(ref),'Missing snapshot')
            dest=hs.PREFIX+prefix+n if src else key
            require(len(dest.encode())<=62 and (not src or dest not in obj),'Name conflict')
            batch.append((obj,dest,ref[key]))
    if src:
        made=[]
        try:
            for obj,key,data in batch:
                cp=data.copy()
                cp.use_fake_user=False
                made.append((obj,key,cp))
                if world:
                    transform=obj.matrix_world.inverted()@src.matrix_world
                    cp.transform(transform)
                    if transform.is_negative:cp.flip_normals()
                obj[key]=cp
        except Exception:
            for obj,key,cp in made:
                if obj.get(key)==cp:del obj[key]
                if not cp.users:bpy.data.meshes.remove(cp)
            raise
    else:
        for obj,key,_ in batch:del obj[key]
        for data in set(d for _,_,d in batch):
            if not data.users:bpy.data.meshes.remove(data)
    return xm._done('frame_stashes',action_name=action,count=len(batch))


def independent_mesh(ctx,target,images=False):
    """Detach mesh, material slots and optionally image textures, with deduplication."""
    obj=xm._mesh(ctx,target)
    require(obj.is_editable and obj.mode=='OBJECT' and not obj.data.shape_keys,'Use an editable mesh')
    previous=obj.data
    cp=previous.copy()
    materials={}
    textures={}
    try:
        for i,slot in enumerate(obj.material_slots):
            mat=slot.material
            require(slot.link=='DATA','Use data material slots')
            if not mat:continue
            if mat not in materials:
                fresh=mat.copy()
                materials[mat]=fresh
                if images and fresh.node_tree:
                    for node in fresh.node_tree.nodes:
                        if node.type=='TEX_IMAGE' and node.image:
                            image=node.image
                            if image not in textures:textures[image]=image.copy()
                            node.image=textures[image]
            cp.materials[i]=materials[mat]
        obj.data=cp
    except Exception:
        bpy.data.meshes.remove(cp)
        for data in materials.values():bpy.data.materials.remove(data)
        for image in textures.values():bpy.data.images.remove(image)
        raise
    if not previous.users:obj[mesh_trial.STASH]=previous
    return xm._done('independent_mesh',materials=len(materials),images=len(textures))


def edit_counts(ctx,target,domain='faces',count=4,compare='equal',action='replace'):
    """Edit-mode face side count or vertex valence selection, respecting hidden geometry."""
    obj=xm._mesh(ctx,target)
    require(obj.mode=='EDIT' and domain in ('faces','vertices') and count>=0,'Use a mesh in Edit Mode')
    require(compare in ('equal','less','greater') and action in ('replace','add','subtract'),'Invalid mode')
    bm=bmesh.from_edit_mesh(obj.data)
    is_face=domain=='faces'
    ctx.tool_settings.mesh_select_mode=(not is_face,False,is_face)
    bm.select_mode={'FACE' if is_face else 'VERT'}
    items=bm.faces if is_face else bm.verts
    items.index_update()
    if action=='replace':
        for v in bm.verts:
            if not v.hide:v.select_set(False)
    for item in items:
        if item.hide:continue
        size=len(item.verts if is_face else item.link_edges)
        if {'equal':size==count,'less':size<count,'greater':size>count}[compare]:
            item.select_set(action!='subtract')
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
    return xm._done('edit_counts',indices=[v.index for v in items if v.select and not v.hide])


def chain_profile(ctx,target,edges,mode='fair',radii=None,iterations=2,strength=.5,
                  power=1.,cubic=False,pins=(),closed=True):
    """Per-loop radii, weighted spacing, endpoint constraints and Taubin fairing."""
    obj=xm._mesh(ctx,target)
    require(mode in ('fair','circle','space','relax') and 0<strength<=1 and 1<=iterations<=100
            and .1<=power<=5,'Invalid parameters')
    def edit(bm):
        bm.verts.ensure_lookup_table()
        require(edges and min(edges)>=0 and max(edges)<len(bm.edges),'Invalid edges')
        paths=list(workflows._paths([tuple(v.index for v in bm.edges[i].verts) for i in edges]))
        if radii is not None:
            require(mode=='circle' and len(radii)==len(paths) and all(0<r<1e6 for r in radii),'Radius mismatch')
        fixed=set(pins)|{i for p in paths if p[0]!=p[-1] for i in (p[0],p[-1])}
        for index,path in enumerate(paths):
            loop=path[0]==path[-1]
            ids=path[:-1] if loop else path
            original=[bm.verts[i].co.copy() for i in ids]
            coords=original
            if mode=='circle':
                require(loop,'Circle requires closed loops')
                coords=workflows._circle(coords,None if radii is None else radii[index],True,True)
            elif mode=='space':
                dense=workflows._space(coords,loop,cubic)
                if power==1:coords=dense
                else:
                    require(not loop,'Power spacing requires an open chain')
                    coords=[]
                    m=len(ids)-1
                    for k in range(m+1):
                        t=m*(k/m)**power
                        j=min(int(t),m-1)
                        coords.append(dense[j].lerp(dense[j+1],t-j))
            else:
                for _ in range(iterations):
                    for weight in ((.5,-.53) if mode=='fair' else (.5,)):
                        coords=[p if i in fixed else p.lerp((coords[j-1]+coords[(j+1)%len(ids)])*.5,weight)
                                for j,(i,p) in enumerate(zip(ids,coords))]
            for i,p,q in zip(ids,original,coords):
                if i not in fixed:bm.verts[i].co=p.lerp(q,strength)
        return dict(kind='chain_profile',chains=len(paths),mode=mode)
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


def corner_batch(ctx,target,indices,mode='rotate',clockwise=False,bias=0.,corner=0,sharp=True,seam=True):
    obj=xm._mesh(ctx,target)
    require(indices and mode in ('rotate','quad') and 0<=bias<.85 and 0<=corner<3,'Invalid corner batch')
    def edit(bm):
        items=bm.edges if mode=='rotate' else bm.faces
        require(min(indices)>=0 and max(indices)<len(items),'Invalid selection')
        chosen=[items[i] for i in indices]
        require(len(set(chosen))==len(chosen),'Duplicate selection')
        marked=[]
        if mode=='rotate':
            for item in chosen:
                require(item.is_valid and item.is_contiguous,'Invalid edge')
                new=bmesh.ops.rotate_edges(bm,edges=[item],use_ccw=not clockwise)['edges']
                require(new,'Rotation failed')
                marked.extend(new)
        else:
            require(all(len(f.verts)==3 for f in chosen),'Triangles required')
            # Capture all original loops before splitting any shared edge.
            plans=[]
            edges={}
            adjacent=set()
            for face in chosen:
                verts=list(face.verts)
                center=face.calc_center_median().lerp(verts[corner].co,bias)
                border=[bm.edges.get((a,b)) for a,b in zip(verts,verts[1:]+verts[:1])]
                plans.append((face,center,border))
                for e in border:
                    require(e.is_contiguous,'Inconsistent triangle winding')
                    edges[e]=e.verts[0]
                    adjacent.update(f for f in e.link_faces if len(f.verts)==3)
            adjacent.difference_update(chosen)
            halves={e:bmesh.utils.edge_split(e,v,.5)[1] for e,v in edges.items()}
            if adjacent:
                bmesh.ops.triangulate(bm,faces=list(adjacent))
            for item,center,border in plans:
                mids=[halves[e] for e in border]
                new,loop=bmesh.utils.face_split(item,mids[0],mids[1])
                _,hub=bmesh.utils.edge_split(loop.edge,mids[0],.5)
                hub.co=center
                bmesh.utils.face_split(next(f for f in (item,new) if mids[2] in f.verts),hub,mids[2])
                require(len(hub.link_faces)==3 and all(len(f.verts)==4 for f in hub.link_faces),'Invalid quad corner')
                marked.extend(hub.link_edges)
        for e in marked:e.smooth=not sharp;e.seam=seam
        bm.edges.index_update()
        return dict(kind='corner_batch',edges=[e.index for e in marked])
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def collection_csg(ctx,target,collection,action='live',mode='DIFFERENCE',instance=False):
    obj=xm._mesh(ctx,target)
    col=bpy.data.collections.get(collection)
    require(col and col.objects and not col.children and obj not in col.objects.values(),'Flat cutter collection required')
    require(mode in ('DIFFERENCE','UNION','INTERSECT') and action in ('live','apply','duplicate'),'Invalid action')
    require(all(o.type=='MESH' and not o.constraints and not o.modifiers and not o.parent for o in col.objects),'Static cutters required')
    mod=None
    result=obj
    copies=[]
    duplicate=None
    keep=False
    try:
        if action=='live':
            mod=obj.modifiers.new('MRelay collection','BOOLEAN')
            mod.operand_type='COLLECTION'
            mod.solver='EXACT'
            mod.operation=mode
            mod.collection=col
        else:
            require(len(obj.modifiers)==1 and obj.modifiers[0].type=='BOOLEAN'
                    and obj.modifiers[0].collection==col and obj.modifiers[0].show_viewport,'Expected collection boolean')
            if action=='apply':
                graph=ctx.evaluated_depsgraph_get()
                mesh=bpy.data.meshes.new_from_object(obj.evaluated_get(graph),preserve_all_data_layers=True,depsgraph=graph)
                result=bpy.data.objects.new(obj.name+' Applied',mesh)
                copies.append(result)
                ctx.collection.objects.link(result)
                result.matrix_world=obj.matrix_world
            else:
                duplicate=bpy.data.collections.new(col.name+' Copy')
                ctx.scene.collection.children.link(duplicate)
                for orig in [obj,*col.objects]:
                    cp=orig.copy()
                    copies.append(cp)
                    if not instance:cp.data=orig.data.copy()
                    (ctx.collection if orig==obj else duplicate).objects.link(cp)
                result=copies[0]
                result.modifiers[0].collection=duplicate
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,[result],True)
        report['operation']=dict(kind='collection_csg',object=result.name,collection=(duplicate or col).name)
        keep=report['passed']
        return report
    finally:
        if not keep:
            if mod:obj.modifiers.remove(mod)
            for o in copies:xm._remove(o)
            if duplicate:bpy.data.collections.remove(duplicate)


def plug_origin(ctx,name,source=None,anchor=None,author='',category='',role='capture'):
    """Capture using a chosen object's frame or validate geometry, metadata and portable limits."""
    key=xm._plug_key(name)
    if role=='validate':
        report=xm.validate_plug(ctx,name)
        part=xm.extra_mesh_delta.pack_plugs(ctx,[name])['operation']['payload']['parts'][0]
        require(set(part['props'])<={'author','description','offset','category','scale'},'Invalid insert metadata')
        require(all(isinstance(part['props'].get(k,''),str) for k in ('author','category','description')),'Invalid text')
        require(3<=len(part['vertices'])<=12000 and sum(len(f)-2 for f in part['polygons'])<12000,'Insert too large')
        report['operation'].update(metadata=part['props'],uv_layers=len(part['uv']))
        return report
    require(role=='capture' and isinstance(author,str) and isinstance(category,str),'Invalid metadata')
    obj=xm._mesh(ctx,source)
    pivot=ctx.view_layer.objects.get(anchor) if anchor else obj
    require(pivot is not None,'Missing anchor')
    transform=pivot.matrix_world.inverted()@obj.matrix_world
    report=xm.save_plug(ctx,source,name)
    if report['passed']:
        try:
            data=ctx.scene[key]
            data.transform(transform)
            if transform.is_negative:data.flip_normals()
            data['mr_insert_info']=json.dumps(dict(author=author,category=category))
            report=plug_origin(ctx,name,role='validate')
            if not report['passed']:xm.remove_plug(ctx,name)
        except Exception:
            xm.remove_plug(ctx,name)
            raise
    return report


def tapered_cut(ctx,target,loop,width,depth,bottom_width,offset=0.,margin=.0001,preview=False):
    require(0<bottom_width<math.inf and 0<width<math.inf,'Invalid groove widths')
    report=xm._cut(ctx,target,loop,depth,None,margin,offset,width,preview,floor_width=bottom_width)
    if report['passed']:
        report['operation'].update(kind='tapered_cut',bottom_width=bottom_width)
    return report


def plane_mirror(ctx,target,point,normal,mode='copy',positive=False,threshold=.00001,uv_flip=''):
    obj=xm._mesh(ctx,target)
    n=Vector(normal).normalized()
    p=Vector(point)
    require(n.length>.99 and mode in ('copy','symmetry') and 0<=threshold<1 and set(uv_flip)<=set('UV'),'Invalid plane')
    plane=Matrix.Translation(p)@n.to_track_quat('X','Z').to_matrix().to_4x4()
    trans=plane.inverted()@obj.matrix_world
    if mode=='copy':
        mesh_trial.validate(obj)
        cp=bpy.data.objects.new(obj.name+' Mirror',obj.data.copy())
        keep=False
        try:
            cp.data.transform(trans.inverted()@Matrix.Diagonal((-1,1,1,1))@trans)
            cp.data.flip_normals()
            for layer in cp.data.uv_layers:
                for item in layer.data:
                    for i,axis in enumerate('UV'):
                        if axis in uv_flip:item.uv[i]=1-item.uv[i]
            ctx.collection.objects.link(cp)
            cp.matrix_world=obj.matrix_world
            ctx.view_layer.update()
            report=geometry_gate.inspect(ctx,[cp],True)
            report['operation']=dict(kind='plane_mirror',object=cp.name)
            keep=report['passed']
            return report
        finally:
            if not keep:xm._remove(cp)
    def edit(bm):
        bm.transform(trans)
        require(min(v.co.x for v in bm.verts)<-threshold and max(v.co.x for v in bm.verts)>threshold,'Mesh must straddle plane')
        bmesh.ops.symmetrize(bm,input=list(bm.verts)+list(bm.edges)+list(bm.faces),
                             direction='X' if positive else '-X',dist=threshold)
        for f in bm.faces:
            if (f.calc_center_median().x>0)!=positive:
                for layer in bm.loops.layers.uv.values():
                    for loop in f.loops:
                        for i,axis in enumerate('UV'):
                            if axis in uv_flip:loop[layer].uv[i]=1-loop[layer].uv[i]
        bm.transform(trans.inverted())
        return dict(kind='plane_mirror',mode=mode)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


TOOLS={f.__name__:f for f in (frame_stashes,independent_mesh,edit_counts,chain_profile,
                               corner_batch,collection_csg,plug_origin,tapered_cut,plane_mirror)}
