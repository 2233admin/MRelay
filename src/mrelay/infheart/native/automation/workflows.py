# SPDX-License-Identifier: GPL-3.0-only
"""Batch operations with independently checked rollback and geometry validation."""
import math
import json
import bpy
import bmesh
from mathutils import Matrix,Vector
from . import studio_actions as actions, mesh_trial
from .studio_actions import done


def _paths(edges):
    adj = {}
    for a,b in edges:
        if a==b or b in adj.get(a,set()):
            raise ValueError('边重复或退化')
        adj.setdefault(a,set()).add(b)
        adj.setdefault(b,set()).add(a)
    ends = {v for v in adj if len(adj[v])!=2}
    for a in sorted(adj,key=lambda x:(x not in ends,x)):
        while adj[a]:
            path=[a]
            while adj[path[-1]]:
                u=path[-1]
                v=min(adj[u])
                adj[u].remove(v)
                adj[v].remove(u)
                path.append(v)
                if v==a or v in ends:
                    break
            yield path


def _space(coords,cyclic,cubic):
    pts = coords + coords[:1] if cyclic else coords
    if cubic:
        samples = []
        for i,(p,q) in enumerate(zip(pts,pts[1:])):
            prev = pts[i-1] if i else pts[-2] if cyclic else 2*p-q
            nxt = pts[i+2] if i+2<len(pts) else pts[1] if cyclic else 2*q-p
            for j in range(12):
                t=j/12
                samples.append(p*(1-3*t*t+2*t**3)+q*(3*t*t-2*t**3)+(q-prev)*(.5*t*(1-t)**2)+(nxt-p)*(.5*t*t*(t-1)))
        pts = samples+[pts[-1]]
    spans = [(a,b,(a-b).length) for a,b in zip(pts,pts[1:]) if (a-b).length>1e-10]
    if not spans:
        raise ValueError('路径长度为零')
    step=sum(s[2] for s in spans)/(len(coords)-int(not cyclic))
    j,start=0,0
    result=[]
    for i in range(len(coords)):
        while j+1<len(spans) and start+spans[j][2]<step*i:
            start+=spans[j][2]
            j+=1
        a,b,length=spans[j]
        result.append(a.lerp(b,(step*i-start)/length))
    return result


def _circle(coords,radius,regular,flatten):
    import numpy as np
    xyz=np.asarray([tuple(v) for v in coords],dtype=float)
    center=xyz.mean(axis=0)
    _,s,axes=np.linalg.svd(xyz-center,full_matrices=False)
    if len(s)<3 or s[1]<1e-8:
        raise ValueError('无法拟合圆')
    xy=(xyz-center)@axes[:2].T
    x,y,k=np.linalg.lstsq(np.column_stack((2*xy,np.ones(len(xy)))),(xy**2).sum(axis=1),rcond=None)[0]
    xy-=[x,y]
    if np.min(np.linalg.norm(xy,axis=1))<1e-9:
        raise ValueError('圆心处角度不确定')
    theta=np.unwrap(np.arctan2(xy[:,1],xy[:,0]))
    if regular:
        theta=theta[0]+np.sign(theta[-1]-theta[0])*np.arange(len(theta))*math.tau/len(theta)
    r=radius if radius is not None else math.sqrt(k+x*x+y*y)
    out=center+([x,y]+r*np.column_stack((np.cos(theta),np.sin(theta))))@axes[:2]
    if not flatten:
        out+=np.outer((xyz-center)@axes[2],axes[2])
    return [Vector(row) for row in out]


def loop_edit(ctx,target,edges,mode='space',iterations=1,influence=1.,cubic=False,regular=True,
              radius=None,flatten=True,locks='',closed=True):
    """Walk unordered mesh edges. Junctions and open endpoints remain fixed."""
    if mode not in ('space','circle','relax') or not edges or not 1<=iterations<=100 or not 0<=influence<=1:
        raise ValueError('无效的边环参数')
    if radius is not None and not 0<radius<1e8:
        raise ValueError('半径无效')
    obj=ctx.view_layer.objects[target]
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if min(edges)<0 or max(edges)>=len(bm.edges):
            raise ValueError('边索引越界')
        pairs=[tuple(v.index for v in bm.edges[i].verts) for i in edges]
        paths=list(_paths(pairs))
        fixed={p[j] for p in paths if p[0]!=p[-1] for j in (0,-1)}
        for path in paths:
            cycle=path[0]==path[-1]
            ids=path[:-1] if cycle else path
            orig=[bm.verts[i].co.copy() for i in ids]
            coords=orig
            if mode=='circle':
                if not cycle:
                    raise ValueError('圆拟合需要闭环')
                coords=_circle(coords,radius,regular,flatten)
            else:
                for _ in range(iterations):
                    if mode=='relax':
                        coords=[p if i in fixed else p*.5+(coords[j-1]+coords[(j+1)%len(coords)])*.25 for j,(i,p) in enumerate(zip(ids,coords))]
                    if mode=='space' or regular:
                        coords=_space(coords,cycle,cubic)
            for i,p,q in zip(ids,orig,coords):
                if i in fixed:
                    continue
                pos=p.lerp(q,influence)
                for j,axis in enumerate('XYZ'):
                    if axis in locks:
                        pos[j]=p[j]
                bm.verts[i].co=pos
        return dict(kind='loop_edit',mode=mode,chains=len(paths))
    return mesh_trial.trial(ctx,obj,edit,closed)


def pose_batch(ctx,names,label,action='store',ancestors=False,direction='UP',unlinked=False):
    """Store, restore, sort or remove named poses on multiple groups atomically."""
    roots=[]
    for name in names:
        o=ctx.view_layer.objects[name]
        if not o.get('mrelay_root'):
            raise ValueError('需要 MRelay 组')
        while o:
            if o.get('mrelay_root') and o not in roots:
                roots.append(o)
            o=o.parent if ancestors else None
    if not roots or not label.strip() or any(not r.is_editable for r in roots):
        raise ValueError('缺少组或名称')
    key='_mr_poses'
    previous={r:r.get(key) for r in roots}
    parts={o:o.matrix_basis.copy() for r in roots for o in [r,*r.children_recursive]}
    if action=='restore' and any(not o.is_editable or o.constraints or o.animation_data for o in parts):
        raise ValueError('组内含受约束、动画或只读对象')
    try:
        for root in roots:
            records=json.loads(root.get(key,'{}'))
            if action=='sort':
                order=list(records)
                i=order.index(label)
                j={'UP':max(0,i-1),'DOWN':min(len(order)-1,i+1),'FIRST':0,'LAST':len(order)-1}[direction]
                order.insert(j,order.pop(i))
                root[key]=json.dumps({k:records[k] for k in order})
            elif action=='restore' and unlinked:
                pose=records[label]
                for obj in [root,*root.children_recursive]:
                    if obj.name in pose:
                        obj.matrix_basis=Matrix(pose[obj.name])
            elif action=='remove' and unlinked:
                present={o.name for o in [root,*root.children_recursive]}
                records[label]={k:m for k,m in records[label].items() if k in present}
                root[key]=json.dumps(records)
            else:
                actions.group_pose(ctx,root.name,label,mode=action)
        ctx.view_layer.update()
    except Exception:
        for o,m in parts.items():
            if action=='restore':
                o.matrix_basis=m
        for r,data in previous.items():
            if data is None:
                r.pop(key,None)
            else:
                r[key]=data
        ctx.view_layer.update()
        raise
    return done('pose_batch',groups={r.name:list(json.loads(r[key])) for r in roots})


def select_groups(ctx,names,up=False,recursive=True,unhide=False):
    roots=[]
    for name in names:
        o=ctx.view_layer.objects[name]
        if up or not o.get('mrelay_root'):
            o=o.parent
        if not o or not o.get('mrelay_root'):
            raise ValueError('未找到上级组')
        if up and recursive:
            while o.parent and o.parent.get('mrelay_root'):
                o=o.parent
        roots.append(o)
    members={p for r in roots for p in [r,*(r.children_recursive if recursive else r.children)] if p.name in ctx.view_layer.objects}
    if not members:
        raise ValueError('需要可见组')
    for o in ctx.selected_objects:
        o.select_set(False)
    for o in members:
        if unhide:
            o.hide_set(False)
        if o.visible_get() and not o.hide_select:
            o.select_set(True)
    if roots[0].select_get():
        ctx.view_layer.objects.active=roots[0]
    return done('select_groups',selected=sorted(o.name for o in members if o.select_get()))


def group_frame(ctx,target,location='AVERAGE',rotation='WORLD',source=None):
    """Change a group pivot while preserving all child world transforms."""
    root=ctx.view_layer.objects[target]
    kids=list(root.children)
    if not root.get('mrelay_root') or not kids or root.parent or any(o.constraints or o.animation_data or not o.is_editable for o in [root,*kids]):
        raise ValueError('需要可编辑的静态根组')
    base=root.matrix_world.copy()
    matrices={o:o.matrix_parent_inverse.copy() for o in kids}
    src=ctx.view_layer.objects[source] if source else ctx.object
    positions={'AVERAGE':sum((o.matrix_world.translation for o in kids),Vector())/len(kids),
               'WORLD':Vector(),'CURSOR':ctx.scene.cursor.location,'KEEP':base.translation}
    rotations={'WORLD':Matrix.Identity(3),'CURSOR':ctx.scene.cursor.matrix.to_3x3(),'KEEP':base.to_quaternion()}
    if src:
        positions['ACTIVE']=src.matrix_world.translation
        rotations['ACTIVE']=src.matrix_world.to_quaternion()
    mat=Matrix.LocRotScale(positions[location],rotations[rotation],base.to_scale())
    correction=mat.inverted()@base
    root.matrix_world=mat
    for o in kids:
        o.matrix_parent_inverse=correction@matrices[o]
    ctx.view_layer.update()
    return done('group_frame',location=list(root.location),members=len(kids))


def assembly_variant(ctx,label,name,linked=True,tags=(),description='',author='',origin=None):
    """Duplicate a collection tree, preserve shared membership and remap internal parents."""
    src=bpy.data.collections[label]
    if not name.strip() or bpy.data.collections.get(name) or not all(isinstance(t,str) and t.strip() for t in tags):
        raise ValueError('请使用唯一名称和有效标签')
    cols,objs,data={},{},[]
    def duplicate(col):
        if col in cols:
            return cols[col]
        dest=bpy.data.collections.new(name if col==src else name+' '+col.name)
        cols[col]=dest
        dest.instance_offset=col.instance_offset
        for ob in col.objects:
            if ob not in objs:
                cp=ob.copy()
                objs[ob]=cp
                if not linked and ob.data:
                    cp.data=ob.data.copy()
                    data.append(cp.data)
            dest.objects.link(objs[ob])
        for child in col.children:
            dest.children.link(duplicate(child))
        return dest
    try:
        dest=duplicate(src)
        for ob,cp in objs.items():
            if ob.parent in objs:
                cp.parent=objs[ob.parent]
            for constraint in cp.constraints:
                if getattr(constraint,'target',None) in objs:
                    constraint.target=objs[constraint.target]
            if cp.instance_collection in cols:
                cp.instance_collection=cols[cp.instance_collection]
            for mod in cp.modifiers:
                for prop in mod.bl_rna.properties:
                    if prop.type=='POINTER' and not prop.is_readonly and prop.fixed_type.identifier=='Object':
                        ref=getattr(mod,prop.identifier)
                        if ref in objs:
                            setattr(mod,prop.identifier,objs[ref])
        if origin is not None:
            dest.instance_offset=origin
        dest.asset_mark()
        dest.asset_data.description=description
        dest.asset_data.author=author
        for tag in tags:
            dest.asset_data.tags.new(tag,skip_if_exists=True)
        return done('assembly_variant',collection=dest.name,objects={k.name:v.name for k,v in objs.items()})
    except Exception:
        for col in cols.values():
            bpy.data.collections.remove(col)
        for obj in objs.values():
            bpy.data.objects.remove(obj,do_unlink=True)
        if data:
            bpy.data.batch_remove(ids=data)
        raise


TOOLS={f.__name__:f for f in (loop_edit,pose_batch,select_groups,group_frame,assembly_variant)}

def boolean_stack(ctx,target,action='duplicate',instance=False,stash_original=True,stash_operands=True):
    """Clone a live CSG setup, or bake an independent output with local-space stashes."""
    from . import hard_surface as hs,geometry_gate
    src=ctx.view_layer.objects[target]
    mods=list(src.modifiers)
    if src.type!='MESH' or not mods or any(m.type!='BOOLEAN' or not m.object or not m.show_viewport or m.object==src for m in mods):
        raise ValueError('需要生效的物体布尔修改器栈')
    cutters=list(dict.fromkeys(m.object for m in mods))
    if any(o.type!='MESH' or o.constraints or o.animation_data or o.parent or o.data.shape_keys for o in [src,*cutters]):
        raise ValueError('仅支持独立静态网格')
    created,meshes=[],[]
    def clone(o):
        cp=o.copy()
        created.append(cp)
        if not instance:
            cp.data=o.data.copy()
            meshes.append(cp.data)
        ctx.collection.objects.link(cp)
        return cp
    keep=False
    try:
        if action=='duplicate':
            result=clone(src)
            remap={o:clone(o) for o in cutters}
            for mod in result.modifiers:
                mod.object=remap[mod.object]
        elif action=='apply':
            dg=ctx.evaluated_depsgraph_get()
            data=bpy.data.meshes.new_from_object(src.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
            meshes.append(data)
            result=bpy.data.objects.new(src.name+' Applied',data)
            created.append(result)
            ctx.collection.objects.link(result)
            result.matrix_world=src.matrix_world
            if stash_original:
                saved=src.data.copy()
                meshes.append(saved)
                result[hs.PREFIX+'Original']=saved
            if stash_operands:
                for i,o in enumerate(cutters):
                    saved=bpy.data.meshes.new_from_object(o.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
                    meshes.append(saved)
                    transform=src.matrix_world.inverted()@o.matrix_world
                    saved.transform(transform)
                    if transform.is_negative:
                        saved.flip_normals()
                    result[hs.PREFIX+f'Cutter {i+1}']=saved
        else:
            raise ValueError('未知的布尔栈操作')
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,[result],True)
        report['operation']=dict(kind='boolean_stack',object=result.name,created=[o.name for o in created],snapshots=list(hs.snapshots(result)))
        keep=report['passed']
        return report
    finally:
        if not keep:
            for o in created:
                bpy.data.objects.remove(o,do_unlink=True)
            for mesh in meshes:
                if mesh.users==0:
                    bpy.data.meshes.remove(mesh)


TOOLS['boolean_stack']=boolean_stack
