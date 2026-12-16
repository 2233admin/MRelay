# SPDX-License-Identifier: GPL-3.0-only
"""Named trim rectangles, reversible UV operations and swept panel geometry."""
import json
import math
import bpy
from mathutils import Vector
from . import mesh_trial
from .suite import _make

SHEETS='_mrelay_trim_rects'
STATE='_mrelay_trim_uv'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def trim_sheet(ctx,sheet,action='list',rectangles=None):
    """Define/update a named sheet. Rectangles are left, bottom, right, top in 0..1."""
    require(isinstance(sheet,str) and sheet.strip(),'Expected sheet name')
    catalog=json.loads(ctx.scene.get(SHEETS,'{}'))
    if action in ('set','update'):
        require(isinstance(rectangles,dict) and rectangles,'Expected named rectangles')
        normalized={}
        for name,rect in rectangles.items():
            require(isinstance(name,str) and name.strip() and len(rect)==4,'Invalid trim')
            x,y,u,v=map(float,rect)
            require(0<=x<u<=1 and 0<=y<v<=1,'Trim bounds must be inside 0..1')
            normalized[name]=[x,y,u,v]
        if action=='set':
            catalog[sheet]=normalized
        else:
            catalog.setdefault(sheet,{}).update(normalized)
    elif action=='remove':
        require(sheet in catalog,'Unknown sheet')
        if rectangles:
            for key in rectangles:
                require(key in catalog[sheet],'Unknown trim')
                del catalog[sheet][key]
        else:
            del catalog[sheet]
    elif action!='list':
        raise ValueError('Unknown sheet operation')
    if action!='list':
        ctx.scene[SHEETS]=json.dumps(catalog,ensure_ascii=False)
    return dict(passed=True,issues=[],geometry_checked=False,
                operation=dict(kind='trim_sheet',sheet=sheet,names=list(catalog),
                               rectangles=catalog.get(sheet,{})))


def _chain(edges):
    adjacent={}
    for a,b in edges:
        require(a!=b,'Degenerate edge')
        adjacent.setdefault(a,set()).add(b)
        adjacent.setdefault(b,set()).add(a)
    require(adjacent and all(len(v)<=2 for v in adjacent.values()),'Branching or empty selection')
    ends=[key for key,neighbors in adjacent.items() if len(neighbors)==1]
    chain=[min(ends or adjacent)]
    used=set()
    while True:
        here=chain[-1]
        candidates=[v for v in adjacent[here] if tuple(sorted((here,v))) not in used]
        if not candidates:
            break
        nxt=min(candidates)
        used.add(tuple(sorted((here,nxt))))
        chain.append(nxt)
    require(len(used)==len(edges),'Edges must form a single connected chain')
    return chain


def _cumulative(lengths):
    require(lengths and min(lengths)>1e-10,'Collapsed panel or strip')
    total=sum(lengths)
    out=[0.]
    amount=0.
    for length in lengths:
        amount+=length
        out.append(amount/total)
    return out


def _unwrap(mesh,ids,repeats):
    """Walk opposite edges along a one-face-wide strip including closed rings."""
    uses={}
    for i in ids:
        f=mesh.polygons[i]
        require(len(f.vertices)==4,'Strip needs quad faces')
        for edge in f.edge_keys:
            uses.setdefault(edge,[]).append(i)
    require(max(map(len,uses.values()))<=2,'Non-manifold strip')
    links=[tuple(v) for v in uses.values() if len(v)==2]
    path=_chain(links) if len(ids)>1 else ids[:]
    if len(path)>1 and path[0]==path[-1]:
        path.pop()
    require(len(path)==len(ids),'Disconnected strips')
    shared={tuple(sorted(f)):edge for edge,f in uses.items() if len(f)==2}
    first=mesh.polygons[path[0]]
    if len(path)>1:
        second=shared[tuple(sorted(path[:2]))]
        start=next(e for e in first.edge_keys if not set(e)&set(second))
    else:
        start=first.edge_keys[0]
    a,b=start
    steps=[]
    for face_id in path:
        f=mesh.polygons[face_id]
        cycle=list(f.vertices)
        require(a in cycle and b in cycle,'Selected faces turn across adjacent edges')
        def opposite(v,neighbor):
            i=cycle.index(v)
            return cycle[(i+1)%4] if cycle[i-1]==neighbor else cycle[i-1]
        c,d=opposite(a,b),opposite(b,a)
        length=((mesh.vertices[a].co-mesh.vertices[c].co).length+
                (mesh.vertices[b].co-mesh.vertices[d].co).length)/2
        steps.append((face_id,(a,b,c,d),length))
        a,b=c,d
    require(1<=repeats<=len(path),'Repeat count must not exceed strip face count')
    uv={}
    for k in range(repeats):
        chunk=steps[k*len(path)//repeats:(k+1)*len(path)//repeats]
        u=_cumulative([row[2] for row in chunk])
        for idx,(face_id,verts,_) in enumerate(chunk):
            mapping=dict(zip(verts,[(u[idx],0.),(u[idx],1.),(u[idx+1],0.),(u[idx+1],1.)]))
            for loop in mesh.polygons[face_id].loop_indices:
                uv[loop]=mapping[mesh.loops[loop].vertex_index]
    return uv


def _map(values,rect,turns,pad,scale,offset):
    require(type(turns)==int and 0<=pad<.5,'Invalid rotation or padding')
    x,y,u,v=rect
    width,height=u-x-2*pad,v-y-2*pad
    require(min(width,height)>0 and 0<scale<=1 and len(offset)==2,'Invalid UV extent')
    rotated={k:((a,b),(-b,a),(-a,-b),(b,-a))[turns%4] for k,(a,b) in values.items()}
    xs,ys=zip(*rotated.values())
    left,bottom=min(xs),min(ys)
    du,dv=max(xs)-left,max(ys)-bottom
    require(min(du,dv)>1e-10,'UVs are degenerate')
    for loop,(a,b) in rotated.items():
        s=((a-left)/du-.5)*scale+.5+offset[0]
        t=((b-bottom)/dv-.5)*scale+.5+offset[1]
        require(-1e-8<=s<=1+1e-8 and -1e-8<=t<=1+1e-8,'UV outside trim')
        yield loop,(x+pad+s*width,y+pad+t*height)


def trim_uv(ctx,target,action='fit',sheet=None,trim=None,faces=None,turns=None,
            repeat=None,padding=None,scale=None,offset=None):
    """One reversible selected-face UV assignment per mesh. Adjustments are absolute."""
    obj=ctx.view_layer.objects.get(target)
    require(obj and obj.type=='MESH','Expected mesh')
    def edit(mesh):
        state=json.loads(mesh.get(STATE,'{}'))
        if action in ('fit','strip'):
            require(not state,'Adjust or remove existing assignment first')
            ids=sorted(set(faces if faces is not None else [f.index for f in mesh.polygons if f.select]))
            require(ids and min(ids)>=0 and max(ids)<len(mesh.polygons),'Select valid faces')
            layer=mesh.uv_layers.active
            created=layer is None
            if created:
                require(action=='strip','UV fit requires an existing UV layer')
                layer=mesh.uv_layers.new(name='TrimUV')
            loops=[i for f in ids for i in mesh.polygons[f].loop_indices]
            state=dict(ids=ids,layer=layer.name,created=created,mode=action,
                       topology=[list(mesh.polygons[i].vertices) for i in ids],
                       original=[[i,*layer.data[i].uv] for i in loops],
                       turns=0,repeat=1,padding=0.,scale=1.,offset=[0.,0.])
        else:
            require(state and action in ('adjust','restore','remove'),'Missing trim or invalid action')
            layer=mesh.uv_layers.get(state['layer'])
            ids=state['ids']
            require(layer and max(ids)<len(mesh.polygons) and
                    state['topology']==[list(mesh.polygons[i].vertices) for i in ids] and
                    [p[0] for p in state['original']]==[j for i in ids for j in mesh.polygons[i].loop_indices],
                    'Topology or UV layer changed')
        original={i:(a,b) for i,a,b in state['original']}
        if action in ('restore','remove'):
            if state['created'] and len(ids)==len(mesh.polygons):
                mesh.uv_layers.remove(layer)
            else:
                for i,uv in original.items():
                    layer.data[i].uv=uv
            del mesh[STATE]
        else:
            for key,value in dict(sheet=sheet,trim=trim,turns=turns,repeat=repeat,padding=padding,scale=scale,offset=offset).items():
                if value is not None:
                    state[key]=value
            rect=trim_sheet(ctx,state.get('sheet'))['operation']['rectangles'].get(state.get('trim'))
            require(rect,'Unknown trim')
            require(type(state['repeat'])==int,'Integer repeat count required')
            if state['mode']=='strip':
                values=_unwrap(mesh,ids,state['repeat'])
            else:
                require(state['repeat']==1,'Use strip mode for repetition')
                values=original
            for i,uv in _map(values,rect,state['turns'],state['padding'],state['scale'],state['offset']):
                layer.data[i].uv=uv
            mesh[STATE]=json.dumps(state,ensure_ascii=False)
        mesh.update()
        return dict(kind='trim_uv',action=action,faces=ids,sheet=state['sheet'],trim=state['trim'])
    return mesh_trial.edit_copy(ctx,obj,edit,False,scope=[obj])


def _nurbs_path(obj,stroke):
    # Use Blender's own knots and weights, with no bevel, extrude or other splines.
    data=obj.data.copy()
    temp=None
    try:
        data.animation_data_clear()
        for i in reversed(range(len(data.splines))):
            if i!=stroke:
                data.splines.remove(data.splines[i])
        data.dimensions='3D'
        data.bevel_mode='ROUND'
        data.bevel_depth=data.extrude=data.offset=0.
        data.taper_object=None
        data.bevel_factor_start=0.
        data.bevel_factor_end=1.
        spline=data.splines[0]
        require(len(spline.points)>=spline.order_u and len(spline.points)*spline.resolution_u<=65536,'Invalid NURBS size')
        temp=bpy.data.objects.new('Panel samples',data)
        mesh=temp.to_mesh()
        path=_chain([tuple(e.vertices) for e in mesh.edges])
        require((path[0]==path[-1])==spline.use_cyclic_u,'Incorrect NURBS closure')
        if spline.use_cyclic_u:
            path.pop()
        return [obj.matrix_world@mesh.vertices[i].co for i in path]
    finally:
        if temp:
            temp.to_mesh_clear()
            bpy.data.objects.remove(temp,do_unlink=True)
        bpy.data.curves.remove(data)


def panel_mesh(ctx,target,width=.05,edges=None,stroke=0,layer=None,normal=(0,0,1),offset=.001,material=None,surface=None,subdivisions=1,max_distance=0.,surface_faces=None):
    """Build a ribbon from mesh edges or an active-frame Grease Pencil stroke."""
    obj=ctx.view_layer.objects.get(target)
    require(obj and math.isfinite(width) and width>0 and math.isfinite(offset),'Invalid panel parameters')
    mat=bpy.data.materials.get(material) if material else None
    require(not material or mat,'Unknown material')
    require(surface or surface_faces is None,'Face selection requires a receiver')
    if obj.type=='MESH':
        selected=sorted(set(edges if edges is not None else [e.index for e in obj.data.edges if e.select]))
        require(selected and min(selected)>=0 and max(selected)<len(obj.data.edges),'Invalid edge set')
        path=_chain([tuple(obj.data.edges[i].vertices) for i in selected])
        closed=path[0]==path[-1]
        points=[obj.matrix_world@obj.data.vertices[i].co for i in (path[:-1] if closed else path)]
    elif obj.type=='GREASEPENCIL':
        active=obj.data.layers.get(layer) if layer else obj.data.layers.active
        frame=active.current_frame() if active else None
        require(frame and 0<=stroke<len(frame.drawing.strokes),'Missing drawing or stroke')
        curve=frame.drawing.strokes[stroke]
        matrix=obj.matrix_world@active.matrix_local
        points=[matrix@p.position for p in curve.points]
        closed=curve.cyclic
    elif obj.type=='CURVE':
        from mathutils.geometry import interpolate_bezier
        require(0<=stroke<len(obj.data.splines),'Missing spline')
        spline=obj.data.splines[stroke]
        closed=spline.use_cyclic_u
        if spline.type=='POLY':
            points=[obj.matrix_world@p.co.xyz for p in spline.points]
        elif spline.type=='BEZIER':
            points=[]
            controls=spline.bezier_points
            res=max(2,min(64,spline.resolution_u))
            for i in range(len(controls) if closed else len(controls)-1):
                a,b=controls[i],controls[(i+1)%len(controls)]
                points.extend(obj.matrix_world@v for v in interpolate_bezier(a.co,a.handle_right,b.handle_left,b.co,res+1)[:-1])
            if not closed and controls:
                points.append(obj.matrix_world@controls[-1].co)
        else:
            points=_nurbs_path(obj,stroke)
    else:
        raise ValueError('Choose mesh edges, curve or Grease Pencil stroke')
    require(2<=len(points)<=5999 and type(subdivisions)==int and 1<=subdivisions<=64,'Invalid path or subdivisions')
    require(0<=max_distance and math.isfinite(max_distance),'Invalid projection limit')
    count=len(points)
    length=count if closed else count-1
    require(length*subdivisions<=5998,'Subdivisions exceed panel budget')
    if subdivisions>1:
        points=[points[i].lerp(points[(i+1)%count],j/subdivisions)
                for i in range(length) for j in range(subdivisions)]+([] if closed else [points[-1]])
    count=len(points)
    if surface:
        from mathutils.bvhtree import BVHTree
        base=ctx.view_layer.objects.get(surface)
        require(base and base.type=='MESH','Missing panel receiver mesh')
        evaluated=base.evaluated_get(ctx.evaluated_depsgraph_get())
        mesh=evaluated.data
        mesh.calc_loop_triangles()
        positions=[evaluated.matrix_world@v.co for v in mesh.vertices]
        from .art_extra import _face_selection
        allowed=_face_selection(surface_faces,len(mesh.polygons))
        triangles=[tuple(t.vertices) for t in mesh.loop_triangles if allowed is None or t.polygon_index in allowed]
        require(triangles,'Empty panel receiver mesh')
        tree=BVHTree.FromPolygons(positions,triangles,all_triangles=True)
        def project(p):
            hit,n,index,distance=tree.find_nearest(p)
            require(index is not None and (not max_distance or distance<=max_distance),'Outside panel projection distance')
            return hit,n
        paths=[project(pt) for pt in points]
        points=[hit for hit,n in paths]
        normals=[n for hit,n in paths]
    else:
        n=Vector(normal).normalized()
        require(n.length>.9,'Invalid normal')
        normals=[n]*count
    spans=[points[(i+1)%count]-points[i] for i in range(count if closed else count-1)]
    uv_u=_cumulative([v.length for v in spans])
    verts=[]
    for i,p in enumerate(points):
        n=normals[i]
        prev=n.cross(spans[i-1] if closed or i else spans[0]).normalized()
        nxt=n.cross(spans[i%len(spans)] if closed or i<count-1 else spans[-1]).normalized()
        require(min(prev.length,nxt.length)>.9,'Normal parallel to segment')
        m=(prev+nxt).normalized()
        require(m.length>.9,'Path doubles back')
        delta=m*(width*.5/max(.5,m.dot(nxt)))
        for q in (p-delta,p+delta):
            hit,side=project(q) if surface else (q,n)
            verts.append(hit+side*offset)
    faces=[]
    for i in range(len(spans)):
        a,b=2*i,2*((i+1)%count)
        faces.append((a,b,b+1,a+1))
    report=_make(ctx,'Panel', (verts,faces),False)
    if report['passed']:
        new=bpy.data.objects[report['operation']['object']]
        try:
            uv=new.data.uv_layers.new(name='PanelUV')
            for i,f in enumerate(new.data.polygons):
                for k,pair in zip(f.loop_indices,[(uv_u[i],0),(uv_u[i+1],0),(uv_u[i+1],1),(uv_u[i],1)]):
                    uv.data[k].uv=pair
            if mat:
                new.data.materials.append(mat)
            new.data.update()
        except Exception:
            mesh=new.data
            bpy.data.objects.remove(new,do_unlink=True)
            bpy.data.meshes.remove(mesh)
            raise
    return report


TOOLS={'trim_sheet':trim_sheet,'trim_uv':trim_uv,'panel_mesh':panel_mesh}


def trim_cut(ctx,target,origin,normal,width=0.,seam=True):
    """Planar slice or two parallel support cuts. Preserve both sides and interpolate UV."""
    import bmesh
    obj=ctx.view_layer.objects.get(target)
    require(obj and obj.type=='MESH' and not obj.data.get(STATE),'Choose a mesh without a pending trim UV assignment')
    require(len(origin)==len(normal)==3 and all(math.isfinite(v) for v in (*origin,*normal,width)) and width>=0,'Invalid cut parameters')
    n=Vector(normal).normalized()
    require(n.length>.9 and (not width or width>=1e-5),'Normal or width is too small')
    inv=obj.matrix_world.inverted()
    local=(obj.matrix_world.to_3x3().transposed()@n).normalized()
    def apply(bm):
        lines=[]
        for offset in ([-width/2,width/2] if width else [0]):
            pos=inv@(Vector(origin)+offset*n)
            before=len(bm.faces)
            result=bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                                         plane_co=pos,plane_no=local,dist=1e-7)
            cut=[edge for edge in result['geom_cut'] if isinstance(edge,bmesh.types.BMEdge) and edge.is_valid]
            require(cut and len(bm.faces)>before,'Cut misses faces or coincides with existing edges')
            for edge in cut:
                if seam:
                    edge.seam=True
            lines.extend(cut)
        bm.edges.index_update()
        return dict(kind='trim_cut',width=width,seam=seam,edges=[edge.index for edge in lines if edge.is_valid])
    return mesh_trial.trial(ctx,obj,apply,False,scope=[obj])


def _screen_plane(ctx,start,end):
    from bpy_extras.view3d_utils import region_2d_to_origin_3d,region_2d_to_vector_3d
    region,rv=ctx.region,ctx.region_data or ctx.space_data.region_3d
    p=region_2d_to_origin_3d(region,rv,start)
    v=region_2d_to_vector_3d(region,rv,start)
    other=region_2d_to_vector_3d(region,rv,end) if rv.is_perspective else region_2d_to_origin_3d(region,rv,end)-p
    n=v.cross(other)
    require(n.length>1e-8,'Drag a longer cut line')
    return tuple(p),tuple(n.normalized())


_active_cut=set()


class MR_OT_trim_cut(bpy.types.Operator):
    bl_idname='mrelay.trim_cut'
    bl_label='MRelay · 拖线切割'
    bl_description='拖动左键贯穿切割，滚轮调整双线宽度，Esc 取消'
    bl_options={'UNDO','BLOCKING'}
    width:bpy.props.FloatProperty(name='双线宽度',min=0,default=0,subtype='DISTANCE')
    seam:bpy.props.BoolProperty(name='标记接缝',default=True)

    @classmethod
    def poll(cls,ctx):
        return (not bpy.app.background and ctx.area and ctx.area.type=='VIEW_3D'
                and ctx.region and ctx.region.type=='WINDOW' and ctx.mode=='OBJECT'
                and ctx.object and ctx.object.type=='MESH' and not _active_cut)

    def draw_line(self):
        if bpy.context.region!=self.region or self.first is None or self.last is None:
            return
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        batch=batch_for_shader(shader,'LINES',{'pos':[(*self.first,0),(*self.last,0)]})
        shader.bind()
        shader.uniform_float('color',(1,.45,.05,1))
        batch.draw(shader)

    def invoke(self,ctx,event):
        self.region=ctx.region
        self.area=ctx.area
        self.target=ctx.object
        self.first=self.last=None
        self.handle=bpy.types.SpaceView3D.draw_handler_add(self.draw_line,(),'WINDOW','POST_PIXEL')
        _active_cut.add(self)
        try:
            ctx.window_manager.modal_handler_add(self)
            self.area.header_text_set('拖动左键切割整个网格 · 滚轮调宽 · Esc 取消')
            return {'RUNNING_MODAL'}
        except Exception:
            self.finish()
            raise

    def finish(self):
        if self.handle is None:
            return
        bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
        self.handle=None
        _active_cut.discard(self)
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass

    def cancel(self,ctx):
        self.finish()

    def modal(self,ctx,event):
        try:
            if (self.handle is None or self.region!=ctx.region or ctx.object!=self.target or
                event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}):
                self.finish()
                return {'CANCELLED'}
            if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                self.width=max(0.,self.width+(.01 if event.type=='WHEELUPMOUSE' else -.01))
                self.area.header_text_set(f'双线宽度 {self.width:.3f} · 0 为单线 · Esc 取消')
            if event.type in {'LEFTMOUSE','MOUSEMOVE'}:
                self.last=(event.mouse_region_x,event.mouse_region_y)
                self.area.tag_redraw()
            if event.type=='LEFTMOUSE' and event.value=='PRESS':
                self.first=self.last
            if event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.first:
                pos,n=_screen_plane(ctx,self.first,self.last)
                self.finish()
                report=trim_cut(ctx,self.target.name,pos,n,self.width,self.seam)
                require(report['passed'],'几何检查失败，已恢复原始网格')
                return {'FINISHED'}
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.finish()
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


TOOLS['trim_cut']=trim_cut
