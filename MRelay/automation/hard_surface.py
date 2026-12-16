# SPDX-License-Identifier: GPL-3.0-only
"""Static hard-surface operations for MRelay. Face IDs refer to the source mesh."""
import math
import json
import bpy
import bmesh
from . import geometry_gate, mesh_trial, solids


def require(ok, message):
    if not ok:
        raise ValueError(message)


def patch(bm, ids):
    require(ids and min(ids)>=0 and max(ids)<len(bm.faces), '请先选中待处理的面')
    return {bm.faces[i] for i in ids}


def cleanup(ctx, obj, faces, distance=0.0001, angle=0.5, closed=True, side="BOTH", sharp=False, triangulate=False):
    ids = sorted(set(faces))
    require(0 <= distance <= 1 and 0 <= angle <= 15, '合并距离或角度超出范围')

    def apply(bm):
        region = patch(bm, ids)
        before = (len(bm.verts), len(bm.edges), len(bm.faces))
        for face in bm.faces:
            face.tag = face in region
        verts = {v for f in region for v in f.verts}
        require(side in ('BOTH','INSIDE','BOUNDARY'),'无效的清理范围')
        boundary={v for v in verts if v.is_boundary or any(not f.tag for f in v.link_faces)}
        if side!='BOTH':
            verts=boundary if side=='BOUNDARY' else verts-boundary
        if distance and verts:
            bmesh.ops.remove_doubles(bm, verts=list(verts), dist=distance)
        bm.normal_update()
        edges = [e for e in bm.edges if e.is_contiguous and
                 all(f.tag for f in e.link_faces) and e.smooth and not e.seam]
        if edges and angle:
            bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(angle),
                use_dissolve_boundaries=False, verts=[], edges=edges,
                delimit={'NORMAL','MATERIAL','SEAM','SHARP','UV'})
        marked=0
        if sharp:
            for e in bm.edges:
                if e.smooth and sum(f.tag for f in e.link_faces)==1:
                    e.smooth=False
                    marked+=1
        if triangulate:
            ngons=[f for f in bm.faces if f.tag and len(f.verts)>3]
            if ngons:
                bmesh.ops.triangulate(bm,faces=ngons,quad_method='BEAUTY',ngon_method='BEAUTY')
        after = (len(bm.verts), len(bm.edges), len(bm.faces))
        require(before != after or marked, '选区没有可合并的近点或可溶解的共面边')
        return dict(kind='boolean_cleanup', faces=ids, distance=distance,
                    angle=angle, side=side, marked=marked, before_vef=before, after_vef=after)
    return mesh_trial.trial(ctx, obj, apply, closed)


def sections(region, flip):
    """Two-color edges of a rectangular quad lattice. Walk its short cross sections."""
    require(all(len(f.verts)==4 for f in region), '只支持连续的四边面带')
    colors = {}
    seed = min(region, key=lambda f:f.index)
    todo = [(seed, seed.edges[0], 0)]
    visited = set()
    while todo:
        f, edge, color = todo.pop()
        if f in visited:
            continue
        visited.add(f)
        for e in f.edges:
            c = color ^ int(e!=edge and bool(set(e.verts) & set(edge.verts)))
            require(colors.setdefault(e,c)==c and e.is_manifold, '需要规则、流形的四边面带')
            todo.extend((n,e,c) for n in e.link_faces if n in region and n not in visited)
    require(visited==region, '一次只处理一条相连面带')

    def paths(color):
        adj = {}
        for e,c in colors.items():
            if c==color:
                for v in e.verts:
                    adj.setdefault(v,[]).append(e.other_vert(v))
        if any(len(row)>2 for row in adj.values()):
            return []
        rows, seen = [], set()
        for start in sorted(adj,key=lambda v:v.index):
            if len(adj[start])!=1 or start in seen:
                continue
            row = [start]
            while True:
                v = row[-1]
                seen.add(v)
                nxt = [w for w in adj[v] if w not in seen]
                if not nxt:
                    break
                row.append(nxt[0])
            rows.append(row)
        return rows if len(seen)==len(adj) else []

    def length(rows):
        return sum(sum((v.co-u.co).length for u,v in zip(r,r[1:])) for r in rows)/len(rows)
    options = sorted(filter(bool,[paths(0),paths(1)]),key=length)
    require(options, '无法确定截面方向')
    rows = options[-1 if flip else 0]
    require(len(rows)>1 and len({len(r) for r in rows})==1, '截面不规则，请缩小选区')
    ends = {v for r in rows for v in (r[0],r[-1])}
    row_of = {v:i for i,row in enumerate(rows) for v in row}
    rails = {e for e in colors if all(v in ends for v in e.verts)
             and sum(f in region for f in e.link_faces)==1
             and row_of[e.verts[0]]!=row_of[e.verts[1]]}
    normals = {}
    for v in ends:
        sides = [f for e in v.link_edges if e in rails for f in e.link_faces if f not in region]
        require(sides, '面带缺少支撑面')
        n = sum((f.normal for f in sides[1:]), sides[0].normal.copy())
        require(n.length>1e-6, '相邻法线冲突')
        normals[v] = n.normalized()
    return rows, normals, rails


def _blend(bm, region, rows, normals, rails, segments, tension, rail_handles=False, smooth=True):
    curves = {}
    for a,b in rows:
        p,q = a.co.copy(),b.co.copy()
        d = q-p
        ta = d - normals[a]*d.dot(normals[a])
        tb = d - normals[b]*d.dot(normals[b])
        require(min(ta.length,tb.length)>1e-8, '支撑面切向不确定')
        h = d.length*tension/3
        u,v = p+ta.normalized()*h, q-tb.normalized()*h
        if rail_handles:
            from mathutils.geometry import intersect_line_line
            cross = intersect_line_line(p,p+ta,q,q-tb)
            if cross:
                u = p.lerp(cross[0],.7*tension)
                v = q.lerp(cross[1],.7*tension)
        chain = [a]
        for i in range(1,segments):
            edge = bm.edges.get((chain[-1],b))
            _,new = bmesh.utils.edge_split(edge,chain[-1],1/(segments-i+1))
            t = i/segments
            new.co = p*(1-t)**3 + u*(3*t*(1-t)**2) + v*(3*t*t*(1-t)) + q*t**3
            chain.append(new)
        curves[a] = chain+[b]
        curves[b] = list(reversed(curves[a]))
    spans = {f:tuple(e.verts) for e in rails for f in e.link_faces if f in region}
    require(len(spans)==len(region), '面带边界不完整')
    for a,b in spans.values():
        for va,vb in zip(curves[a][1:-1],curves[b][1:-1]):
            shared = set(va.link_faces).intersection(vb.link_faces)
            require(len(shared)==1, '截面拆分失败')
            face = shared.pop()
            new,_ = bmesh.utils.face_split(face,va,vb)
            if smooth is not None:
                face.smooth = new.smooth = smooth


def fuse(ctx, obj, faces, segments=4, tension=1.0, flip=False, closed=True, cuts=None, smooth=None):
    """Use cuts for interior ring count and support-line based Bézier handles."""
    if cuts is not None:
        require(type(cuts) is int and 1<=cuts<=23,'内部环数超出范围')
        segments = cuts+1
    elif smooth is None:
        smooth = True
    ids = sorted(set(faces))
    require(isinstance(segments,int) and 2<=segments<=24 and 0.05<=tension<=2, '段数或张力超出范围')

    def apply(bm):
        region = patch(bm,ids)
        rows,normals,rails = sections(region,flip)
        require(all(len(r)==2 for r in rows), '融合需要一排倒角面，请检查方向')
        _blend(bm, region, rows, normals, rails, segments, tension, cuts is not None, smooth)
        return dict(kind='surface_fuse',faces=ids,segments=segments,tension=tension,flip=flip)
    return mesh_trial.trial(ctx,obj,apply,closed)


def _checked(region,flip):
    rows,normals,rails = sections(region,flip)
    for row in rows:
        for v in row[1:-1]:
            require(len(v.link_edges) in (3,4) and all(f in region or len(f.verts)>len(row) for f in v.link_faces), '截面含外接支线或复杂端盖')
    return rows,normals,rails


def _apex(row,normals):
    a,b = row[0],row[-1]
    na,nb = normals[a],normals[b]
    dot = na.dot(nb)
    require(abs(dot)<0.9999, '两侧支撑面近乎平行，无法还原棱线')
    direction = nb-na*dot
    apex = a.co + direction*((b.co-a.co).dot(nb)/direction.length_squared)
    require((apex-a.co).length<10*(b.co-a.co).length, '推算出的棱线过远')
    return apex


def _restore(bm,region,flip):
    rows,normals,rails = _checked(region,flip)
    targets = [(r[0],_apex(r,normals)) for r in rows]
    mapping = {}
    for row in rows:
        a=row[0]
        mapping.update({v:a for v in row[1:]})
    pairs = {frozenset(mapping.get(v,v) for v in e.verts) for e in rails}
    for v,point in targets:
        v.co=point
    bmesh.ops.weld_verts(bm,targetmap=mapping)
    bm.normal_update()
    edges = [bm.edges.get(tuple(pair)) for pair in pairs]
    require(edges and all(e and e.is_contiguous for e in edges), '无法还原连续棱线')
    return edges


def rebuild(ctx, obj, faces, width, segments=3, flip=False, closed=True):
    ids = sorted(set(faces))
    require(math.isfinite(width) and width>0 and isinstance(segments,int) and 1<=segments<=24, '宽度必须为正，段数范围 1 至 24')

    def apply(bm):
        region = patch(bm,ids)
        edges = _restore(bm,region,flip)
        result = bmesh.ops.bevel(bm,geom=edges,offset=width,segments=segments,
                                 profile=0.5,affect='EDGES',clamp_overlap=True)
        require(result['faces'], '重建未生成新面')
        return dict(kind='rebuild_bevel',faces=ids,requested_width=width,
                    segments=segments,flip=flip)
    return mesh_trial.trial(ctx,obj,apply,closed)

class LocalTool:
    bl_options = {'REGISTER','UNDO'}

    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='OBJECT' and ctx.object is not None and ctx.object.type=='MESH'

    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self,ctx):
        obj = ctx.object
        args = {name:getattr(self,name) for name in type(self).__annotations__}
        try:
            report = self.operation(ctx,obj,[f.index for f in obj.data.polygons if f.select],
                                    closed=ctx.window_manager.mr_run.mesh_closed, **args)
        except (ValueError,RuntimeError) as err:
            self.report({'WARNING'},str(err))
            return {'CANCELLED'}
        text = bpy.data.texts.new('MRelay-'+report['operation']['kind']+'.json')
        text.write(json.dumps(report,ensure_ascii=False,indent=2))
        self.report({'INFO'} if report['passed'] else {'WARNING'},geometry_gate.summary(report)+' · '+text.name)
        return {'FINISHED'} if report['passed'] else {'CANCELLED'}


class MR_OT_cleanup(LocalTool,bpy.types.Operator):
    bl_idname = 'mrelay.boolean_cleanup'
    bl_label = 'MRelay · 布尔清理'
    operation = staticmethod(cleanup)
    distance: bpy.props.FloatProperty(name='合并距离',default=0.0001,min=0,max=1,precision=6)
    angle: bpy.props.FloatProperty(name='溶解夹角（度）',default=0.5,min=0,max=15)


class MR_OT_fuse(LocalTool,bpy.types.Operator):
    bl_idname = 'mrelay.surface_fuse'
    bl_label = 'MRelay · 曲面融合'
    operation = staticmethod(fuse)
    segments: bpy.props.IntProperty(name='段数',default=4,min=2,max=24)
    tension: bpy.props.FloatProperty(name='张力',default=1,min=0.05,max=2)
    flip: bpy.props.BoolProperty(name='交换截面方向')


class MR_OT_rebuild(LocalTool,bpy.types.Operator):
    bl_idname = 'mrelay.rebuild_bevel'
    bl_label = 'MRelay · 倒角重建'
    operation = staticmethod(rebuild)
    width: bpy.props.FloatProperty(name='宽度',default=0.02,min=0.000001,subtype='DISTANCE')
    segments: bpy.props.IntProperty(name='段数',default=3,min=1,max=24)
    flip: bpy.props.BoolProperty(name='交换截面方向')


def _flatten(bm,region,flip):
    rows,normals,rails = _checked(region,flip)
    inside = {v for r in rows for v in r[1:-1]}
    require(inside,'已是单排斜面')
    across = {bm.edges.get((a,b)) for r in rows for a,b in zip(r,r[1:])}
    cuts = {e for f in region for e in f.edges if e not in across and e not in rails}
    outside = {f for f in bm.faces if f not in region}
    bmesh.ops.dissolve_edges(bm,edges=list(cuts),use_verts=False)
    remaining = [v for v in inside if v.is_valid]
    if remaining:
        require(all(len(v.link_edges)==2 for v in remaining),'无法移除外接边')
        bmesh.ops.dissolve_verts(bm,verts=remaining)
    patch_faces={f for f in bm.faces if f not in outside}
    require(len(patch_faces)*2==len(rails) and all(len(f.verts)==4 for f in patch_faces),'无法还原规则斜面')
    for f in patch_faces:
        f.smooth=False
    bm.normal_update()
    return patch_faces,[[r[0],r[-1]] for r in rows],normals,rails


def band_edit(ctx,obj,faces,mode,flip=False,factor=1.0,segments=4,tension=1.0,closed=True,sharps=None,bevel_weight=None,cuts=None,smooth=None,slide=0.):
    ids=sorted(set(faces))
    def apply(bm):
        if bevel_weight is not None and bm.edges.layers.float.get('bevel_weight_edge') is None:
            bm.edges.layers.float.new('bevel_weight_edge')
        region=patch(bm,ids)
        params=dict(kind=mode,faces=ids,flip=flip)
        def mark(edges):
            layer=None
            if bevel_weight is not None:
                require(0<=bevel_weight<=1,'无效倒角权重')
                layer=bm.edges.layers.float.get('bevel_weight_edge')

            for e in edges:
                if sharps is not None:
                    e.smooth=not sharps
                if layer is not None:
                    e[layer]=bevel_weight
        if mode in ('unbevel','unchamfer'):
            require(-1<slide<1,'滑动量超限')
            rows,_,_=_checked(region,flip)
            if mode=='unchamfer':
                require(all(len(row)==2 for row in rows),'需要单排斜面')
            dest=[(row[0],row[0 if slide<0 else -1].co.copy()) for row in rows]
            edges=_restore(bm,region,flip)
            for v,point in dest:
                v.co=v.co.lerp(point,abs(slide))
            mark(edges)
        elif mode in ('unfuse','refuse'):
            flat,rows,normals,rails=_flatten(bm,region,flip)
            mark(rails)
            if mode=='refuse':
                steps=segments if cuts is None else cuts+1
                require(type(steps) is int and 2<=steps<=24 and .05<=tension<=2,'段数或张力超限')
                shade=True if smooth is None and cuts is None else smooth
                _blend(bm,flat,rows,normals,rails,steps,tension,cuts is not None,shade)
                params.update(segments=steps,tension=tension)
        elif mode=='width':
            require(.01<=factor<=10 and factor!=1,'宽度倍率需在 0.01 到 10 之间，且不能为 1')
            rows,normals,_=_checked(region,flip)
            for row in rows:
                apex=_apex(row,normals)
                for v in row:
                    v.co=apex+(v.co-apex)*factor
            params.update(factor=factor)
        elif mode=='resample':
            rows,_,_=_checked(region,flip)
            require(len(rows[0])>=3,'截面没有中间点')
            for row in rows:
                points=[v.co.copy() for v in row]
                lengths=[0.]
                for a,b in zip(points,points[1:]):
                    require((b-a).length>1e-9,'截面存在重合点')
                    lengths.append(lengths[-1]+(b-a).length)
                k=1
                for i,v in enumerate(row[1:-1],1):
                    d=lengths[-1]*i/(len(row)-1)
                    while lengths[k]<d:
                        k+=1
                    v.co=points[k-1].lerp(points[k],(d-lengths[k-1])/(lengths[k]-lengths[k-1]))
        else:
            raise ValueError('未知面带操作')
        return params
    return mesh_trial.trial(ctx,obj,apply,closed)


def perimeter(ctx,obj,faces,width=.02,closed=True):
    ids=sorted(set(faces))
    require(math.isfinite(width) and width>0,'请输入正宽度')
    def apply(bm):
        region=patch(bm,ids)
        border=[e for f in region for e in f.edges if sum(g in region for g in e.link_faces)==1]
        require(border and all(e.is_manifold for e in border),'需要具有完整边界的局部面选区')
        require(width*2<min(e.calc_length() for e in border),'宽度过大，请减小内插宽度')
        new=bmesh.ops.inset_region(bm,faces=list(region),thickness=width,depth=0,
                                   use_even_offset=True,use_boundary=True)
        require(new['faces'],'未生成环线')
        return dict(kind='perimeter',faces=ids,width=width,added_faces=len(new['faces']))
    return mesh_trial.trial(ctx,obj,apply,closed)


class MR_OT_band(LocalTool,bpy.types.Operator):
    bl_idname='mrelay.band_edit'
    bl_label='MRelay · 面带编辑'
    operation=staticmethod(band_edit)
    mode: bpy.props.EnumProperty(name='操作',items=[
        ('unfuse','拆回斜面','保留两侧边界'),('refuse','重新融合','重新采样过渡曲面'),
        ('unbevel','还原锐边','去除倒角或斜面'),('width','改变宽度','按原截面缩放'),
        ('resample','截面均布','按弧长重排截面点')])
    flip: bpy.props.BoolProperty(name='交换截面方向')
    factor: bpy.props.FloatProperty(name='倍率',default=.8,min=.01,max=10)
    segments: bpy.props.IntProperty(name='段数',default=4,min=2,max=24)
    tension: bpy.props.FloatProperty(name='张力',default=1,min=.05,max=2)

    def draw(self,ctx):
        self.layout.prop(self,'mode')
        self.layout.prop(self,'flip')
        if self.mode=='width':
            self.layout.prop(self,'factor')
        if self.mode=='refuse':
            self.layout.prop(self,'segments')
            self.layout.prop(self,'tension')


class MR_OT_perimeter(LocalTool,bpy.types.Operator):
    bl_idname='mrelay.perimeter'
    bl_label='MRelay · 内侧支撑环线'
    operation=staticmethod(perimeter)
    width: bpy.props.FloatProperty(name='内插宽度',default=.02,min=.000001,subtype='DISTANCE')



def mirror_half(ctx,obj,faces=None,direction='NEGATIVE_X',distance=.00001,closed=True,uv_offset=(0,0),clear_sharps=False,fix_center=True):
    """Symmetrize the whole active object about its local origin."""
    require(direction in {sign+'_'+axis for sign in ('NEGATIVE','POSITIVE') for axis in 'XYZ'},'无效对称轴')
    require(0<=distance<1,'无效合并距离')
    def apply(bm):
        axis='XYZ'.index(direction[-1])
        coords=[v.co[axis] for v in bm.verts]
        require(coords and min(coords)<-distance and max(coords)>distance,'网格须跨越局部对称平面')
        require(len(uv_offset)==2 and all(map(math.isfinite,uv_offset)),'无效 UV 偏移')
        scope=list(bm.verts)+list(bm.edges)+list(bm.faces)
        if faces is not None:
            selected=patch(bm,sorted(set(faces)))
            scope=list(selected)+list({v for f in selected for v in f.verts})+list({e for f in selected for e in f.edges})
        outside=set(bm.faces)-{f for f in scope if isinstance(f,bmesh.types.BMFace)}
        bmesh.ops.symmetrize(bm,input=scope,
                             direction=('-' if direction.startswith('NEGATIVE') else '')+direction[-1],dist=distance)
        from mathutils import Vector
        sign=1 if direction.startswith('NEGATIVE') else -1
        for f in bm.faces:
            if f in outside:continue
            if fix_center:
                for v in f.verts:
                    if abs(v.co[axis])<=distance:
                        v.co[axis]=0.
            if f.calc_center_median()[axis]*sign>0:
                for e in f.edges:
                    if clear_sharps:e.smooth=True
                for uv in bm.loops.layers.uv.values():
                    for loop in f.loops:
                        loop[uv].uv+=Vector(uv_offset)
        return dict(kind='symmetrize',direction=direction,distance=distance,scope='whole_object' if faces is None else 'faces')
    return mesh_trial.trial(ctx,obj,apply,closed)


PREFIX='_mr_saved_mesh_'

def snapshots(obj):
    return {key[len(PREFIX):]:dict(vertices=len(obj[key].vertices),faces=len(obj[key].polygons))
            for key in obj.keys() if key.startswith(PREFIX) and isinstance(obj[key],bpy.types.Mesh)}


def snapshot(obj,name,action='save'):
    mesh_trial.validate(obj)
    name=name.strip()
    require(name and len(name.encode('utf8'))<=44,'名称不能为空或超过 44 字节')
    key=PREFIX+name
    if action=='save':
        require(key not in obj,'同名快照已存在，请换名')
        saved=obj.data.copy()
        saved.use_fake_user=False
        obj[key]=saved
    else:
        require(name in snapshots(obj),'没有该快照')
        if action=='restore':
            current=obj.data
            obj.data=obj[key].copy()
            obj[mesh_trial.STASH]=current.copy() if current.users else current
        elif action=='drop':
            saved=obj[key]
            del obj[key]
            if not saved.users:
                bpy.data.meshes.remove(saved)
        else:
            raise ValueError('未知快照操作')
    return snapshots(obj)


class MR_OT_named_mesh(bpy.types.Operator):
    bl_idname='mrelay.named_mesh'
    bl_label='MRelay · 命名网格快照'
    bl_options={'REGISTER','UNDO'}
    action: bpy.props.EnumProperty(name='操作',items=[
        ('save','保存',''),('restore','恢复','保留现有网格到上一步'),('drop','移除指定快照','')])
    name: bpy.props.StringProperty(name='快照名称',default='A')

    def invoke(self,ctx,event):
        if not ctx.object:
            return {'CANCELLED'}
        return ctx.window_manager.invoke_props_dialog(self)

    def draw(self,ctx):
        self.layout.prop(self,'action')
        self.layout.prop(self,'name')
        for key,info in snapshots(ctx.object).items():
            self.layout.label(text=f"{key} · {info['vertices']} 点 · {info['faces']} 面")

    def execute(self,ctx):
        try:
            snapshot(ctx.object,self.name,self.action)
        except ValueError as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class MR_OT_mirror_half(LocalTool,bpy.types.Operator):
    bl_idname='mrelay.mirror_half'
    bl_label='MRelay · 整体局部轴对称'
    operation=staticmethod(mirror_half)
    direction: bpy.props.EnumProperty(name='源侧 → 目标侧',items=[
        (sign+'_'+axis,src+axis+' → '+dst+axis,'')
        for axis in 'XYZ' for sign,src,dst in [('NEGATIVE','−','+'),('POSITIVE','+','−')]])
    distance: bpy.props.FloatProperty(name='合并距离',default=.00001,min=0,max=.99,precision=6)



class MR_OT_settings(bpy.types.Operator):
    bl_idname = 'mrelay.geometry_settings'
    bl_label = 'MRelay · 几何检查设置'
    enabled: bpy.props.BoolProperty(name='制作计划启用几何门禁')
    closed: bpy.props.BoolProperty(name='要求封闭网格',default=True)

    def invoke(self,ctx,event):
        cfg=ctx.window_manager.mr_run
        self.enabled,self.closed=cfg.mesh_gate,cfg.mesh_closed
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self,ctx):
        cfg=ctx.window_manager.mr_run
        cfg.mesh_gate,cfg.mesh_closed=self.enabled,self.closed
        return {'FINISHED'}


classes=solids.classes+(geometry_gate.MR_OT_geometry,mesh_trial.MR_OT_trial_bevel,mesh_trial.MR_OT_swap_mesh,
         MR_OT_cleanup,MR_OT_fuse,MR_OT_rebuild,MR_OT_band,MR_OT_perimeter,MR_OT_named_mesh,MR_OT_mirror_half,MR_OT_settings)


def register():
    from . import art_ops, tablet, curve_modal, extra_mesh_modal, local_tools, desktop_ops, maintenance, canvases, last_tools, first_tools, shelf_ui
    curve_modal.register()
    extra_mesh_modal.register()
    tablet.register()
    art_ops.register()
    local_tools.register()
    desktop_ops.register()
    maintenance.register()
    canvases.register()
    last_tools.register()
    first_tools.register()
    shelf_ui.register()
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from . import art_ops, tablet, curve_modal, extra_mesh_modal, local_tools, desktop_ops, maintenance, canvases, last_tools, first_tools, shelf_ui
    curve_modal.unregister()
    extra_mesh_modal.unregister()
    tablet.unregister()
    shelf_ui.unregister()
    first_tools.unregister()
    last_tools.unregister()
    canvases.unregister()
    maintenance.unregister()
    desktop_ops.unregister()
    local_tools.unregister()
    art_ops.unregister()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
