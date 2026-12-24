# SPDX-License-Identifier: GPL-3.0-only
"""Transactional editing of static Blender POLY/NURBS control cages."""
import bpy
import math
from mathutils import Vector, Matrix
from .curve_math import curve_split, curve_groups, blend, intersection, spacepath, reducepath
from .kernels.fillet import fillet

_KEY='_mrelay_curve_backup'


def check(test,reason):
    if not test:
        raise ValueError(reason)


def point(xyz,r=1.,t=0.,w=1.):
    v=Vector(xyz)
    check(len(v)==3 and all(map(math.isfinite,(*v,r,t,w))) and r>=0 and w>0,'Invalid curve point')
    return v,r,t,w


def mix(a,b,f):
    return tuple(x+(y-x)*f for x,y in zip(a,b))


def result(obj,action):
    return dict(passed=True,issues=[],geometry_checked=False,
                operation=dict(kind='curve_'+action,object=obj.name,
                               counts=[len(s.bezier_points) if s.type=='BEZIER' else len(s.points) for s in obj.data.splines]))


def curve_start(ctx,name='Path',points=None):
    """Place object origin at cursor. Input positions are local to that origin."""
    check(ctx.mode=='OBJECT','Object mode required')
    pts=[point(p) for p in ([(0,0,0)] if points is None else points)]
    check(1<=len(pts)<=10000,'Invalid point count')
    data=bpy.data.curves.new(name,'CURVE')
    obj=None
    try:
        data.dimensions='3D'
        s=data.splines.new('POLY')
        s.points.add(len(pts)-1)
        for v,p in zip(s.points,pts):
            v.co=(*p[0],1)
        obj=bpy.data.objects.new(name,data)
        obj.location=ctx.scene.cursor.location
        ctx.collection.objects.link(obj)
        ctx.view_layer.update()
        return result(obj,'start')
    except Exception:
        if obj:
            bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.curves.remove(data)
        raise


def lookup(ctx,target):
    obj=ctx.view_layer.objects.get(target)
    check(ctx.mode=='OBJECT' and obj and obj.type=='CURVE' and obj.is_editable,'Editable curve required')
    check(not obj.data.shape_keys and not obj.data.animation_data and not obj.vertex_groups,
          'Static, unweighted curves required')
    return obj


def curve_swap(ctx,target,action='swap',label=''):
    obj=lookup(ctx,target)
    if action!='swap':
        prefix='_mrelay_curve_save_'
        matrices='_mrelay_curve_basis_'
        check(action in ('store','restore','drop','list'),'Invalid checkpoint action')
        if action!='list':
            check(isinstance(label,str) and label.strip() and len(label.encode())<=38,'Invalid checkpoint name')
            key=prefix+label
            basis=matrices+label
            if action=='store':
                check(key not in obj,'Checkpoint already exists')
                check(sum(k.startswith(prefix) for k in obj.keys())<32,'Too many checkpoints')
                obj[basis]=[float(c) for row in obj.matrix_basis for c in row]
                obj[key]=obj.data.copy()
                obj[key].use_fake_user=False
            else:
                saved=obj.get(key)
                check(isinstance(saved,bpy.types.Curve) and basis in obj,'Checkpoint not found')
                if action=='restore':
                    check(not obj.constraints and not obj.animation_data,'Cannot restore driven transforms')
                    values=list(obj[basis])
                    check(len(values)==16 and all(map(math.isfinite,values)),'Invalid checkpoint transform')
                    mat=Matrix([values[i:i+4] for i in range(0,16,4)])
                    current=obj.data
                    obj.data=saved.copy()
                    obj.matrix_basis=mat
                    obj[_KEY]=current.copy() if current.users else current
                    ctx.view_layer.update()
                else:
                    del obj[key]
                    del obj[basis]
                    if saved.users==0:
                        bpy.data.curves.remove(saved)
        report=result(obj,'checkpoint_'+action)
        report['operation']['labels']=sorted(k[len(prefix):] for k in obj.keys() if k.startswith(prefix))
        return report
    old=obj.get(_KEY)
    check(isinstance(old,bpy.types.Curve),'Missing curve snapshot')
    current=obj.data
    obj.data=old
    obj[_KEY]=current
    return result(obj,'swap')


def _corners(pts,indices,radius,trim,tension,segments,cyclic):
    n=len(pts)
    check(indices and type(segments)==int and 1<=segments<=256 and len(indices)*segments+n<=10000,'Invalid corner count')
    corners={}
    for i in indices:
        check(cyclic or 0<i<n-1,'Open endpoints cannot be rounded')
        a,b,c=pts[i-1][0],pts[i][0],pts[(i+1)%n][0]
        check((a-b).cross(c-b).length>1e-9,'Collinear corner')
        coords=(fillet(a,b,c,radius,segments) if trim is None else blend(a,b,c,trim,tension,segments+1))
        corners[i]=[point(x,*pts[i][1:]) for x in coords]
    groups=[corners.get(i,[p]) for i,p in enumerate(pts)]
    for j in range(n if cyclic else n-1):
        k=(j+1)%n
        check((groups[k][0][0]-groups[j][-1][0]).dot(pts[k][0]-pts[j][0])>1e-12,'Corner trims overlap')
    return [p for g in groups for p in g]


def _islands(pts,ids,closed,mode,radius,trim,tension,segments):
    """Restore the tangent intersections of selected runs before changing the profile."""
    n=len(pts)
    check(ids and all(0<=i<n for i in ids),'Select control points')
    if mode=='round':
        corners=sorted(ids)
        cage=pts
    else:
        check(mode in ('restore','reshape'),'Expected round, reshape or restore')
        runs=curve_groups(n,ids,closed)
        cage=[]
        corners=[]
        run_by_start={r[0]:r for r in runs}
        chosen=set(ids)
        for i,p in enumerate(pts):
            if i not in chosen:
                cage.append(p)
            elif i in run_by_start:
                r=run_by_start[i]
                a,b=r[0],r[-1]
                check(closed or (a>0 and b+1<n),'Cannot infer tangents at open endpoints')
                if len(r)>1:
                    start=pts[a-1][0]
                    end=pts[(b+1)%n][0]
                    v=intersection(start,pts[a][0],end,pts[b][0])
                    for anchor,tangent in ((start,pts[a][0]),(end,pts[b][0])):
                        d=tangent-anchor
                        check((v-anchor).dot(d)>d.length_squared-1e-7,'Diverging tangents')
                    p=point(v,*mix(pts[a],pts[b],.5)[1:])
                else:
                    check(mode=='reshape','Select the full blend including both ends')
                corners.append(len(cage))
                cage.append(p)
    check(len(cage)>=3,'Insufficient surviving corners')
    if mode=='restore':
        return cage,set(corners)
    rounded=_corners(cage,corners,radius,trim,tension,segments,closed)
    selected=set()
    for j,index in enumerate(corners):
        begin=index+j*segments
        selected.update(range(begin,begin+segments+1))
    return rounded,selected


def curve_edit(ctx,target,action,spline=0,indices=(),other=None,positions=(),
               radius=.1,trim=None,tension=.55,segments=8,factor=.5,axis='X',space='local',
               value=None,thickness=None,extrusion=None,resolution=None,cyclic=None,
               tolerance=.00001,kind=None,method='center',tilt=None,islands=None,profile='round'):
    """Operate on zero-based control points. Use indices in selection order."""
    obj=lookup(ctx,target)
    data=obj.data
    rows=[]
    for s in data.splines:
        check(s.type in ('POLY','NURBS'),'POLY or NURBS required')
        rows.append(dict(selected={i for i,p in enumerate(s.points) if p.select},hidden={i for i,p in enumerate(s.points) if p.hide},kind=s.type,order=s.order_u,material=s.material_index,
            smooth=s.use_smooth,endpoint=s.use_endpoint_u,cyclic=s.use_cyclic_u,
            resolution=s.resolution_u,bezier=s.use_bezier_u,
            points=[point(p.co.xyz,p.radius,p.tilt,p.co.w) for p in s.points]))
    if action=='add':
        rows.append(dict(kind='POLY',order=2,material=0,smooth=True,endpoint=True,
                     cyclic=False,resolution=12,bezier=False,points=[point(v) for v in positions]))
        spline=len(rows)-1
    check(0<=spline<len(rows),'Invalid spline index')
    row=rows[spline]
    pts=row['points']
    n=len(pts)
    ids=list(indices)
    check(len(set(ids))==len(ids) and all(type(i)==int and 0<=i<n for i in ids),'Invalid indices')
    check(method in ('center','last'),'Invalid merge method')
    check(math.isfinite(tolerance) and tolerance>=0,'Invalid tolerance')
    closed=row['cyclic']
    if action=='islands':
        check(islands,'Pass a mapping of spline IDs to point lists')
        for raw,indices in islands.items():
            ix=int(raw)
            check(0<=ix<len(rows),'Invalid spline ID')
            r=rows[ix]
            check(not r['hidden'],'Unhide selected splines before rounding')
            r['points'],r['selected']=_islands(r['points'],indices,r['cyclic'],profile,radius,trim,tension,segments)
        pts=row['points']
    elif action in ('add','style'):
        pass
    elif action=='extend':
        check(not closed and positions,'Expected new control points')
        pts.extend(point(v) for v in positions)
    elif action=='blend':
        pts=_corners(pts,ids,radius,trim,tension,segments,closed)
    elif action in ('unblend','reblend'):
        check(len(ids)==2 and 0<ids[0]<ids[1]<n-1,'Choose first and last point of an interior blend')
        i,j=ids
        corner=intersection(pts[i-1][0],pts[i][0],pts[j+1][0],pts[j][0])
        pts=pts[:i]+[point(corner,*pts[i][1:])]+pts[j+1:]
        if action=='reblend':
            pts=_corners(pts,[i],radius,trim,tension,segments,closed)
    elif action in ('align','mirror'):
        check(axis in ('X','Y','Z') and space in ('local','world','cursor'),'Invalid coordinate frame')
        mat={'world':obj.matrix_world,'local':Matrix.Identity(4),
             'cursor':ctx.scene.cursor.matrix.inverted()@obj.matrix_world}[space]
        inv=mat.inverted()
        k='XYZ'.index(axis)
        subset=ids or list(range(n))
        transformed=[mat@pts[i][0] for i in subset]
        plane=value if value is not None else (sum(p[k] for p in transformed)/len(subset) if action=='align' else 0.)
        for i,v in zip(subset,transformed):
            v[k]=plane if action=='align' else 2*plane-v[k]
            pts[i]=point(inv@v,*pts[i][1:])
        if action=='mirror':
            check(not ids and not closed,'Mirror requires a complete open half spline')
            original=[point(p.co.xyz,p.radius,p.tilt,p.co.w) for p in data.splines[spline].points]
            pts=original+list(reversed(pts[:-1] if (pts[-1][0]-original[-1][0]).length<=tolerance else pts))
            if (pts[-1][0]-pts[0][0]).length<=tolerance:
                pts.pop()
                row['cyclic']=True
    elif action in ('slide','knife'):
        check(len(ids)==1 and -1<factor<1 and factor!=0,'Choose one point and a signed fraction')
        i=ids[0]
        j=i+(1 if factor>0 else -1)
        check(closed or 0<=j<n,'Missing segment')
        p=mix(pts[i],pts[j%n],abs(factor))
        if action=='slide':
            pts[i]=p
        else:
            pts.insert(i+int(factor>0),p)
    elif action=='split':
        check(ids and not closed and min(ids)>0 and max(ids)<n-1,'Select interior cuts of an open spline')
        cuts=[0]+sorted(ids)+[n-1]
        parts=[pts[i:j+1] for i,j in zip(cuts,cuts[1:])]
        pts=parts[0]
        rows[spline+1:spline+1]=[dict(row,points=p) for p in parts[1:]]
    elif action in ('join','bridge'):
        check(other is not None and 0<=other<len(rows) and other!=spline and not closed and not rows[other]['cyclic'],'Two open splines required')
        tail=rows.pop(other)['points']
        if ids and ids[0]==0:
            pts.reverse()
        if (pts[-1][0]-tail[-1][0]).length<(pts[-1][0]-tail[0][0]).length:
            tail=tail[::-1]
        if action=='bridge' or (pts[-1][0]-tail[0][0]).length<=tolerance:
            pts[-1]=tail[0] if method=='last' else mix(pts[-1],tail[0],.5)
            tail=tail[1:]
        pts+=tail
    elif action=='merge':
        check(len(ids)>1 and max(ids)-min(ids)+1==len(ids),'Choose contiguous points')
        merged=pts[ids[-1]]
        if method!='last':
            merged=pts[ids[0]]
            for k,i in enumerate(ids[1:],2):
                merged=mix(merged,pts[i],1/k)
        pts=pts[:min(ids)]+[merged]+pts[max(ids)+1:]
    elif action=='cleanup':
        clean=[]
        for p in pts:
            if not clean or (p[0]-clean[-1][0]).length>tolerance:
                clean.append(p)
        pts=clean
        if closed and len(pts)>1 and (pts[0][0]-pts[-1][0]).length<=tolerance:
            pts.pop()
        if len(pts)>2:
            pts=[pts[i] for i in reducepath([v[0] for v in pts],tolerance)]
        rows=[r for r in rows if r is row or len(r['points'])>1]
    elif action=='shuffle':
        check(len(ids)==1,'Choose the new start')
        pts=pts[ids[0]:]+pts[:ids[0]]
    elif action=='reverse':
        pts=[point(p,r,-t,w) for p,r,t,w in reversed(pts)]
    elif action=='interpolate':
        check(len(ids)==2 and ids[0]<ids[1],'Choose two ordered indices')
        i,j=ids
        for k in range(i+1,j):
            pts[k]=(pts[k][0],*mix(pts[i],pts[j],(k-i)/(j-i))[1:3],pts[k][3])
    elif action=='attributes':
        for i in ids or range(n):
            p,r,t,w=pts[i]
            pts[i]=point(p,radius,t if tilt is None else tilt,w)
    elif action=='resample':
        coords=spacepath([v[0] for v in pts],segments,closed) if 2<=segments<=10000 else []
        pts=[point(p,*pts[min(n-1,round(i*(n-1)/(segments-1)))][1:]) for i,p in enumerate(coords)]
    elif action=='convert':
        check(kind in ('POLY','NURBS'),'Invalid target spline type')
        row.update(kind=kind,endpoint=True,order=4,bezier=False)
    else:
        raise ValueError('Unknown curve action')
    row['points']=pts
    if cyclic is not None:
        row['cyclic']=bool(cyclic)
    check(sum(len(r['points']) for r in rows)<=10000,'Curve too dense')
    for r in rows:
        check(len(r['points'])>=(3 if r['cyclic'] else 2 if r['kind']=='NURBS' else 1),'Insufficient points')
        for p in r['points']:
            point(*p)
    candidate=data.copy()
    try:
        candidate.use_fake_user=False
        if thickness is not None:
            check(math.isfinite(thickness) and thickness>=0,'Invalid thickness')
            candidate.bevel_depth=thickness
        if extrusion is not None:
            check(math.isfinite(extrusion) and extrusion>=0,'Invalid extrusion')
            candidate.extrude=extrusion
        if resolution is not None:
            check(1<=resolution<=64,'Invalid resolution')
            candidate.resolution_u=resolution
            candidate.bevel_resolution=min(32,resolution)
            row['resolution']=resolution
        candidate.splines.clear()
        for r in rows:
            s=candidate.splines.new(r['kind'])
            s.points.add(len(r['points'])-1)
            for i,(v,(p,rad,t,w)) in enumerate(zip(s.points,r['points'])):
                if action in ('islands','style') or r is not row:
                    v.select=i in r.get('selected',())
                    v.hide=i in r.get('hidden',())
                v.co=(*p,w)
                v.radius,v.tilt=rad,t
            s.material_index=r['material']
            s.use_smooth=r['smooth']
            s.resolution_u=r['resolution']
            s.use_cyclic_u=r['cyclic']
            if s.type=='NURBS':
                s.order_u=min(r['order'],len(s.points))
                s.use_endpoint_u=r['endpoint']
                s.use_bezier_u=r['bezier']
        obj.data=candidate
        obj[_KEY]=data.copy() if data.users else data
    except Exception:
        obj.data=data
        if not candidate.users:
            bpy.data.curves.remove(candidate)
        raise
    return result(obj,action)


TOOLS={'curve_start':curve_start,'curve_edit':curve_edit,'curve_swap':curve_swap}

def curve_bezier(ctx,target,action,spline=0,indices=(),left=None,right=None,
                 left_type=None,right_type=None,offset=(0,0,0),segments=12,
                 radius=None,tilt=None,cyclic=None,factor=.5):
    """Edit native Bézier handles in local coordinates. Conversion preserves spline order."""
    from mathutils.geometry import interpolate_bezier
    obj=lookup(ctx,target)
    data=obj.data
    check(type(spline)==int and 0<=spline<len(data.splines),'Invalid spline')
    source=data.splines[spline]
    check(action in ('convert','sample','handles','move','attributes','reverse','cyclic','subdivide'),'Invalid Bezier action')
    if action=='convert':
        check(source.type in ('POLY','NURBS'),'Expected a POLY or NURBS control cage')
    else:
        check(source.type=='BEZIER','Expected a native BEZIER spline')
    ids=list(indices)
    kinds={'FREE','AUTO','ALIGNED','VECTOR'}
    for mode in (left_type,right_type):
        check(mode is None or mode in kinds,'Invalid handle type')
    count=len(source.bezier_points)
    check(type(segments)==int and 1<=segments<=512,'Invalid segment count')
    check(len(set(ids))==len(ids) and all(type(i)==int and 0<=i<count for i in ids),'Invalid indices')
    check(not (left is not None or right is not None) or len(ids)==1,'Explicit handles require one point')
    candidate=data.copy()
    try:
        candidate.use_fake_user=False
        dst=candidate.splines[spline]
        if action=='convert':
            src=list(source.points)
            if dst.type=='NURBS':
                dst.type='POLY'
            dst.type='BEZIER'
            check(len(dst.bezier_points)==len(src),'Blender changed control count during conversion')
            for pv,v in zip(dst.bezier_points,src):
                pv.co=v.co.xyz
                pv.radius=v.radius
                pv.tilt=v.tilt
                pv.handle_left_type=left_type or 'VECTOR'
                pv.handle_right_type=right_type or 'VECTOR'
        elif action in ('sample','reverse','subdivide'):
            bez=source.bezier_points
            closed=source.use_cyclic_u
            pairs=count if closed else count-1
            check(pairs>0,'Expected two or more points')
            def snapshot(p):
                return [p.co.copy(),p.handle_left.copy(),p.handle_right.copy(),
                        p.handle_left_type,p.handle_right_type,p.radius,p.tilt]
            if action=='sample':
                check(pairs*segments+1<=10000,'Too many samples')
                samples=[]
                for i in range(pairs):
                    a,b=bez[i],bez[(i+1)%count]
                    arc=interpolate_bezier(a.co,a.handle_right,b.handle_left,b.co,segments+1)
                    for j,v in enumerate(arc[:-1]):
                        t=j/segments
                        samples.append((v,a.radius+(b.radius-a.radius)*t,a.tilt+(b.tilt-a.tilt)*t))
                if not closed:
                    samples.append((bez[-1].co.copy(),bez[-1].radius,bez[-1].tilt))
                dst.type='POLY'
                check(len(dst.points)<=len(samples),'Conversion added points')
                dst.points.add(len(samples)-len(dst.points))
                for v,(co,r,t) in zip(dst.points,samples):
                    v.co=(*co,1)
                    v.radius,v.tilt=r,t
            else:
                records=[snapshot(v) for v in bez]
                if action=='reverse':
                    records=[[p,h2,h1,t2,t1,r,-t] for p,h1,h2,t1,t2,r,t in reversed(records)]
                else:
                    check(ids and max(ids)<pairs,'Choose valid Bézier segment starts')
                    split={}
                    for i in ids:
                        j=(i+1)%count
                        a,b=bez[i],bez[j]
                        check(0<factor<1,'Choose a fraction between zero and one')
                        left_curve,right_curve=curve_split(tuple(a.co),tuple(a.handle_right),
                                                           tuple(b.handle_left),tuple(b.co),factor)
                        records[i][2]=left_curve[1]
                        records[j][1]=right_curve[2]
                        for k in (i,j):
                            records[k][3:5]=['FREE','FREE']
                        split[i]=[left_curve[-1],left_curve[2],right_curve[1],'FREE','FREE',
                                  a.radius+(b.radius-a.radius)*factor,a.tilt+(b.tilt-a.tilt)*factor]
                    for i in sorted(split,reverse=True):
                        records.insert(i+1,split[i])
                    dst.bezier_points.add(len(split))
                for v,(co,l,r,lt,rt,rad,t) in zip(dst.bezier_points,records):
                    v.handle_left_type=v.handle_right_type='FREE'
                    v.co,v.handle_left,v.handle_right=co,l,r
                    v.handle_left_type,v.handle_right_type=lt,rt
                    v.radius,v.tilt=rad,t
        elif action=='cyclic':
            check(type(cyclic)==bool and (not cyclic or count>=3),'Invalid cyclic switch')
            dst.use_cyclic_u=cyclic
        else:
            check(ids,'Select points')
            for i in ids:
                v=dst.bezier_points[i]
                if action=='move':
                    d=point(offset)[0]
                    p=source.bezier_points[i]
                    v.co=p.co+d
                    v.handle_left=p.handle_left+d
                    v.handle_right=p.handle_right+d
                elif action=='handles':
                    if left_type is not None or left is not None:
                        v.handle_left_type=left_type or 'FREE'
                    if right_type is not None or right is not None:
                        v.handle_right_type=right_type or 'FREE'
                    if left is not None:
                        v.handle_left=point(left)[0]
                    if right is not None:
                        v.handle_right=point(right)[0]
                elif action=='attributes':
                    if radius is not None:
                        check(radius>=0 and math.isfinite(radius),'Invalid radius')
                        v.radius=radius
                    if tilt is not None:
                        check(math.isfinite(tilt),'Invalid tilt')
                        v.tilt=tilt
        obj.data=candidate
        obj[_KEY]=data.copy() if data.users else data
    except Exception:
        obj.data=data
        if not candidate.users:
            bpy.data.curves.remove(candidate)
        raise
    return result(obj,'bezier_'+action)


TOOLS['curve_bezier']=curve_bezier



from .curve_batch import curve_batch
TOOLS['curve_batch']=curve_batch
from .curve_eval import curve_evaluate
TOOLS['curve_evaluate']=curve_evaluate
