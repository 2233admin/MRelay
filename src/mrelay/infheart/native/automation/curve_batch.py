# SPDX-License-Identifier: GPL-3.0-only
"""Curve actions operating on several spline selections as one transaction."""
import math
from dataclasses import dataclass, replace
import bpy
from mathutils import Matrix, Vector
from .curve_helpers import curve_clip,curve_simplify,curve_blend_attrs
def check(test,message):
    if not test:
        raise ValueError(message)


@dataclass
class Control:
    co: Vector
    radius: float
    tilt: float
    weight: float
    softbody: float
    selected: bool
    hidden: bool
    handles: tuple = ()


def _mix(a,b,t):
    return Control(a.co.lerp(b.co,t),a.radius+(b.radius-a.radius)*t,
                   a.tilt+(b.tilt-a.tilt)*t,a.weight+(b.weight-a.weight)*t,
                   a.softbody+(b.softbody-a.softbody)*t,True,False)


def _collect(data):
    rows=[]
    for s in data.splines:
        if s.type=='BEZIER':
            points=[Control(p.co.copy(),p.radius,p.tilt,1.,p.weight_softbody,p.select_control_point,p.hide,
                     (p.handle_left-p.co,p.handle_right-p.co,p.handle_left_type,p.handle_right_type,
                      p.select_left_handle,p.select_right_handle)) for p in s.bezier_points]
        else:
            points=[Control(p.co.xyz.copy(),p.radius,p.tilt,p.co.w,p.weight_softbody,p.select,p.hide) for p in s.points]
        rows.append(dict(type=s.type,cyclic=s.use_cyclic_u,
                         order=s.order_u,endpoint=s.use_endpoint_u,bezier=s.use_bezier_u,
                         attrs={k:getattr(s,k) for k in ('use_smooth','material_index','resolution_u',
                             'tilt_interpolation','radius_interpolation') if hasattr(s,k)},
                         pts=points))
    return rows


def _write(data,rows):
    check(rows and sum(len(r['pts']) for r in rows)<=10000,'Empty or oversized edit')
    data.splines.clear()
    for row in rows:
        pts=row['pts']
        check(len(pts)>=(3 if row['cyclic'] else 2 if row['type']=='NURBS' else 1),'Too few controls')
        s=data.splines.new(row['type'])
        controls=s.bezier_points if s.type=='BEZIER' else s.points
        controls.add(len(pts)-1)
        for v,p in zip(controls,pts):
            check(all(math.isfinite(x) for x in (*p.co,p.radius,p.tilt,p.weight,p.softbody)),'Nonfinite value')
            if s.type=='BEZIER':
                left,right,lt,rt,ls,rs=p.handles
                v.handle_left_type=v.handle_right_type='FREE'
                v.co=p.co
                v.handle_left,v.handle_right=p.co+left,p.co+right
                v.handle_left_type,v.handle_right_type=lt,rt
                v.select_control_point,v.select_left_handle,v.select_right_handle=p.selected,ls,rs
            else:
                v.co=(*p.co,p.weight)
                v.select=p.selected
            v.radius,v.tilt,v.weight_softbody=p.radius,p.tilt,p.softbody
            v.hide=p.hidden
        for k,value in row['attrs'].items():
            setattr(s,k,value)
        s.use_cyclic_u=row['cyclic']
        if s.type=='NURBS':
            s.order_u=min(row['order'],len(pts))
            s.use_endpoint_u=row['endpoint']
            s.use_bezier_u=row['bezier']


def _bridge(rows,selection,method):
    check(len(selection)==2 and method in ('last','center'),'Choose endpoint runs of two splines')
    fragments=[]
    picked=[]
    for side,(index,ids) in enumerate(selection.items()):
        row=rows[index]
        pts=row['pts']
        check(not row['cyclic'] and sorted(ids)==list(range(min(ids),max(ids)+1)),
              'Select contiguous endpoint controls on open splines')
        check(min(ids)==0 or max(ids)==len(pts)-1,'Select at least one end')
        picked.extend(pts[i] for i in ids)
        if min(ids)==0:
            fragment=pts[max(ids)+1:]
            if not side:
                fragment=fragment[::-1]
        else:
            fragment=pts[:min(ids)]
            if side:
                fragment=fragment[::-1]
        fragments.append(fragment)
    merged=picked[-1]
    if method=='center':
        merged=picked[0]
        for i,p in enumerate(picked[1:],2):
            merged=_mix(merged,p,1/i)
    i,j=selection
    check(rows[i]['type']==rows[j]['type'] and rows[i]['attrs']['material_index']==rows[j]['attrs']['material_index'],
          'Match spline types and material slots before joining')
    rows[i]['pts']=fragments[0]+[merged]+fragments[1]
    rows.pop(j)


def _mirror(row,mat,index,sign,tol):
    pts=row['pts']
    values=[(mat@p.co)[index] for p in pts]
    if row['cyclic']:
        start=next((i for i,d in enumerate(values) if d*sign < -tol),None)
        check(start is not None,'Closed loop must cross symmetry plane')
        values=values[start:]+values[:start+1]
        pts=pts[start:]+pts[:start+1]
    half=[_mix(pts[i],pts[j],t) if i!=j else replace(pts[i]) for i,j,t in curve_clip(values,sign>0,tol)]
    inv=mat.inverted()
    def on_plane(p):
        return abs((mat@p.co)[index])<=tol+1e-7
    check(len(half)>1 and any(not on_plane(p) for p in half),'No surviving half')
    if on_plane(half[0]) and not on_plane(half[-1]):
        half.reverse()
    check(on_plane(half[-1]),'Spline must reach the symmetry plane')
    close=on_plane(half[0])
    for p in half:
        if on_plane(p):
            v=mat@p.co
            v[index]=0
            p.co=inv@v
    mirrored=[]
    for p in reversed(half[int(close):-1]):
        v=mat@p.co
        v[index]*=-1
        mirrored.append(replace(p,co=inv@v,tilt=-p.tilt))
    row['pts']=half+mirrored
    row['cyclic']=close


_ROUND_KEY='_mr_round_controls'


def _controls(pts):
    return [[list(p.co),p.radius,p.tilt,p.weight,p.softbody,p.hidden,
             list(p.handles[0]),list(p.handles[1]),*p.handles[2:4]] for p in pts]


def _signature(pts):
    import hashlib
    return hashlib.sha256(repr(_controls(pts)).encode()).hexdigest()


def _recreate(record,ids,pts,closed):
    starts=[j+k for k,j in enumerate(record['ids'])]
    pairs={j+off for j in starts for off in (0,1)}
    if set(ids)!=pairs or record['closed']!=closed or record['signature']!=_signature(pts):
        return None
    controls=[Control(Vector(co),r,t,w,s,j in record['ids'],hidden,
                      (Vector(l),Vector(h),lt,rt,j in record['ids'],j in record['ids']))
              for j,(co,r,t,w,s,hidden,l,h,lt,rt) in enumerate(record['before'])]
    return controls,record['ids']


def curve_batch(ctx,target,action,selection=None,space='local',axis='X',method='center',
                value=None,sign=1,tolerance=1e-5,kind='NURBS',factor=.25,
                radius=None,tilt=None,thickness=None,extrusion=None,twist=None,twist_smooth=None):
    """Use {spline_id:[point_ids]} or existing Blender selection, excluding hidden points."""
    from .curve_ops import lookup,result,_KEY
    obj=lookup(ctx,target)
    data=obj.data
    import json
    history=json.loads(data.get(_ROUND_KEY,'{}')) if action in ('round','restore','reshape') else {}
    changed=set()
    rows=_collect(data)
    if selection is None:
        selection={i:[j for j,p in enumerate(r['pts']) if p.selected and not p.hidden] for i,r in enumerate(rows)}
        selection={i:ids for i,ids in selection.items() if ids}
    else:
        selection={int(i):list(ids) for i,ids in selection.items()}
    check(selection or action in ('cleanup','style'),'Select control points')
    check(space in ('local','world','cursor') and axis in ('X','Y','Z'),'Invalid transform')
    check(math.isfinite(tolerance) and tolerance>=0,'Invalid tolerance')
    mat={'local':Matrix.Identity(4),'world':obj.matrix_world,
         'cursor':ctx.scene.cursor.matrix.inverted()@obj.matrix_world}[space]
    inv=mat.inverted()
    k='XYZ'.index(axis)
    chosen=[]
    if any(row['type']=='BEZIER' for row in rows):
        check(action in ('align','slide','slide_arc','interpolate','style','smooth','round','restore','reshape'),
              'Unsupported action on mixed Bézier data')
    for i,ids in selection.items():
        check(0<=i<len(rows) and ids and len(ids)==len(set(ids)),'Invalid selection')
        pts=rows[i]['pts']
        check(all(type(j)==int and 0<=j<len(pts) and not pts[j].hidden for j in ids),'Invalid or hidden point')
        chosen.extend(pts[j] for j in ids)
    if action=='style':
        check(method in ('center','set','add','multiply'),'Invalid style mode')
        check(any(x is not None for x in (radius,tilt,thickness,extrusion,twist,twist_smooth)),'Empty style')
        check(chosen or radius is None and tilt is None,'Select controls for radius and tilt')
        for p in chosen:
            for attr,change in [('radius',radius),('tilt',tilt)]:
                if change is not None:
                    old=getattr(p,attr)
                    new=old+change if method=='add' else old*change if method=='multiply' else change
                    check(math.isfinite(new) and (attr!='radius' or new>=0),'Invalid width or tilt')
                    setattr(p,attr,new)
    elif action=='align':
        levels=[(mat@p.co)[k] for p in chosen]
        options={'last':levels[-1],'center':sum(levels)/len(levels),'min':min(levels),
                 'max':max(levels),'origin':0.,'bounds':(max(levels)+min(levels))/2}
        check(value is not None or method in options,'Invalid alignment')
        plane=options[method] if value is None else value
        for p in chosen:
            vec=mat@p.co
            vec[k]=plane
            p.co=inv@vec
    elif action=='merge':
        _bridge(rows,selection,method)
    elif action=='cleanup':
        kept=[]
        for row in rows:
            pts=row['pts']
            if any(p.hidden for p in pts):
                kept.append(row)
                continue
            ids=curve_simplify([tuple(p.co) for p in pts],tolerance,row['cyclic'])
            if len(ids)>=(3 if row['cyclic'] else 2):
                row['pts']=[pts[i] for i in ids]
                kept.append(row)
        rows=kept
    else:
        for i,ids in selection.items():
            row=rows[i]
            pts=row['pts']
            if action in ('round','restore','reshape'):
                from .curve_round import bezier_round
                check(row['type']=='BEZIER','Select Bézier splines')
                record=history.pop(str(i),None)
                old=_recreate(record,ids,pts,row['cyclic']) if record and action!='round' else None
                if old and action=='restore':
                    row['pts']=old[0]
                    continue
                if old:
                    pts,ids=old
                if action=='round' or old:
                    history[str(i)]=dict(ids=sorted(ids),closed=row['cyclic'],before=_controls(pts))
                    changed.add(i)
                row['pts']=bezier_round(pts,ids,row['cyclic'],'round' if old else action,.1 if radius is None else radius)
            elif action=='interpolate':
                check(len(ids)>1,'Select at least two points')
                seq=[pts[j] for j in ids]
                vals=curve_blend_attrs([tuple(mat@p.co) for p in seq],(seq[0].radius,seq[-1].radius),
                                       (seq[0].tilt,seq[-1].tilt))
                for p,(radius,tilt) in zip(seq,vals):
                    p.radius,p.tilt=radius,tilt
            elif action=='smooth':
                check(0<factor<=1,'Smooth strength must be in (0,1]')
                updates=[]
                for j in ids:
                    if not row['cyclic'] and j in (0,len(pts)-1):
                        continue
                    a,b,c=pts[j-1].co,pts[j].co,pts[(j+1)%len(pts)].co
                    left,right=(b-a).length,(b-c).length
                    if left+right>1e-8:
                        goal=a.lerp(c,left/(left+right))
                        updates.append((j,b.lerp(goal,factor)))
                for j,new in updates:
                    pts[j].co=new
            elif action in ('slide','slide_arc'):
                check(0<abs(factor)<1,'Invalid slide distance')
                targets=[]
                for j in ids:
                    dest=j+(1 if factor>0 else -1)
                    check(row['cyclic'] or 0<=dest<len(pts),'Slide beyond endpoint')
                    if action=='slide_arc' and row['type']=='BEZIER':
                        from .curve_round import slide_arc
                        targets.append(slide_arc(pts[j],pts[dest%len(pts)],factor))
                    else:
                        targets.append(pts[j].co.lerp(pts[dest%len(pts)].co,abs(factor)))
                for j,co in zip(ids,targets):
                    pts[j].co=co
            elif action=='symmetrize':
                check(sign in (-1,1),'Choose positive or negative source')
                check(not any(p.hidden for p in pts),'Unhide controls before mirroring')
                _mirror(row,mat,k,sign,tolerance)
            elif action=='convert':
                check(kind in ('NURBS','POLY'),'Invalid spline type')
                row.update(type=kind,order=2,endpoint=True,bezier=False)
            else:
                raise ValueError('Unknown batch operation')
    candidate=data.copy()
    candidate.use_fake_user=False
    try:
        if action in ('align','slide','slide_arc','interpolate','style','smooth'):
            for i,ids in selection.items():
                s=candidate.splines[i]
                for j in ids:
                    p=rows[i]['pts'][j]
                    if s.type=='BEZIER':
                        v=s.bezier_points[j]
                        if action not in ('style','interpolate'):
                            v.co=p.co
                            v.handle_left=p.co+p.handles[0]
                            v.handle_right=p.co+p.handles[1]
                    else:
                        v=s.points[j]
                        v.co=(*p.co,p.weight)
                    check(all(map(math.isfinite,(*p.co,p.radius,p.tilt))),'Invalid control')
                    v.radius,v.tilt=p.radius,p.tilt
            if action=='style':
                if twist is not None:
                    check(twist in ('Z_UP','MINIMUM','TANGENT'),'Invalid twist mode')
                    candidate.twist_mode=twist
                for attr,setting in [('bevel_depth',thickness),('extrude',extrusion),('twist_smooth',twist_smooth)]:
                    if setting is not None:
                        check(math.isfinite(setting) and setting>=0,'Invalid curve setting')
                        setattr(candidate,attr,setting)
        else:
            _write(candidate,rows)
            if data.splines.active:
                index=list(data.splines).index(data.splines.active)
                if index<len(candidate.splines):
                    candidate.splines.active=candidate.splines[index]
        if action in ('round','restore','reshape'):
            if changed:
                final=_collect(candidate)
                for index in changed:
                    history[str(index)]['signature']=_signature(final[index]['pts'])
            candidate[_ROUND_KEY]=json.dumps(history,separators=(',',':'))
        obj.data=candidate
        obj[_KEY]=data.copy() if data.users else data
    except Exception:
        obj.data=data
        if not candidate.users:
            bpy.data.curves.remove(candidate)
        raise
    return result(obj,'batch_'+action)
