# SPDX-License-Identifier: GPL-3.0-only
"""Editable cubic fillets on vector and shaped segments."""
from dataclasses import replace
import math

from mathutils import Vector
from .curve_math import intersection


def _check(ok,reason):
    if not ok:
        raise ValueError(reason)


def bezier_round(pts,ids,closed,action,radius):
    n=len(pts)
    zero=Vector((0.,0.,0.))
    if action!='round':
        # Explicit paired endpoints make adjacent selected fillets unambiguous.
        consumed=set()
        starts={}
        for j in ids:
            p=pts[j]
            if p.handles[2:4]==('VECTOR','FREE'):
                k=(j+1)%n
                _check((closed or j+1<n) and k in ids and pts[k].handles[2:4]==('FREE','VECTOR'),
                       'Select both ends of the cubic fillet')
                q=pts[k]
                apex=intersection(p.co,p.co+p.handles[1].normalized(),q.co,q.co+q.handles[0].normalized())
                _check((apex-p.co).dot(p.handles[1])>0 and (apex-q.co).dot(q.handles[0])>0,
                       'Fillet tangents diverge')
                starts[j]=replace(p,co=apex,radius=(p.radius+q.radius)*.5,tilt=(p.tilt+q.tilt)*.5,
                                  softbody=(p.softbody+q.softbody)*.5,selected=True,
                                  handles=(zero,zero,'VECTOR','VECTOR',True,True))
                consumed.update((j,k))
        _check(consumed==set(ids),'Select complete vector fillet pairs')
        pts=[starts.get(i,p) for i,p in enumerate(pts) if i not in consumed or i in starts]
        restored={id(p) for p in starts.values()}
        ids=[i for i,p in enumerate(pts) if id(p) in restored]
        n=len(pts)
        if action=='restore':
            return pts
    _check(math.isfinite(radius) and radius>0,'Positive radius required')
    ids=set(ids)
    if any(pts[i-1].handles[3]!='VECTOR' or pts[(i+1)%n].handles[2]!='VECTOR' or
           pts[i].handles[2:4]!=('VECTOR','VECTOR') for i in ids):
        return _curved(pts,ids,closed,radius)
    groups=[]
    for j,p in enumerate(pts):
        if j not in ids:
            groups.append([replace(p,selected=False)])
            continue
        _check(closed or 0<j<n-1,'Cannot round open endpoints')
        left,right=pts[j-1],pts[(j+1)%n]
        _check(left.handles[3]=='VECTOR' and right.handles[2]=='VECTOR' and p.handles[2:4]==('VECTOR','VECTOR'),
               'Fillet requires straight vector handle segments')
        u,v=(left.co-p.co).normalized(),(right.co-p.co).normalized()
        _check(u.cross(v).length>1.e-6,'Collinear or coincident controls')
        angle=u.angle(v)
        trim=radius/math.tan(angle*.5)
        reach=4.*radius/3.*math.tan((math.pi-angle)*.25)
        groups.append([replace(p,co=p.co+u*trim,selected=True,handles=(zero,-u*reach,'VECTOR','FREE',True,True)),
                       replace(p,co=p.co+v*trim,selected=True,handles=(-v*reach,zero,'FREE','VECTOR',True,True))])
    for i in range(n if closed else n-1):
        j=(i+1)%n
        _check((groups[j][0].co-groups[i][-1].co).dot(pts[j].co-pts[i].co)>1.e-10,'Fillets overlap')
    return [p for group in groups for p in group]


def arc_param(ctrl, distance, fraction=False, tol=1e-6, max_iter=24):
    """
    Find parameter t in [0,1] on a cubic Bezier curve defined by ctrl
    such that the arc length from t=0 to t equals `distance`.
    ctrl: tuple/list of 4 mathutils.Vector control points.
    distance: non‑negative float, must not exceed total curve length.
    Returns t as a float.
    """
    # ----- input validation -----
    if not (isinstance(ctrl, (list, tuple)) and len(ctrl) == 4):
        raise ValueError("ctrl must be a sequence of 4 Vector points")
    if not all(hasattr(p, "length") for p in ctrl):
        raise ValueError("each control point must be a Vector")
    if not (isinstance(distance, (int, float)) and distance >= 0):
        raise ValueError("distance must be a non‑negative number")

    p0, p1, p2, p3 = ctrl

    def speed(t):
        """Speed = |B'(t)| of the cubic Bezier."""
        u = 1.0 - t
        term1 = (p1 - p0) * (u * u)
        term2 = (p2 - p1) * (2.0 * u * t)
        term3 = (p3 - p2) * (t * t)
        deriv = (term1 + term2 + term3) * 3.0
        return math.sqrt(deriv.dot(deriv))

    def simpson(f, a, b):
        m = (a + b) * 0.5
        return (b - a) / 6.0 * (f(a) + 4.0 * f(m) + f(b))

    def adaptive_simpson(f, a, b, eps, whole, depth):
        m = (a + b) * 0.5
        left = simpson(f, a, m)
        right = simpson(f, m, b)
        if depth <= 0 or abs(left + right - whole) <= 15 * eps:
            return left + right + (left + right - whole) / 15.0
        return (adaptive_simpson(f, a, m, eps * 0.5, left, depth - 1) +
                adaptive_simpson(f, m, b, eps * 0.5, right, depth - 1))

    def arc_length(t):
        """Arc length from 0 to t using adaptive Simpson."""
        whole = simpson(speed, 0.0, t)
        return adaptive_simpson(speed, 0.0, t, tol, whole, 9)

    total_len = arc_length(1.0)
    if fraction:
        distance *= total_len
    if distance > total_len + tol:
        raise ValueError(f"distance {distance} exceeds total curve length {total_len}")

    # ----- bisection to invert arc length -----
    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = (lo + hi) * 0.5
        cur_len = arc_length(mid)
        if abs(cur_len - distance) < tol:
            return mid
        if cur_len < distance:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def _split(c,t):
    a,b,c,d=c
    ab,bc,cd=a.lerp(b,t),b.lerp(c,t),c.lerp(d,t)
    left,right=ab.lerp(bc,t),bc.lerp(cd,t)
    mid=left.lerp(right,t)
    return (a,ab,left,mid),(mid,right,cd,d)


def slide_arc(a,b,factor):
    j=1 if factor>=0 else 0
    ctrl=(a.co,a.co+a.handles[j],b.co+b.handles[1-j],b.co)
    return _split(ctrl,arc_param(ctrl,abs(factor),fraction=True))[0][-1]


def _curved(pts,ids,closed,radius):
    n=len(pts)
    cuts={}
    groups=[]
    for i,p in enumerate(pts):
        touched=(i in ids or ((closed or i>0) and (i-1)%n in ids) or
                 ((closed or i<n-1) and (i+1)%n in ids))
        handles=(*p.handles[:2],'FREE','FREE',i in ids,i in ids) if touched else p.handles
        q=replace(p,selected=i in ids,handles=handles)
        groups.append([q])
        if i in ids:
            _check(closed or 0<i<n-1,'Cannot round open endpoints')
            u,v=p.handles[:2]
            _check(u.normalized().cross(v.normalized()).length>1e-6,'Undefined corner tangents')
            cuts[i]=radius/math.tan(u.angle(v)*.5)
            groups[i].append(replace(q))
    for i in range(n if closed else n-1):
        j=(i+1)%n
        if i not in cuts and j not in cuts:
            continue
        a,b=pts[i],pts[j]
        ctrl=(a.co,a.co+a.handles[1],b.co+b.handles[0],b.co)
        lo=arc_param(ctrl,cuts[i]) if i in cuts else 0.
        hi=1.-arc_param(ctrl[::-1],cuts[j]) if j in cuts else 1.
        _check(hi-lo>1e-5,'Fillets overlap')
        segment=_split(ctrl,lo)[1]
        start,h1,h2,end=_split(segment,(hi-lo)/(1-lo))[0]
        l,r=groups[i][-1],groups[j][0]
        l.co,r.co=start,end
        l.handles=(l.handles[0],h1-start,*l.handles[2:])
        r.handles=(h2-end,*r.handles[1:])
    for i in ids:
        a,b=groups[i]
        u,v=-a.handles[0].normalized(),b.handles[1].normalized()
        chord=b.co-a.co
        _check(u.dot(chord)>0 and v.dot(chord)>0,'Trim crossed curvature reversal')
        reach=chord.length/(3*math.cos(u.angle(v)/4)**2)
        a.handles=(a.handles[0],u*reach,*a.handles[2:])
        b.handles=(-v*reach,*b.handles[1:])
    return [p for group in groups for p in group]
