# SPDX-License-Identifier: GPL-3.0-only
"""Shaped quad strips and multi-face offsets, committed only after the mesh gate."""
import math
import bmesh
from . import extra_mesh as xm, hard_surface as hs, mesh_trial
from .hard_surface import require


def chamfer_edges(ctx,target,edges,width,measure='OFFSET',clamp=True,slide=True,
                  seam=False,sharp=False,smooth=False,material=-1,closed=True):
    obj=xm._mesh(ctx,target)
    ids=sorted(set(edges))
    require(ids and ids[0]>=0 and ids[-1]<len(obj.data.edges),'Invalid edge set')
    require(measure in ('OFFSET','WIDTH','DEPTH','PERCENT','ABSOLUTE'),'Unknown distance measure')
    require(math.isfinite(width) and width>0 and (measure!='PERCENT' or width<=100),'Invalid width')
    require(material==-1 or 0<=material<len(obj.material_slots),'Missing material')
    def edit(bm):
        selected=[bm.edges[i] for i in ids]
        require(all(e.is_manifold for e in selected),'Chamfers require manifold edges')
        out=bmesh.ops.bevel(bm,geom=selected,affect='EDGES',segments=1,offset_type=measure,
                            offset=width,clamp_overlap=clamp,loop_slide=slide,material=material)
        strip=set(out['faces'])
        require(strip,'Empty chamfer')
        for f in strip:
            f.smooth=smooth
            for e in f.edges:
                if sum(g in strip for g in e.link_faces)==1:
                    if seam:e.seam=True
                    if sharp:e.smooth=False
        bm.faces.index_update()
        return dict(kind='chamfer_edges',measure=measure,width=width,faces=sorted(f.index for f in strip))
    return mesh_trial.trial(ctx,obj,edit,closed)


def offset_region(ctx,target,faces,distance,depth=0.,individual=False,even=True,
                  relative=False,boundary=True,interpolate=True,closed=True):
    """Positive distance expands a region, negative distance insets it."""
    obj=xm._mesh(ctx,target)
    ids=sorted(set(faces))
    require(math.isfinite(distance) and math.isfinite(depth) and (distance or depth),'Empty offset')
    require(not individual or distance<=0,'Individual outset would overlap adjacent faces')
    def edit(bm):
        selection=hs.patch(bm,ids)
        kw=dict(faces=list(selection),thickness=abs(distance),depth=depth,
                use_even_offset=even,use_relative_offset=relative,use_interpolate=interpolate)
        if individual:
            out=bmesh.ops.inset_individual(bm,**kw)
        else:
            out=bmesh.ops.inset_region(bm,use_boundary=boundary,use_outset=distance>0,**kw)
        require(out['faces'],'No offset border')
        bm.faces.index_update()
        return dict(kind='offset_region',distance=distance,depth=depth,
                    border=sorted(f.index for f in out['faces']))
    return mesh_trial.trial(ctx,obj,edit,closed)


def profile_band(ctx,target,faces,mode='fuse',profile='arc',segments=6,tension=1.,
                 bias=0.,width_a=1.,width_b=1.,anchor=None,flip=False,smooth=True,
                 sharp=False,seam=False,material=-1,closed=True):
    """Asymmetric support widths and independent cubic handles or a rational conic."""
    obj=xm._mesh(ctx,target)
    ids=sorted(set(faces))
    require(mode in ('fuse','refuse','chamfer') and profile in ('arc','bezier','linear'),'Unknown band type')
    require(type(segments) is int and 2<=segments<=64 and .05<=tension<=2 and -.95<=bias<=.95,'Invalid profile')
    require(.01<=width_a<=10 and .01<=width_b<=10,'Invalid support widths')
    require(material==-1 or 0<=material<len(obj.material_slots),'Missing material')
    require(profile=='bezier' or bias==0,'Handle bias requires bezier')
    def edit(bm):
        region=hs.patch(bm,ids)
        if mode in ('refuse','chamfer'):
            region,rows,normals,rails=hs._flatten(bm,region,flip)
        else:
            rows,normals,rails=hs.sections(region,flip)
        require(all(len(r)==2 for r in rows),'Expected one chamfer row')
        # Orient each section from the same connected rail, independent of mesh indices.
        ends={v for r in rows for v in r}
        start=min(ends,key=lambda v:v.index) if anchor is None else next((v for v in ends if v.index==anchor),None)
        require(start is not None,'Anchor must be on a rail')
        side=set()
        todo=[start]
        while todo:
            v=todo.pop()
            if v in side:continue
            side.add(v)
            todo.extend(e.other_vert(v) for e in v.link_edges if e in rails)
        require(all((a in side)!=(b in side) for a,b in rows),'Inconsistent rail orientation')
        spans={f:tuple(e.verts) for e in rails if all(v in side for v in e.verts)
               for f in e.link_faces if f in region}
        require(len(spans)==len(region),'Missing side supports')
        for e in rails:
            if sharp:e.smooth=False
            if seam:e.seam=True
        chains={}
        for a,b in rows:
            if b in side:a,b=b,a
            apex=hs._apex((a,b),normals)
            p=apex+(a.co-apex)*width_a
            q=apex+(b.co-apex)*width_b
            a.co,b.co=p,q
            if mode=='chamfer':continue
            weight=math.sin((p-apex).angle(q-apex)*.5)*tension
            h=p.lerp(apex,.666666667*tension*(1+bias))
            k=q.lerp(apex,.666666667*tension*(1-bias))
            prev=a
            chains[a]=[]
            for i in range(1,segments):
                edge=bm.edges.get((prev,b))
                _,v=bmesh.utils.edge_split(edge,prev,1/(segments-i+1))
                t=i/segments
                s=1-t
                if profile=='arc':
                    m=2*s*t*weight
                    v.co=(p*s*s+apex*m+q*t*t)/(s*s+m+t*t)
                elif profile=='bezier':
                    v.co=p*s**3+3*h*s*s*t+3*k*s*t*t+q*t**3
                else:
                    v.co=p.lerp(q,t)
                chains[a].append(v)
                prev=v
        result=set(region)
        for f,(a,b) in spans.items():
            for u,v in zip(chains.get(a,()),chains.get(b,())):
                shared=set(u.link_faces).intersection(v.link_faces)
                require(len(shared)==1,'Invalid section split')
                new,_=bmesh.utils.face_split(shared.pop(),u,v)
                result.add(new)
        for f in result:
            f.smooth=smooth
            if material!=-1:f.material_index=material
        bm.faces.index_update()
        return dict(kind='profile_band',mode=mode,profile=profile,faces=sorted(f.index for f in result))
    return mesh_trial.trial(ctx,obj,edit,closed)


TOOLS={fn.__name__:fn for fn in (chamfer_edges,offset_region,profile_band)}
