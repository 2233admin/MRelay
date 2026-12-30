"""Cut the pieces of a pattern file, sew them, bring them onto the figure and save a .blend for solve.sh.

blender -b --python dress.py -- blouse out.blend
The figure, the mesher `Cut` and the arranging are those of ZOZO's Contact Solver (Apache-2.0), used from its folder.
"""
import os,bpy,importlib.util,importlib,sys,time,math,numpy as np
S=os.path.dirname(os.path.abspath(__file__))+'/'; PPF=os.environ.get('PPF_HOME','D:/tools/ppf')
def load(n,p):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
T=load('tw',PPF+'/src/examples/blender/tailor-shirt.py'); D=load(sys.argv[-2],S+sys.argv[-2]+'.py'); out=sys.argv[-1]
from bl_ext.user_default.ppf_contact_solver.ops.api import solver
t0=time.time(); log=lambda *a: print('##',round(time.time()-t0,1),*a,flush=True)
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
body=T.build_body('female'); body=body if hasattr(body,'landmarks') else body[0]
UP=float(os.environ.get("UP","40"))
body.pose(begin=2,frames=4,arms=((-UP,0,0),(-UP,0,0)),stance=0.0); sc=bpy.context.scene; sc.frame_set(12)
o=body.obj; dg=bpy.context.evaluated_depsgraph_get(); me=bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o2=bpy.data.objects.new('Figure',me); sc.collection.objects.link(o2); o2.matrix_world=o.matrix_world.copy(); bpy.data.objects.remove(o); sc.frame_set(1)
BV=np.array([v.co for v in me.vertices]); FIG=o2
def limb(s):                                                       # the middle of the arm at two places, read off the figure
    q=BV[BV[:,0]*s>.25]; tip=q[np.argmax(q[:,0]*s)]; a0=np.array((s*.178,0,1.369)); ax=tip-a0; ax[1]=0; ax/=np.linalg.norm(ax)
    for _ in range(4):
        d=(BV-a0)@ax; m=lambda lo,hi:BV[(d>lo)&(d<hi)&(BV[:,0]*s>.17)&(np.linalg.norm(BV-a0-d[:,None]*ax,axis=1)<.09)].mean(0)
        p,q=m(.10,.14),m(.26,.30); ax=(q-p)/np.linalg.norm(q-p); a0=p-ax*.12
    return a0,ax
ARM={s:limb(s) for s in(1,-1)}; log('arm',[np.round(v,3).tolist() for v in ARM[1]])
def place(name,uv):
    """Rough places, as one lays them round the dummy: flat, a little off the body."""
    tag=1 if name.endswith('L') else -1 if name.endswith('R') else 0
    u,v=uv.T
    if name in('Front','Back'): return np.c_[u,0*u+(-.225 if name=='Front' else .235),v+1.235]
    if name.startswith('Belt'): return np.c_[u,0*u+(-.22 if 'front' in name else .23),v+.945]
    if name=='Cape': return np.c_[u,v+.014,0*u+1.446]
    if name.startswith('Collar'):                                  # already gathered: a wavy ring of the length of the neck
        o=dict(D.P[name]); L,L2=D.length(o['bottom']),D.length(o['top']); N=10; r0=D.NECK/2/math.pi
        t=np.linspace(0,1,6000); w=u/(L+(L2-L)*v/v.max())+.5
        def ring(A):
            a=t*2*math.pi*.985+.015*math.pi; r=r0+A*(1.1-np.cos(N*2*math.pi*t)); return np.c_[r*np.sin(a),.014+r*np.cos(a)]
        lo,hi=0,.05
        for _ in range(40):
            A=(lo+hi)/2; c=ring(A); l=np.linalg.norm(np.diff(c,axis=0),axis=1).sum(); lo,hi=(A,hi) if l<L else (lo,A)
        c=ring(A); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; d/=d[-1]
        return np.c_[np.interp(w,d,c[:,0]),np.interp(w,d,c[:,1]),v+1.4535]
    s_=1 if tag>0 else -1; a0,ax=ARM[s_]; o=np.cross(ax,(0,1,0)); o*=np.sign(o[2]); f=np.cross(ax,o); f*=-np.sign(f[1])          # o: over the arm, f: to the front
    o_=dict(D.P[name]); kind=name.split()[0]
    if kind=='Bell':
        rr=np.hypot(u,v); an=np.arctan2(u,-v); al=abs(an).max(); be=math.radians(float(os.environ.get('BE','78'))); k=an/al*be; r=rr*al/be; d=float(os.environ.get('BD','.03'))+(rr-rr.min())*math.sqrt(1-(al/be)**2)
        return a0+d[:,None]*ax+(r*np.cos(k))[:,None]*o+(r*np.sin(k))[:,None]*f
    if kind=='Sleeve': W0=np.ptp(o_['seam 1'][:,0])*0+2*o_['seam 1'][-1][0]; W1=D.length(o_['foot']); lo=o_['foot'][0][1]; W=np.where(v>=0,W0,W0+(W1-W0)*v/lo)
    else: W0,W1=D.length(o_['bottom']),D.length(o_['top']); W=W0+(W1-W0)*v/v.max()
    k=u/W*2*math.pi*.98; r=W/2/math.pi; off=float(os.environ.get('OFF','.10'))
    d={'Sleeve':off-v,'Bell':off-v,'Band':.332-v,'Cuff':.440-v}[kind]
    return a0+d[:,None]*ax+(r*np.cos(k))[:,None]*o+(r*np.sin(k))[:,None]*f
from collections import OrderedDict
g=solver.create_group('Body','STATIC'); g.add('Figure')
main,firm=solver.create_group('Cotton','SHELL'),solver.create_group('Bands','SHELL')
for q,cl in((main,D.CLOTH),(firm,D.BANDS)):
    p=q.param; p.use_group_bounding_box_diagonal=False; p.contact_gap=.0012
    p.shell_density,p.shell_young_modulus,p.shell_poisson_ratio=cl['density'],cl['young'],.35
    p.bend,p.friction=cl['bend'],cl['friction']; p.enable_strain_limit,p.strain_limit_percent=True,cl['strain']; p.ease_in=True
pieces={}; X=[0.0]; sewn=set(); done=set()
def now(o): v=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',v); return v.reshape(-1,3)
def lean(p,s=.32): p=p.copy(); p[:,2]+=s*(p[:,1]-.014); return p
from mathutils.bvhtree import BVHTree
def clean(p,tri):
    """The first lean and height at which the ring touches neither the figure nor what is already there."""
    trees=[BVHTree.FromPolygons([tuple(v) for v in now(o)],[tuple(f.vertices) for f in o.data.polygons]) for o in bpy.data.objects if o.type=='MESH' and len(o.data.polygons)>30]
    best=None
    for dz in(0,.004,-.004,.008,-.008,.013,.018,.025,.035):
        for s in(.32,.45,.2,.6,.75,.9):
            for dy in(0,-.008,-.015,.006):
                q=lean(p,s)+(0,dy,dz); t=BVHTree.FromPolygons([tuple(v) for v in q],[tuple(map(int,f)) for f in tri]); n=sum(len(t.overlap(x)) for x in trees)
                if best is None or n<best[0]: best=(n,s,dz,dy,q)
                if n==0: break
            if best[0]==0: break
        if best[0]==0: break
    log('lean',best[:4]); return best[4]
def cut(name):
    outline=D.P[name]; h_=D.FINE.get(name,D.H); c=T.Cut(name,[(k,e,max(2,round(D.length(e)/h_))) for k,e in outline],h_,lines=D.lines(name)); p=place(name,c.uv); p=clean(p,c.tri) if name in('Cape','Collar') else p; m=p[c.tri].mean(1)
    if name.split()[0] in('Sleeve','Band','Bell','Cuff'): a0,ax=ARM[1 if name.endswith('L') else -1]; core=a0+((m-a0)@ax)[:,None]*ax
    else: core=np.array((0,.01,0))+np.array((0,0,1))*m[:,2:]
    n=np.cross(p[c.tri[:,1]]-p[c.tri[:,0]],p[c.tri[:,2]]-p[c.tri[:,0]]); flip=n[:,2].sum()<0 if name=='Cape' else (n*(m-core)).sum()<0
    w=np.ptp(c.uv[:,0]); c.make(p,(X[0]+w/2,0),flip=bool(flip)); X[0]+=w+.05; pieces[name]=c
    q=firm if name.split()[0] in D.FIRM else main; q.add(c.obj.name)
    solver.set_rest_shape_source(group_uuid=q.uuid,object_name=c.obj.name,source='UV_PATTERN',pattern_uv_map='Pattern',pattern_scale=1.0)
def sew(a,ra,b,rb):
    A,B=pieces[a],pieces[b]; A.xyz,B.xyz=now(A.obj),now(B.obj); ra,rb=[int(k) for k in ra],[int(k) for k in rb]
    d=lambda r:np.linalg.norm(A.xyz[[ra[0],ra[-1]]]-B.xyz[[r[0],r[-1]]],axis=1).sum()
    if d(rb)>d(rb[::-1]): rb=rb[::-1]
    solver.sew_seam(A.obj.name,ra,B.obj.name,rb,name=f'{a} {ra[0]} - {b} {rb[0]}')
ok=True
for stage in D.STAGES:
    for n in stage: cut(n)
    for k,(a,ea,b,eb) in enumerate(D.SEAMS):
        if k not in sewn and a in pieces and b in pieces: sew(a,pieces[a].runs[ea],b,pieces[b].runs[eb]); sewn.add(k)
    N,F=pieces['Back'].runs['neck'],pieces['Front'].runs['neck']
    for n in stage:
        to=lambda ra,rb,piece,n=n: sew(n,ra,piece,rb)
        if n=='Collar': f,bk=D.length(dict(D.P['Front'])['neck']),D.length(dict(D.P['Back'])['neck']); D.collar(to,pieces[n].runs['bottom'],N,F,bk/(f+bk)/2)
        if n=='Cape': D.cape_seams(to,pieces[n].runs['neck'],N,F)
        if n[:4]=='Bell':
            t_=n[-1]; c_=pieces[n].runs['cap']; y=now(pieces[n].obj)[:,1]; c_=c_ if y[c_[0]]<y[c_[-1]] else c_[::-1]; w_=1 if t_=='L' else -1
            D.bell_seams(to,c_,pieces['Front'].runs['bell '+t_],pieces['Back'].runs['bell '+t_])
    log('stage',stage,'verts',sum(len(pieces[n].uv) for n in stage))
    if stage is not D.STAGES[0]: continue                          # the outer layers hang loose: the solve draws their seams shut
    try:
        r=solver.arrange_on([pieces[n].obj.name for n in stage],clearance=.004); log('arranged',r['message'],'| over limit',r['stretched'])
    except Exception as e: log('ARRANGE',str(e)[:600]); ok=False; break
try:
    r=solver.check_start_pose(); log('start',{k:(v if not isinstance(v,(list,dict)) else (len(v),str([(q.get('a'),q.get('b'),q.get('count')) if 'a' in q else (q.get('object'),q.get('worst_percent')) for q in v] if v and isinstance(v,list) and isinstance(v[0],dict) else ''))) for k,v in r.items()} if isinstance(r,dict) else r)
except Exception as e: log('START',str(e)[:400])
solver.param.frame_count=D.FRAMES; solver.param.gravity=(0,0,-.5); solver.param.dyn('gravity').time(20).hold().time(34).change((0,0,-9.8))
bpy.ops.wm.save_as_mainfile(filepath=out); log('saved' if ok else 'stopped')
