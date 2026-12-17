from pathlib import Path
import sys, json, math
b=Path(__file__).resolve().parent
sys.path.insert(0,str(b/'deps'))
import numpy as np
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
guide,rec=json.loads((b/'arcbase.json').read_text())
names=list(rec)
def coords(k):return np.array(rec[k][0])*[100,-100,-100]+[0,0,732]
P=coords(names[0]);F=np.array(rec[names[0]][1]);R=np.array(rec[names[0]][2])
M=len(P);I=np.full(R.max()+1,-1,dtype=int);I[R]=np.arange(M)
E=np.unique(np.sort(np.vstack([F[:,[j,(j+1)%4]] for j in range(4)]),1),axis=0)
deg=np.bincount(E.ravel(),minlength=M)
deg[P[:,0]==0]=2*deg[P[:,0]==0]-2
A=sp.coo_matrix((np.ones(E.size),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(M,M)).tocsr()
q=np.linspace(0,1,121)[:,None]
def samp(p):return np.vstack([(1-q)**3*a[1]+3*(1-q)**2*q*a[2]+3*(1-q)*q*q*c[0]+q**3*c[1]for a,c in zip(p,p[1:])])
K={k:np.array(v)[:,1]for k,v in guide.items()};C={k:samp(np.array(v))for k,v in guide.items()}
curves=['mid','up','low','canup','canlow','zyg','temple']+[k for k in C if k.startswith('g.')]
def near(pt,n=2,keys=curves):
 out=[]
 for k in keys:
  ss=C[k];j=np.linalg.norm(ss-pt,axis=1).argmin();out.append((round(float(np.linalg.norm(ss[j]-pt)),2),k,int(j)))
 return sorted(out)[:n]
def poleprint():
 for j in np.where((deg!=4)&(P[:,2]>145)&(P[:,1]>-83)&((R<1131)|(R>1150)))[0]:
  print(int(R[j]),int(deg[j]),P[j].round(2),near(P[j]),R[A[j].indices].tolist())

pairs={233:('g.inner',1),326:('g.inner',5),419:('g.inner',8),478:('g.inner',10),575:('g.jaw',2),239:('g.supra',-1),261:('temple',2),332:('temple',5),423:('temple',8),425:('g.ear',-1)}
label={i:K[k][j].copy()for i,(k,j)in pairs.items()}
def at(k,t):
 j=min(int(t),len(K[k])-2);u=t-j
 a,c=np.array(guide[k][j:j+2]);return (1-u)**3*a[1]+3*(1-u)**2*u*a[2]+3*(1-u)*u*u*c[0]+u**3*c[1]
rim=dict(zip([1089,1090,*range(1071,1080)],[at('g.lid.a',t)for t in [0,.68,1.34,2.0,2.52,3,3.55,4.18,5.15,6,7]]))
rim.update(dict(zip(range(1080,1089),[at('g.lid.b',t)for t in [2.,2.87,3.58,4.28,5.,5.65,6.34,7.1,8.]])))
L=I[1011:1151].reshape(7,20)
base=np.stack([rim[j] for j in range(1071,1091)])
def sph(x,h):
 cx=46-96*.532/math.sqrt(1+.532**2)
 return 50.92+np.sqrt(96**2-(x-cx)**2-(h-226.7)**2)-np.sqrt(96**2-(46-cx)**2)
def unit(a):return a/np.maximum(1.e-8,np.linalg.norm(a,axis=-1,keepdims=True))
def cap(p):return p[...,1]-sph(p[...,0],p[...,2])
def face(Q):
 f=Q[F]
 n=np.cross(f[:,2]-f[:,0],f[:,3]-f[:,1])
 e=np.roll(f,-1,axis=1)-f
 nt=unit(np.cross(e,np.roll(e,-1,axis=1)))
 return nt,unit(n)
def degrees(c):return np.degrees(np.arccos(np.clip(c,-1,1)))
def shapecheck(Q):
 n,fn=face(Q);tw=degrees((n[:,:2]*n[:,2:]).sum(2)).max(1)
 print('twist>60',sum(tw>60),'peak',round(tw.max(),2),'worst',[(R[F[j]].tolist(),round(float(tw[j])))for j in np.argsort(-tw)[:3]])
 print('rim dist',np.linalg.norm(Q[L[3]]-base,axis=1).max().round(3),'clear min',cap(Q[L[-1]]).min().round(2))
def first():
 Q=P.copy()
 for i,p in label.items():Q[I[i]]=p
 # Register the aperture exactly. Step behind the rim along each radial fan, retaining sclera clearance.
 Q[L[3]]=base
 delta=base-P[L[3]]
 for k,weight in enumerate([.24,.58,.85]):Q[L[k]]+=weight*delta
 for j,p in {1058:(68.1,39.0,214.63),1059:(74.7,31.9,217.15),1038:(70.3,36.75,212.95),1039:(77.6,29.15,217.24),1018:(74.1,32.55,211.9),1019:(81.2,25.6,218.3)}.items():Q[I[j]]=p
 old=P[L[3]];p2=base[:,[0,2]]
 uv=unit((np.roll(p2,-1,axis=0)-p2))+unit((p2-np.roll(p2,1,axis=0)))
 norm=unit(uv[:,[1,0]]*[1,-1])
 offset=np.array([1.28,1.19,1.16,1.,1.,1.12,1.18,1.32,1.8,1.55,1.56,1.41,1.38,1.32,1.26,1.38,1.51,1.51,1.65,1.51])
 normal=norm*offset[:,None]
 for j,(scale,dr) in enumerate([(1.,.27),(1.38,.56),(1.68,.82)]):
  aim=p2-normal*scale
  r=base.copy();r[:,[0,2]]=aim
  d0=cap(base);d1=np.clip(cap(P[L[6]]),1.35,2.4)
  r[:,1]=sph(*aim.T)+d0+(d1-d0)*dr/.82
  Q[L[4+j]]=r
 return Q

def c_samples(k,step=2.4):
 p=C[k];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 return np.stack([np.interp(np.linspace(0,s[-1],int(s[-1]/step)+2),s,z) for z in p.T],axis=1)
def closest(Q,targets,alt=False):
 # Closest point in the face fans, with the weight on the edges clamped at the seam
 tris=np.vstack([F[:,[0,1,2]],F[:,[0,2,3]]])
 if alt:tris=np.vstack([F[:,[0,1,3]],F[:,[1,2,3]]])
 fs=Q[tris]
 tree=cKDTree(fs.mean(axis=1))
 ix=tree.query(targets,k=54)[1]
 p=fs[ix];a,b,c=p.transpose((2,0,1,3));u=b-a;v=c-a;d=targets[:,None,:]-a
 dot=lambda x,y:(x*y).sum(-1)
 n=np.cross(u,v)
 ds=np.maximum(dot(n,n),1e-18)
 t=dot(np.cross(d,v),n)/ds;w=dot(np.cross(u,d),n)/ds;weights=np.stack([1-t-w,t,w],-1)
 valid=weights.min(-1)>=-1e-7
 temp=np.sum(p*weights[...,None],axis=-2)
 score=np.where(valid,((temp-targets[:,None])**2).sum(-1),np.inf)
 for i in range(3):
  v0=p[:,:,i];e=p[:,:,(i+1)%3]-v0
  t=(dot(targets[:,None]-v0,e)/np.maximum(1.e-16,dot(e,e))).clip(0,1)
  ds=((v0+t[...,None]*e-targets[:,None])**2).sum(-1)
  use=ds<score
  score[use]=ds[use]
  weights[use]=np.roll(np.column_stack([1-t[use],t[use],np.zeros(use.sum())]),i,axis=1)
 rows=np.arange(len(targets));js=score.argmin(1);r=tris[ix[rows,js]];w=weights[rows,js]
 pts=np.einsum('ijk,ij->ik',Q[r],w)
 return r,w,pts,np.sqrt(score[rows,js])
def report(Q,keys=curves,detail=False):
 for k in keys:
  pts=c_samples(k,1.2);f,w,y,d=closest(Q,pts);j=np.argmax(d)
  print(k,round(float(d.mean()),2),round(float(d.max()),2),np.round(pts[j],1) if detail else '',R[f[j]] if detail else '')
def select(x,y,z,ids):
 return (x>2)&(z>=148)&(z<=294)&(y>-32)&(ids<693)
def unid(p):return p/np.maximum(1.e-7,np.linalg.norm(p,axis=-1,keepdims=True))
def cr(a,b):return np.column_stack((a[:,1]*b[:,2]-a[:,2]*b[:,1],a[:,2]*b[:,0]-a[:,0]*b[:,2],a[:,0]*b[:,1]-a[:,1]*b[:,0]))
def fair(Q,opt,stiff,rules,fac=1.,rounds=3):
 Q=Q.copy();start=Q.copy()
 f=F[np.isin(F,opt).any(1)]
 ids,inv=np.unique(f,return_inverse=True)
 ff=inv.reshape(f.shape);q0=Q[ids];at=np.searchsorted(ids,opt)
 a=ff.ravel();b=np.roll(ff,-1,axis=1).ravel();c=np.roll(ff,-2,axis=1).ravel()
 ed={}
 for i,face0 in enumerate(f):
  for j in range(4):ed.setdefault(tuple(sorted((face0[j],face0[j-1]))),[]).append(i)
 pairs=[(i,j,e)for e,t in ed.items()if len(t)==2 for i,j in [t]]
 j=np.array([t[0]for t in pairs]);k=np.array([t[1]for t in pairs])
 ee=np.stack([t[2]for t in pairs]);rm=R[ee]
 x,d,h=Q[ee].mean(1).T;weight=np.full(len(k),1.4)
 weight[(h>230)&(h<287)&(d>0)&(x>29)]=8.
 weight[(h>253)&(h<277)&(d>25)&(x>41)]=12.
 weight[(rm.max(1)>=693)&(rm.max(1)<800)]=.9
 weight[(rm.min(1)>=1011)&(rm.max(1)<=1150)]=1.2
 weight[(rm.min(1)>=1071)&(rm.max(1)<=1090)]=.09
 weight[(x<19)&(h>239)]=.8
 weight[(x>50)&(d>24)&(d<56)&(h>247)&(h<269)]*=1.65
 weight[(x>77)&(h>195)&(h<262)&(d>-20)&(d<=23)]*=1.8
 weight[(rm.min(1)>=693)&(rm.max(1)<729)]=2.15
 weight[(rm.min(1)>=709)&(rm.max(1)<770)]=.75
 if len(opt)<60:
  weight[(x>67)&(d<25)&(d>-39)&(h>=245)&(h<270)]=13.
  weight[(x>76)&(d<20)&(d>-20)&(h>=216)&(h<245)]=8.
  weight[(x>64)&(d<19)&(d>-30)&(h>=247)&(h<270)&(rm.max(1)<716)]=23.
 lip_area=((x<=39)&(h>250)&(h<=294)&(d>52)&(rm.max(1)<=1184))
 weight[lip_area]=np.maximum(weight[lip_area],9.)
 weight[lip_area & (x<17)&(h>267)&(h<282)]=6.
 weight*=fac
 def accum(i,p):return np.stack([np.bincount(i,weights=w,minlength=len(ids))for w in p.T],axis=1)
 init=unid(cr(P[f[:,2]]-P[f[:,0]],P[f[:,3]]-P[f[:,1]]))
 st=stiff[opt]
 def value(u):
  u=u.reshape(-1,3);v=q0.copy();v[at]+=u
  p=v[b]-v[a];r=v[c]-v[a];norm=cr(p,r)
  ln=np.maximum(1.e-9,np.linalg.norm(norm,axis=1,keepdims=True));n=(norm/ln).reshape(-1,4,3)
  e=n[:,:2]-n[:,2:];dg=np.concatenate([e,-e],axis=1)
  tw=np.where((((R[f]>=325)&(R[f]<=332))|((R[f]>=1020)&(R[f]<=1027))).any(1),3.5,1.)[:,None,None]
  tw[((R[f].min(1)<693)&(R[f].max(1)>=693)&(R[f].max(1)<770))]=8.5
  tw[((R[f].min(1)>=693)&(R[f].max(1)<731))]=2.6
  tw[(R[f]==331).any(1) | (R[f]==392).any(1)]*=2.
  tw[(R[f].max(1)>=1154)&(R[f].max(1)<1183)]*=5.4
  tw[(R[f]==357).any(1)]*=2.2
  L=(tw*e*e).sum();dg*=tw
  rev=np.minimum(0,(n*init[:,None,:]).sum(-1)-.45)
  L+=26*(rev*rev).sum();dg+=26*rev[:,:,None]*init[:,None,:]
  m=n.mean(1);de=m[j]-m[k];g=de*weight[:,None];L+=(de*g).sum()
  g0=np.zeros_like(m);np.add.at(g0,j,g);np.add.at(g0,k,-g);dg+=g0[:,None,:]*.25
  gn=(dg-n*(dg*n).sum(-1,keepdims=True)).reshape(-1,3)/ln
  gp=cr(r,gn);gr=cr(gn,p)
  grad=accum(b,gp)+accum(c,gr)-accum(a,gp+gr)
  err=W@v.ravel()-target;grad+=(W.T@err).reshape(-1,3)
  L+=err@err+(st*u*u).sum()
  return .5*L,(grad[at]+st*u).ravel()
 step=np.zeros(3*len(at))
 for _ in range(rounds):
  rows=[];col=[];vals=[];tgt=[]
  def add(ind,w,target1,cf):
   coefficient=np.broadcast_to(np.array(cf),(3,))
   for axis,rw in enumerate(coefficient):
    if rw==0:continue
    u=np.isin(ind,ids)
    if not u.any():continue
    t=(target1[axis]-w[~u]@Q[ind[~u],axis])
    rows.extend([len(tgt)]*sum(u));col.extend(np.searchsorted(ids,ind[u])*3+axis);vals.extend(w[u]*rw);tgt.append(t*rw)
  rules(Q,add)
  W=sp.csr_matrix((vals,(rows,col)),shape=(len(tgt),len(q0)*3));target=np.asarray(tgt)
  s=minimize(value,step,jac=True,method='L-BFGS-B',options={'maxiter':115,'ftol':1.e-10,'maxcor':9});step=s.x
  Q[opt]=q0[at]+step.reshape(-1,3)
 return Q

earobs={}
def fit_ear(Q,use,st,fixed):
 # The front attachment is the strip 693 -> 708 ... 704. Follow the drawn preauricular line.
 earobs.clear()
 for i,t in [(693,3),(708,3.48),(707,4.18),(706,5),(705,5.57),(704,6.04)]:
  earobs[i]=(at('g.ear',t),1.58)
 for i,p in {703:(81.35,-22.5,251.65),702:(79.45,-35.6,253.3),701:(81.3,-46.85,250.5),700:(85.85,-55.5,246.4),699:(87.6,-60.6,241.),698:(89.9,-63.,232.75),697:(91.4,-64.6,223.3),696:(92.4,-62.1,214.8),695:(92.25,-55.5,207.7),694:(88.95,-41.3,206.5),262:(88.2,-27.8,198.4),240:(89.,-14.1,190.),424:(79.62,-5.4,260.9),451:(74.,-4.,263.)}.items():earobs[i]=(np.asarray(p),.8)
 earobs[393]=(np.array([81.5,-57.5,249.2]),1.0)
 for i in range(709,782):
  x,d,h=P[I[i]]
  Q[I[i],:]=[x-6.8-.025*(h-225),d-4.95+.27*(abs(d)-40),h+.2]
  st[I[i]]=[.38,.34,.52]
 for i,(p,_) in earobs.items():
  Q[I[i]]=p
 for i in [241,263,283,303,333,363,426,452]:
  Q[I[i],0]-=(3.8 if i not in (426,452)else .6)
 use|=((R>=693)&(R<757))|np.isin(R,[208,240,241,262,263,283,303,333,363,393,425,426,452,453,483,484])
 for idx in [693,704,705,706,707,708]:st[I[idx]]=[.49,.4,.32]

def surface(Q,ear=False):
 Q=Q.copy()
 # Hold actual poles, the eyelid boundary, midline and guide intersections
 fixed={**label,**rim}
 for j,i in enumerate([207,239,261,282,302,332,362,392,423,450,482]):
  fixed[i]=K['temple'][j].copy()
 fixed[301]=K['g.infra'][1]
 # Use the connected 207-239 edge instead of the diagonal from 206
 Q[I[206]]=(76.95,40.7,174.2);Q[I[205]]=(66.7,51.25,172.0)
 Q[I[208]]=(94.9,-12.8,174.9)
 Q[I[204]]=(54.6,62.7,171.8)
 for i,p in fixed.items():Q[I[i]]=p
 # Check which rows are actually shared by the eyelid/temple fan
 x,d,h=P.T
 use=(h>151)&(h<294)&(x>4)&(d>-8)&(R<693)&((x>23)|(h<241))
 use|=np.isin(R,[327,357,386,387,388,328,358,356])
 for i,p in {327:(19.7,80.7,248.25),357:(20.4,87.9,252.55),356:(6.2,94.95,249.55),1027:(20.5,74.4,240.65),1026:(28.7,70.55,245.4),1025:(36.9,67.8,247.65),328:(32.25,75.05,250.6),331:(67.1,51.65,250.0),361:(66.2,54.3,254.25),391:(65.25,55.,259.),422:(63.7,54.,263.55)}.items():Q[I[i]]=p
 flow_shift={1019:(81.6,24.,218.3),1020:(79.6,28.5,229.3),1021:(76.5,34.6,235.65),1022:(65.4,50.9,242.85),1023:(55.8,60.5,247.4),1040:(73.7,36.1,229.6),1041:(68.7,43.7,234.8),1042:(60.7,52.1,240.5),330:(60.6,57.4,249.4),331:(71.6,45.4,248.4),360:(61.,59.0,254.2),361:(72.6,44.7,253.),390:(61.,59.1,259.4),391:(73.1,43.8,258.8),421:(59.4,59.5,265.25),422:(70.4,43.6,264.4),448:(57.,58.5,271.25),449:(66.,44.6,269.75),480:(54.4,53.5,277.35),481:(61.,42.25,276.6)}
 for i,p1 in flow_shift.items():Q[I[i]]=p1
 use|=((R>=1011)&(R<1071))
 use&=~np.isin(R,list(fixed))
 stiffness=np.tile([.061,.045,.088],(M,1))
 stiffness[(R>=1011)&(R<1071)]*=[1.8,1.2,1.3]
 stiffness[(R>=1051)&(R<1071)]*=1.8
 stiffness[(x<30)&(h>247)]*=2.
 stiffness[(h>265)]*=[1.86,1.,2.1]
 stiffness[(h>280)]*=[1.5,1.,2.4]
 stiffness[(h<178)]*=1.1
 for i in [356,386]:stiffness[I[i]]=[.55,.6,1.35]
 keys={'g.infra':1.6,'g.supra':.75,'zyg':1.95,'low':1.08,'up':1.1,'canlow':1.59,'canup':1.06,'g.jaw':1.37,'g.lower':.88,'g.inner':1.,'g.alar':.72,'g.skull':.56,'g.submand':.76}
 if ear:
  fit_ear(Q,use,stiffness,fixed)
  keys.update({'g.ear':1.65,'g.tragus':1.67,'g.auricle':.74})
 opt=np.where(use&~np.isin(R,list(fixed)))[0]
 ts=np.vstack([c_samples(k,2.3)for k in keys])
 weights=np.concatenate([np.full(len(c_samples(k,2.3)),v) for k,v in keys.items()])
 def rules(q,add):
  for alt in (False,True):
   idx,w,pos,dist=closest(q,ts,alt)
   for r,u,p,v in zip(idx,w,ts,weights):add(r,u,p,.73*v)
  for i,p0 in flow_shift.items():
   add(np.array([I[i]]),np.ones(1),p0,[.46,.43,.26])
  for ids in ([331,361,391],[361,391,422],[330,360,390],[360,390,421],[390,421,448],[359,389,420],[389,420,447],[358,388,419],[388,419,446],[1021,331,361]):
   inds=I[ids]
   v=np.array([.5,-1.,.5])
   add(inds,v,np.zeros(3),[.54,.28,.18])
  for i,goal in [(424,(79.65,-7.8,260.57)),(451,(74.1,-1.2,264.2)),(702,(80.7,-35.7,253.2))]:
   add(np.array([I[i]]),np.ones(1),goal,.46)
  # Keep the projected jaw within the two observed views.
  for a,dd,z in c_samples("g.jaw",1.7):
   if a<20 or a>67.0:continue
   g=q[E,0];mask=(g.min(1)<=a)&(g.max(1)>a)
   e=E[mask];k=(a-g[mask,0])/(g[mask,1]-g[mask,0]);rw=np.column_stack([1-k,k])
   j=(q[e,2]*rw).sum(1).argmax()
   add(e[j],rw[j],np.array([a,dd,z]),[0,0,1.18])
  if ear:
   for i,(p,cf) in earobs.items():add(np.array([I[i]]),np.ones(1),np.array(p),cf)
 return fair(Q,opt,stiffness,rules,rounds=4)

def adjEar(Q,earWeight=1.):
 Q=Q.copy()
 seed={424:(78.65,-12.,261.2),451:(74.55,-1.15,264.95),452:(70.6,-19.,264.25),702:(81.85,-34.8,253.16),703:(81.85,-21.6,251.5),704:(82.8,-16.3,245.1),707:(86.15,-22.9,222.6),484:(66.05,-1.7,269.6),393:(81.6,-57,249.16)}
 for i,v in seed.items():Q[I[i]]=v
 opt=I[[393,394,424,426,451,452,453,483,484,485,486,515,516,517,699,700,701,702,703,704,705,706,707,716,717,718,719,720,721,722,723]]
 stiff=np.tile([.27,.16,.38],(M,1))
 for i in [424,451,452,702,703]:stiff[I[i]]=[.58,.47,.42]
 stiff[I[716:724]]=[.85,.8,1.2]
 keys={'g.ear':1.5,'g.jaw':1.7,'g.tragus':1.6,'zyg':2.,'g.submand':.74,'g.auricle':.55}
 pts=np.vstack([c_samples(k,2.1)for k in keys])
 weights=np.concatenate([np.full(len(c_samples(k,2.1)),v)for k,v in keys.items()])
 mask=(pts[:,0]>61)&(pts[:,1]<21.)
 def rules(q,add):
  for alt in (False,True):
   idx,w,pos,dist=closest(q,pts[mask],alt)
   for r,u,p,v in zip(idx,w,pts[mask],weights[mask]):add(r,u,p,.72*v)
  for i,v in seed.items():add(np.array([I[i]]),np.ones(1),v,.36)
 return fair(Q,opt,stiff,rules,fac=earWeight,rounds=3)
def earcheck(Q):
 n=face(Q)[1]
 ed={}
 for i,row in enumerate(F):
  for j in range(4):ed.setdefault(tuple(sorted([int(R[row[j]]),int(R[row[j-1]])])),[]).append(i)
 def angle(a,b):
  i,j=ed[tuple(sorted([a,b]))];return int(round(degrees(n[i]@n[j])))
 print('dihedrals',[angle(*e)for e in [(423,424),(424,425),(424,702),(702,703),(423,703),(392,704),(362,705),(451,452),(425,701),(703,719),(704,720)]])
def lash(Q):
 # Use a continuous depth field across the aperture so the return strip cannot bridge through the lid.
 Y=coords(names[2]).copy()
 ff=np.array(rec[names[2]][1]);mm=np.asarray(rec[names[2]][3])
 tris=np.vstack([F[:,[0,1,2]],F[:,[0,2,3]],F[:,[0,1,3]],F[:,[1,2,3]]])
 tris=tris[(Q[tris,1].max(1)>0)&(Q[tris,2].min(1)<248)&(Q[tris,2].max(1)>180)]
 t=Q[tris];u,v=t[:,:,0].T,t[:,:,2].T
 x0,x1,x2=u;y0,y1,y2=v
 det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
 det[abs(det)<1.e-9]=np.nan
 def z(x,h):
  a=((x-x0)*(y2-y0)-(h-y0)*(x2-x0))/det
  b=((x1-x0)*(h-y0)-(y1-y0)*(x-x0))/det
  w=np.column_stack((1.-a-b,a,b))
  near=w.min(1)>-1e-6
  return (w[near]*t[near,:,1]).sum(1).max(initial=-10)
 # Keep the shared brow portion fixed. The visible strips roll over the opening and return just behind its top edge.
 for mat in [0,3]:
  vs=np.unique(ff[mm==mat])
  pos=Y[vs];x,d,h=pos.T
  dep=np.array([z(i,j) for i,j in zip(x,h)])
  a=np.linalg.norm(pos[:,None,[0,2]]-pos[None,:,[0,2]],axis=2)
  des=np.maximum(dep+.58-d,0.)
  vals=(np.exp(-(a/2.35)**2)*des[None,:]).max(1)
  Y[vs,1]+=vals
 return Y

def saveQ(Q,name='arc01',lip=None,lash=None):
 out={names[0]:Q}
 if lip is not None:out[names[1]]=lip
 if lash is not None:out[names[2]]=lash
 (b/(name+'.json')).write_text(json.dumps({k:((v-[0,0,732])/[100,-100,-100]).round(8).tolist() for k,v in out.items()},separators=(',',':')))

