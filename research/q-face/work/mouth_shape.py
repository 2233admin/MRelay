from arc_half import *
import numpy as np
from scipy.interpolate import PchipInterpolator as Pchip
Q=np.asarray(json.loads((b/'arc08.json').read_text())[names[0]])*[100,-100,-100]+[0,0,732]
REST=Q.copy()
zmid=C['mid'];sub=zmid[:zmid[:,2].argmax()+1]
def axis(h):
 return np.interp(h,sub[:,2],sub[:,1])
def profile(h):
 out=[]
 for k in ['ref2','ref3']:
  c=C[k];c=c[:c[:,1].argmax()+1]
  out.append(np.interp(h,c[:,1],c[:,0]))
 return np.mean(out,axis=0)
def fade(x):
 t=np.clip(x,0,1)
 return t*t*(3.-2.*t)
def bell(h):
 return fade((h-257)/12)*fade((290-h)/10)
crestline=Pchip([248.9,252.1,255.7,259,264,269,274.5,280,284,289.2,292,295],[95.25,94.65,92.45,89.95,86.64,84.03,82.06,80.36,78.5,75.55,72.7,68.3])
def aim(x,h,back=.44):
 current=crestline(h)-back*bell(h)
 peak=np.interp(h,[254,257,260,265,269,274,278,282,286,290,293],[0,.42,.9,1.85,2.2,2.42,2.2,1.8,1.,.1,0])
 r=np.interp(h,[254,257,261,266,270,274.5,277,281,285,289,293],[6.,12.,16.,20.7,21.6,22.,21.7,21.0,18.8,15.,10.])
 u=np.clip(x/r,0,1)
 return current+peak*.44*(1.-np.cos(u*np.pi))
def lipseed(back=.48,apex=10):
 q=REST.copy()
 for no,pt in {325:K['mid'][8],355:K['mid'][apex],356:(5.15,91.9,250.75),357:(20.3,87.85,252.75),385:(0.,aim(0.,255.7,back),255.7),386:(10.,92.9,256.0),387:(20.,91.3,257.2),388:(32.6,85.8,259.86),416:(0.,aim(0.,262.55,back),262.55),417:(10.3,aim(10.3,263.85,back),263.85),418:(21.6,89.35,265.8),446:K['g.lower'][3],475:(0.,aim(0.,283.75,back),283.75),476:(11.7,aim(11.7,283.3,back),283.3),477:(21.8,81.7,282.65),507:(0.,aim(0.,289.2,back),289.2),508:(9.6,75.,289.4),509:(19.7,73.4,288.1),510:(26.8,70.6,288.3),539:K['mid'][20],540:(8.,66.7,295.1),541:(16.1,64.2,294.6),542:K['g.inner'][-2]}.items():q[I[no]]=pt
 for j in range(1154,1250):
  i=I[j]
  if i<0:continue
  x,d,h=q[i];k=(j-1154)//16
  if j%16 not in range(2,11) and j<1247:continue
  if k==0:
   h+=np.interp(x,[0,10,15,19,22],[0.,-.3,-.15,-.2,0.])
  if k==1 and j>1174:h+=.18
  elev=np.interp(k,[0,1,2,3,4,5,6],[0.,.06,.19,.20,-.12,-.66,-.71])
  q[i]=x,aim(x,h,back)+elev,h
 for j in [1247,1248,1249]:
  q[I[j]]=.5*(q[I[1234+j-1247]]+q[I[1242-(j-1247)]])
  q[I[j],1]-=.12
 return q
def lipplate(q,back=.48):
 p=coords('Q.Lip')
 x,d,h=p.T
 # The insert curves with the aperture; it cannot be flattened onto the camera plane.
 h-=.32
 d[:]=aim(x,h,back)+.72+.10*(1.-np.arange(len(p))%3)
 return p
def summary(q):
 shapecheck(q);report(q,['mid','g.lower','g.alar','g.inner','zyg','g.jaw'],True)
 n,fn=face(q);nd,FN=face(REST)
 print('reversal',np.sum((n*nd).sum(2)<0),np.min((n*nd).sum(2)).round(2))
 edges=E
 for h0 in [242.,246,248.9,251,253,257,261,265,268,271,274,277,280,283,286,289,292]:
  x=q[edges,2];g=edges[(x.min(1)<=h0)&(x.max(1)>h0)]
  w=(h0-q[g[:,0],2])/(q[g[:,1],2]-q[g[:,0],2])
  loc=q[g[:,0]]+w[:,None]*(q[g[:,1]]-q[g[:,0]])
  j=loc[:,1].argmax()
  print(h0,'delta',round(float(loc[j,1]-profile(h0)),2),'peak x',round(float(loc[j,0]),2))

def quality(q):
 f=q[F];edge=unit(np.roll(f,-1,axis=1)-f)
 n=face(q)[1];s=(np.cross(edge,np.roll(edge,-1,axis=1))*n[:,None]).sum(-1)
 m=s.min(1)
 print('worst jacobian',[(R[F[j]].tolist(),round(float(m[j]),4))for j in np.argsort(m)[:5]])
 return m
def shape_reg(q,allow,threshold=.43,rigidity=.36):
 f=F[np.isin(F,allow).any(axis=1)];n0=face(P)[1][np.isin(F,allow).any(axis=1)]
 start=q.copy()
 def fun(x):
  v=start.copy();v[allow]+=x.reshape(-1,3)
  edge=np.roll(v[f],-1,axis=1)-v[f]
  length=np.maximum(np.linalg.norm(edge,axis=2,keepdims=True),1.e-12)
  unitv=edge/length
  a=np.roll(unitv,-1,axis=1)
  s=(np.cross(unitv,a)*n0[:,None,:]).sum(-1)
  low=np.minimum(s-threshold,0.)
  cost=(low**2).sum()*32.+rigidity*(x@x)
  der=32.*low[:,:,None]
  d=der*np.cross(a,n0[:,None])+np.roll(der*np.cross(n0[:,None],unitv),1,axis=1)
  g=(d-unitv*(unitv*d).sum(-1,keepdims=True))/length
  grad=np.zeros_like(q);np.add.at(grad,f,(np.roll(g,1,axis=1)-g))
  return .5*cost,grad[allow].ravel()+x*rigidity
 sol=minimize(fun,np.zeros(len(allow)*3),method='L-BFGS-B',jac=True,options=dict(maxiter=100,ftol=1.e-11))
 v=start.copy();v[allow]+=sol.x.reshape(-1,3);return v
def ear():
 q=np.asarray(json.loads((b/'ear155.json').read_text())[names[0]])*[100,-100,-100]+[0,0,732]
 out=shape_reg(q,I[[*range(693,757),262,263,393,426]],.36,.48)
 return out

def lipfit(back=.44):
 q=lipseed(back)
 start=ear()
 q[R<300]=start[R<300]
 q[(R>=693)&(R<1011)]=start[(R>=693)&(R<1011)]
 for i in [393,424,426]:q[I[i]]=start[I[i]]
 active=[327,328,329,356,357,358,359,386,387,388,389,417,418,420,446,447,476,477,479,508,509,510,511,540,541,542,543,544,572,573,574]+[j for j in range(1154,1195) if I[j]>=0 and REST[I[j],0]>0]
 active=[j for j in active if I[j]!=-1 and j not in label]
 ids=I[active]
 st=np.tile([.064,.042,.105],(M,1))
 st[R>=1151]=[.135,.04,.23];st[R>=1183]=[.36,.42,.48]
 st[I[[356,386,387,542]]]=[.38,.48,.84]
 st[I[[540,541,543,544,572,573,574]]]=[.16,.43,1.1]
 anchors={'g.lower':.30,'g.inner':.75,'g.alar':.83,'zyg':0.45,'low':.8,'g.infra':1.12,'g.jaw':.83}
 ts=np.vstack([c_samples(k,2.32) for k in anchors])
 weights=np.concatenate([np.full(len(c_samples(k,2.32)),f)for k,f in anchors.items()])
 use=(ts[:,0]<51.)&(ts[:,2]>240.)
 def rules(v,add):
  for alt in [False,True]:
   rows,w,p,d=closest(v,ts[use],alt)
   for ind,wt,g,sc in zip(rows,w,ts[use],weights[use]):add(ind,wt,g,.71*sc)
  for h0 in np.arange(251.,294.,1.7):
   x=v[E,2];e=E[(x.min(1)<=h0)&(x.max(1)>h0)]
   t=(h0-v[e[:,0],2])/(v[e[:,1],2]-v[e[:,0],2])
   w=np.stack([1-t,t],1)
   j=(w*v[e,1]).sum(1).argmax()
   add(e[j],w[j],[0.,profile(h0),h0],[0.,.105,0.])
  for i0,(x0,h0) in {1156:(16.1,269.1),1157:(22.6,271.0),1158:(24.1,274.2),1159:(22.4,277.15),1160:(16.3,279.),418:(18.,265.1),477:(17.6,282.7),417:(9.9,263.45),476:(9.,283.8)}.items():
   add(np.array([I[i0]]),np.ones(1),[x0,0.,h0],[.53,0.,.57])
  for no in [386,417,476,508,1155,1161,1171,1177]:
   i=I[no];x,d,h=v[i];add(np.array([i]),np.ones(1),[x,aim(x,h,back),h],[0.,1.1,0.])
  for no in [386,417,476,418,387,1155,1156,1157,1158,1159,1160,1161,1171,1172,1173,1174,1175,1176,1177]:
   add(np.array([I[no]]),np.array([1.]),q[I[no]],[.12,.72,.29])
 out=fair(q,ids,st,rules,rounds=4)
 return shape_reg(out,ids,.36,.56)


