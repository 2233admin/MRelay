from m6solve import *
from scipy.optimize import minimize
def spacing(v):
 idx=I[np.r_[1170:1179,1186:1195,1202:1211,1218:1227,1234:1243,1247:1250]]
 ff=F[np.isin(F,idx).any(1)]
 a=ff.ravel();b=np.roll(ff,1,axis=1).ravel();c=np.roll(ff,-1,axis=1).ravel()
 w=chart(v)
 p=w[:,:2].copy();start=p[idx].copy()
 flex=np.select([R[idx]<1186,R[idx]<1202,R[idx]<1218,R[idx]<1234],[.95,.60,.42,.32],default=.19)[:,None]
 def fun(u):
  u=u.reshape(-1,2).copy();u[start[:,0]==0,0]=0
  p[idx]=start+u*flex
  s=p[b]-p[a];t=p[c]-p[a]
  ls=np.linalg.norm(s,axis=1,keepdims=True);lt=np.linalg.norm(t,axis=1,keepdims=True)
  s=s/ls;t=t/lt
  co=(s*t).sum(1,keepdims=True)
  viol=np.sign(co)*np.maximum(0.,abs(co)-.78)
  g=245.*viol+.36*co
  v1=g*(t-co*s)/ls;v2=g*(s-co*t)/lt
  grad=np.zeros_like(p)
  np.add.at(grad,a,-v1-v2);np.add.at(grad,b,v1);np.add.at(grad,c,v2)
  val=.5*((u*u).sum()+245.*(viol**2).sum()+.36*(co**2).sum())
  grad=grad[idx]*flex+u;grad[start[:,0]==0,0]=0.
  return val,grad.ravel()
 out=minimize(fun,np.zeros(2*len(idx)),method='L-BFGS-B',jac=True,options={'maxiter':150,'ftol':1e-11})
 fun(out.x)
 w[idx,:2]=p[idx]
 w[idx,2]=surface6(*p[idx].T)
 result=v.copy();result[idx]=back(w[idx])
 return result
def contact(v,lip=lip):
 ff=F[np.isin(F,np.arange(len(R))[np.isin(R,np.r_[1170:1250])]).any(1)]
 tri=np.vstack([v[ff[:,i]]for i in ([0,1,2],[0,2,3],[1,2,3],[1,3,0])])
 cmp=[]
 for x,d,h in lip:
  p=tri[:,:,[0,2]];e=p[:,1]-p[:,0];f=p[:,2]-p[:,0];r=np.array([x,h])-p[:,0]
  def det(b,c):return b[:,0]*c[:,1]-b[:,1]*c[:,0]
  den=det(e,f)
  u=det(r,f)/np.where(abs(den)<1e-9,1e-9,den);z=det(e,r)/np.where(abs(den)<1e-9,1e-9,den)
  k=np.c_[1-u-z,u,z]
  dd=(k*tri[:,:,1]).sum(1)[k.min(1)>-1e-6]
  cmp.append(max(dd))
 return np.array(cmp)
def lipsupport(v,dist=.13):
 out=lip.copy()
 out[:,1]=contact(v)+dist
 return out
def save6(v,n,l):
 t=r.copy();t['co']=native(v);t['lip']=native(l)
 (b/(n+'.json')).write_text(json.dumps(t),encoding='utf8')
 print('active',sum(np.linalg.norm(v-Q,axis=1)>.0002),'lip depth range',np.round([min(l[:,1]-lip[:,1]),max(l[:,1]-lip[:,1])],2))

