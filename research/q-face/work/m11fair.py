from m11round import *
E11=toq(readface('mouth11e0')['co'])
def shade11(f,ids,q,energy):
 i,j,k,l=f.T
 prev=np.roll(f,1,axis=1).ravel();nxt=np.roll(f,-1,axis=1).ravel()
 at=f.ravel()
 cen=q[:,0]==0
 H=normal_operator(q,f,ids,energy)
 target=goal11[ids];wg=scale11[ids,None]
 
 def scatter(idx,t):
  return np.stack([np.bincount(idx,weights=p,minlength=len(q))for p in t.T],axis=1)
 def unitg(x):
  z=np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1.e-10)
  n=x/z
  def rev(g):return (g-n*np.sum(g*n,axis=1,keepdims=True))/z
  return n,rev
 def apply(v):
  s=v[k]-v[i];t=v[l]-v[j]
  normal,dnormal=unitg(np.cross(s,t))
  left,dleft=unitg(v[prev]-v[at]);right,dright=unitg(v[nxt]-v[at])
  cs=np.clip(np.sum(left*right,axis=1),-.9999999,.9999999)
  angles=np.arccos(cs)
  summed=scatter(at,(normal[:,None,:]*angles.reshape(-1,4,1)).reshape(-1,3))
  summed[cen,0]=0
  nm,dnm=unitg(summed)
  dnm0=H@nm
  energy=float(np.sum(nm*dnm0))
  g=wg*(nm-target);energy+=float(np.sum(g*(nm-target)));dnm0+=g
  dz=dnm(dnm0);dz[cen,0]=0
  grad=dz[at].reshape(-1,4,3)
  fn=dnormal((grad*angles.reshape(-1,4,1)).sum(1))
  dA=-np.sum(grad*normal[:,None,:],axis=-1).ravel()/np.sqrt(1.-cs*cs)
  gl=dleft(dA[:,None]*right);gr=dright(dA[:,None]*left)
  gs=np.cross(t,fn);gt=np.cross(fn,s)
  derivative=scatter(k,gs)-scatter(i,gs)+scatter(l,gt)-scatter(j,gt)
  derivative+=scatter(prev,gl)+scatter(nxt,gr)-scatter(at,gl+gr)
  return energy,derivative
 return apply

def compute_normal_goal(z,st=6.2):
 n=normals8(z)
 # Fit a differentiable target to the wider cheek and jaw, including the mirrored neighbours.
 mirrored=np.r_[z,z[z[:,0]>0]*[-1,1,1]]
 v=np.r_[n,n[z[:,0]>0]*[-1,1,1]]
 out=n.copy()
 for j in mov11:
  if R[j]>=1170 and R[j]<1300:continue
  d=mirrored-z[j]
  c=np.exp(-.5*((d*d).sum(-1)/st**2))*np.maximum(0,np.sum(v*n[j],axis=1))**2
  u=np.cross(n[j],[0,0,1.]);u/=np.linalg.norm(u)
  b=np.cross(n[j],u)
  X=np.column_stack([np.ones(len(v)),d@u,d@b])
  ok=c>1e-4
  out[j]=np.linalg.lstsq(X[ok]*c[ok,None]**.5,v[ok]*c[ok,None]**.5,rcond=1e-7)[0][0]
 return unit(out)
def round12(amt=1.22,fee=2450,shade=3300,ret=1.15,nose=.36,st=7.,radius=42):
 global goal11,scale11
 z=E11.copy()
 goal11=compute_normal_goal(z,st)
 scale11=np.zeros(len(z))
 for i in mov11:
  x,d,h=z[i]
  weight=1. if x<49 and 239<h<280 else .35
  if 1154<=R[i]<=1250:weight=.25
  goal11[i]=normals11[i]+amt*(goal11[i]-normals11[i])
  scale11[i]=weight*fee
 goal11=unit(goal11)
 local11.update(shadegrad=shade11)
 v,p=round11(ret,1.46,1.9,radius,shade,nose,.90,.28)
 return v,p
normals11=normals8(E11)

