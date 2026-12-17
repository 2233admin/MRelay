from m11smooth import *
B11=toq(readface('mouth11b0')['co'])
L11=toq(readface('mouth11b0')['lip'])
from scipy.optimize import least_squares
def fitseam11(v,base):
 fix=I[[1247,1248,1249,1238]]
 free=np.setdiff1d(L8[:2].ravel(),fix)
 fs=F[np.isin(F,free).any(1)]
 q=v[:,[0,2]];rest=base[:,[0,2]]
 e0=unit(np.roll(rest[fs],-1,axis=1)-rest[fs])
 X=q.copy();ii=np.arange(X.size).reshape(X.shape)
 active=np.setdiff1d(ii[free].ravel(),ii[X[:,0]==0,0])
 def det(e):
  t=np.roll(e,-1,axis=1)
  return e[:,:,0]*t[:,:,1]-e[:,:,1]*t[:,:,0]
 signs=np.sign(det(e0).mean(1))[:,None]
 sp=np.array([.5,1.25,2.3,3.5,4.])
 def at(p):
  X.flat[active]=p
  f=X[fs];edge=np.roll(f,-1,axis=1)-f
  length=np.linalg.norm(edge,axis=-1);a=unit(edge)
  fits=det(a)*signs
  out=[(X[free]-q[free])*np.array([1.,1.85]),np.minimum(fits-.58,0)*5.8,(a-e0)*.2,np.minimum(length-.44,0)*5.]
  return np.concatenate([item.ravel()for item in out])
 opt=least_squares(at,X.ravel()[active].copy(),max_nfev=50,ftol=1.e-8)
 at(opt.x)
 v[:,[0,2]]=X
 return v
def crease11(base=B11,dep=.096,rim=.052,shade=.91,lower=.051,center=272.15,width=4.52,rise=2.10,depthPad=.0,slightly=.0):
 v=base.copy()
 def path(x):return center+rise*((.44*(np.asarray(x)/width)**2+.56*((1.+(np.asarray(x)/width*3.7)**2)**.5-1.)/((1.+3.7**2)**.5-1.)))
 # Work in projected frontal coordinates. The vertical section at the mouth is oblique.
 cols=np.array([0,1.51,2.95,4.52])*width/4.52
 seam=np.array([1247,1248,1249,1238])
 xp=cols;yp=path(xp)
 outer=[
 ([0,1.55,3.05,4.15,4.52,4.05,2.90,1.48,0],[-.45,-.54,-.60,-.48,0,.57,.80,.72,.67]),
 ([0,2.00,3.86,5.00,5.65,5.14,3.72,1.90,0],[-1.12,-1.10,-1.09,-1.17,.28,1.,1.36,1.55,1.60])]
 for j,(xs,dy) in enumerate(outer):
  x=np.array(xs)*width/4.52
  h=path(np.minimum(width,x))+dy
  if j==1:h=center+np.array([-.85,-.57,.02,.79,1.94,2.61,2.76,2.06,1.55])
  v[L8[j],0]=x;v[L8[j],2]=h
 v[I[seam],0]=xp;v[I[seam],2]=yp
 guide=deflect11()
 v=fitseam11(v,base)
 # The two lip edges share the existing six-edge closed seam, feathering towards the commissures.
 for j,ids in enumerate([L8[0],L8[1],L8[2],L8[3],I[seam]]):
  x,h=v[ids,0],v[ids,2]
  ox,oh=base[ids,0],base[ids,2]
  d=base[ids,1]+guide.ev(h,x)-guide.ev(oh,ox)
  rho=(np.minimum(x/width,1.))**2
  if j==0:extra=np.r_[np.full(4,rim),0.,np.full(4,lower)]*(1.-.84*rho)
  if j==1:extra=np.r_[np.full(4,.41*rim),0.,np.full(4,lower*.84)]*(1.-rho)
  if j==2:extra=lower*.35*(1.-rho)*(np.arange(9)>=5)
  if j==3:extra=lower*.13*(1.-rho)*(np.arange(9)>=5)
  if j==4:extra=-dep*(1.-rho*.96)
  v[ids,1]=d+extra+depthPad*np.exp(-((h-273.)/4.4)**2-(x/6.1)**2)
 q=L11.copy().reshape(9,3,3)
 x=np.array([0.,.78,1.51,2.24,2.95,3.51,3.99,4.30,4.51])*width/4.52
 middle=path(x)
 spread=shade*np.array([.51,.50,.462,.424,.372,.309,.235,.155,.053])
 q[:,:,0]=x[:,None]
 q[:,:,2]=middle[:,None]+spread[:,None]*[-1.,0.,1.]
 q=q.reshape(-1,3)
 q[:,1]=contact(v,q)+.086+slightly
 return v,q
def inspect11(v,p):
 print('pout',p.min(0).round(2),p.max(0).round(2))
 p=v[F];e=unit(np.roll(p,-1,axis=1)-p)
 n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 m=np.cross(e,np.roll(e,-1,axis=1))
 val=(m*n[:,None,:]).sum(-1).min(1)
 active=np.isin(F,I[np.r_[1186:1195,1202:1211,1218:1227,1234:1243,1247:1250]]).any(1)
 print('min',val[active].min(),'quad',R[F[np.where(active)[0][val[active].argmin()]]])
 print('d',[(i,round(float(v),1))for i,v in sorted(dihed(v).items(),key=lambda t:-t[1])if min(i)>=1186 and max(i)<1250][:5])

