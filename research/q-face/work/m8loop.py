from m8rings import *
from scipy.optimize import least_squares
s8=chart(base8)
def guide8(x,t):
 u=t.copy()
 for i in range(9):u=t+sa*warp6(x,u)
 return surface6(x,u)+ca*warp6(x,u)
def close8(c):return np.concatenate([c,c[:,-2:0:-1]*np.array([-1,1])],axis=1)
def vectors(v):
 length=np.maximum(np.linalg.norm(v,axis=-1),1e-9)
 return v/length[...,None],length
def process8(balance=1.,flow=1.,sizing=1.):
 start=s8[L8,:2].copy();dim=start.shape;xs=np.arange(start.size).reshape(dim)
 act=xs[2:].ravel();free=act[~np.isin(act,xs[:,[0,-1],0])]
 # Baseline constraints soften with distance from the independent lip line.
 flex=np.array([[1,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1],
 [.23,.28,.35,.42,.46,.42,.38,.34,.31],[.61,.84,1.17,1.39,1.23,1.28,1.15,1.,.78],
 [.68,1.35,2.25,2.98,2.36,1.73,1.18,.89,.73],
 [.29,.67,1.28,1.5,1.41,1.16,.68,.67,.43]])[...,None]
 # Use chord length per actual spoke. Keep tighter support along the seam.
 c0=close8(start);sprog=np.linalg.norm(np.diff(c0,axis=0),axis=-1)
 scale0=sprog.sum(0)
 ex=np.clip((scale0/np.maximum(sprog[0],.8))**.193,1.22,1.81)
 base=ex[None,:]**np.arange(len(sprog))[:,None]
 desired=scale0[None,:]*base/base.sum(0)[None,:]
 weights=np.array([.1,1.,1.,1.15,.98])[:,None]
 def decode(u):
  z=start.copy();z.flat[free]=u
  return z
 def fun(u):
  z=decode(u);q=close8(z)
  radial,dr=vectors(np.diff(q,axis=0))
  edges,ds=vectors(np.roll(q,-1,axis=1)-q)
  turn=edges-np.roll(edges,1,axis=1)
  radial_turn=np.diff(radial,axis=0)
  dL=np.log(dr/desired)
  mids=(q[:,:]+np.roll(q,-1,axis=1))*.5
  di,dm=vectors(np.diff(mids,axis=0))
  low=edges[:-1];up=edges[1:]
  R0=radial;R1=np.roll(radial,-1,axis=1)
  cross=lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
  jac=-np.stack([cross(low,R0),cross(low,R1),cross(up,R0),cross(up,R1)],axis=-1)
  # Smooth the longitudinal spokes and adjacent loop arc lengths, without forcing circular lips.
  res=[(z-start)/flex,flow*3.0*radial_turn,1.6*flow*np.diff(di,axis=0),sizing*1.3*dL*weights,
  sizing*.87*np.diff(np.log(dr),axis=0),1.5*balance*turn,1.35*balance*np.diff(edges,axis=0),
  .75*balance*np.log(ds/np.roll(ds,1,axis=1)), 1.24*balance*np.maximum(np.linalg.norm(turn,axis=-1)-.74,0),
  14.*np.minimum(jac-.45,0),.68*np.sum((low+up)*di,axis=-1)]
  return np.concatenate([a.ravel()for a in res])
 fit=least_squares(fun,start.flat[free].copy(),max_nfev=23,ftol=1e-7,gtol=1e-7)
 q=decode(fit.x)
 changed=L8[2:]
 p=s8.copy();p[changed,:2]=q[2:]
 # Interpolate height after sliding the knots across the same support, with fixed seam and visible lip.
 for row in range(2,6):
  ids=L8[row]
  x,t,w=p[ids].T;x0,t0,w0=s8[ids].T
  p[ids,2]=w0+(guide8(x,t)-guide8(x0,t0))*([0,0,1,1,.98,.72][row])
 out=base8.copy();out[changed.ravel()]=back(p[changed.ravel()])
 return out
def ringstats(v):
 r=chart(v)[L8];t=unit(np.diff(r,axis=1));s=unit(np.diff(r,axis=0))
 turns=degrees((t[:,1:]*t[:,:-1]).sum(-1));bend=degrees((s[1:]*s[:-1]).sum(-1))
 print('spoke turn',np.round([np.mean(bend**2)**.5,bend.max()],2),'ring peaks',np.round(turns.max(1),1),'gap',np.round(np.linalg.norm(np.diff(r[:,3],axis=0),axis=1),1))

