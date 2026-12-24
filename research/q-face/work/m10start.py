from m9spacing import *
q0=toq(readface('oral9done')['co'])
def slice10(q,values,levels):
 out=np.empty((len(levels),len(values)));out[:]=-np.inf
 pts=np.stack(np.meshgrid(values,levels),axis=-1)
 for tri in [F[:,:3],F[:,[2,3,0]]]:
  loc=q[tri]
  use=(loc[:,:,1].max(1)>65)&(loc[:,:,2].min(1)<max(levels))&(loc[:,:,2].max(1)>min(levels))&(loc[:,:,0].min(1)<=max(values))
  for t in loc[use]:
   a,b,c=t[:,[0,2]]
   A=np.stack([b-a,c-a])
   if abs(np.linalg.det(A))<1.e-7:continue
   u=(pts-a)@np.linalg.inv(A)
   valid=(u.min(-1)>=-1.e-7)&(u.sum(-1)<=1+1.e-7)
   out=np.maximum(out,np.where(valid,t[0,1]+u@(t[1:,1]-t[0,1]),-np.inf))
 return out
def cross10(q):
 print(slice10(q,np.arange(0.,36.,4.),[258,260,262,264,266,268,270,272,274,276,278,280]).round(1))
def inspect10(z):
 # projection at the supplied underside view, X and depth; -(d*cos(3deg)-h*sin(3deg)) as image y.
 r=z[L8];ca=np.cos(np.pi/60.);sa=np.sin(np.pi/60.)
 p=r[:,:,1]*ca-(r[:,:,2]-270)*sa
 edges=unit(np.diff(np.stack((r[:,:,0],p),axis=-1),axis=1));inner=degrees((edges[:,1:]*edges[:,:-1]).sum(-1))
 print('center slope',np.rad2deg(2.*np.arctan2((p[:,1]-p[:,0]),(r[:,1,0]-r[:,0,0]))).round(2))
 print('outside depths',p[-1].round(2),'inside',p[-2].round(2))
 print('upper mouth center H',r[:,0,2].round(2),'outer',r[-1,:,2].round(2))
 print('upper radius',np.round(np.linalg.norm(np.diff(r,axis=0),axis=2)[-2:,:],1))

