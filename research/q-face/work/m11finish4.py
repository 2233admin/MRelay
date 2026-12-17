from m11last import *
V11=toq(readface("mouth11polish0")["co"])
P11=toq(readface("mouth11polish0")["lip"])
cs=1/np.sqrt(1+.65**2)
m11=np.array([[1.,0,0],[0,-.65*cs,cs],[0,cs,.65*cs]])
o11=V11[I[1247]]
t11=(V11-o11)@m11.T
def relax11(factor=1.):
 out=V11.copy()
 sample=t11[L8].copy()
 arcs=np.array([
 [[0,2.08,3.88,5.20,5.60,4.71,3.78,1.91,0],[-1.10,-.80,.01,.98,2.28,3.32,3.31,2.39,1.90]],
 [[0,2.88,5.32,7.02,7.66,6.70,5.26,2.84,0],[-2.04,-1.64,-.51,.87,2.52,4.14,4.56,4.05,3.68]],
 [[0,4.12,7.68,10,10.89,10.04,7.72,4.17,0],[-3.44,-2.9,-1.41,.71,2.96,5.09,6.43,6.50,6.2]],
 [[0,5.92,11.14,14.63,15.92,14.74,11.27,6.11,0],[-5.78,-5.06,-2.80,.22,3.56,6.88,9.13,10.03,9.94]],
 [[0,8.52,16.12,21.64,23.73,21.93,16.45,8.87,0],[-9.6,-8.57,-5.47,-1.25,3.86,9.34,13.19,15.01,15.35]]
 ]).transpose(0,2,1)
 ids=L8[1:].ravel()
 q=t11[ids].copy();dx=factor*(arcs.reshape(-1,2)-q[:,:2])
 # Move along the fitted local quadratic, including reflected vertices.
 region=t11[np.isin(R,s11)&(V11[:,2]>256)&(V11[:,2]<291)&(V11[:,0]<42)]
 region=np.r_[region,region[region[:,0]>0]*[-1,1,1]]
 for idx,(a,delta) in enumerate(zip(q,dx)):
  x,y,z=(region-a).T
  w=np.exp(-.5*(x*x+y*y)/max(1.45,.35*np.linalg.norm(a)+.9)**2)
  b=np.c_[x,y,x*x,x*y,y*y]
  co=np.linalg.lstsq(b*w[:,None],z*w,rcond=1e-6)[0]
  u,v=delta;q[idx,2]+=np.dot(co,[u,v,u*u,u*v,v*v])
 q[:,:2]+=dx
 out[ids]=q@m11+o11
 snap=fitseam11(out.copy(),V11)
 group=L8[1]
 # Keep the creased edge unchanged and remove acute corners in its next support loop.
 change=snap[group]-out[group]
 normal=normals8(out)[group]
 change[:,1]=-np.sum(change*normal,axis=1)/normal[:,1]
 out[group]+=change*.39
 p=P11.copy();p[:,1]=contact(out,p)+.103
 return out,p
def arcview(v):
 left=np.array([np.r_[row,row[-2:0:-1]] for row in L8])
 x=v[left].copy();x[:,9:,0]*=-1
 e=unit(np.roll(x,-1,axis=1)-x)
 print('arc',degrees((np.roll(e,1,axis=1)*e).sum(2)).max(1).round(1))
 s=np.linalg.norm(np.diff(x,axis=0),axis=-1)
 print('spoke ratios',np.max(s[1:]/s[:-1],axis=1).round(2))
 d=dihed(v)
 print('outer bend',sorted([(round(float(a),1),x)for x,a in d.items()if any(1154<=t<1250 for t in x)and min(x)<1186],reverse=True)[:3])

