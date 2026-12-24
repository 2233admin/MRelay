from m9profile import *
spacer9=125.
weight9mid=1850.
def guideprofile9(q,ids,cost,share):
 h=np.arange(254.5,286,.70)
 target=np.interp(h,h9,ref9.mean(0))
 depth0=side9(v9,h)[0];goal=depth0+share*(target-depth0)
 value,pairs,alpha=side9(q,h)
 keep=np.isin(pairs,free9).any(1)
 pts=pairs[keep]; at=np.searchsorted(ids,pts)
 a=alpha[keep]
 assert np.all(ids[at]==pts)
 n=np.interp(h[keep],h9,np.gradient(ref9.mean(0),2.))
 u=np.c_[np.zeros(len(n)),np.ones(len(n)),-n]
 u/=np.linalg.norm(u,axis=1)[:,None]
 axes=np.stack([u*(1-a[:,None]),u*a[:,None]],axis=1)
 rhs=(goal[keep]-value[keep])*u[:,1]+(axes*q[pts]).sum((1,2))
 # Constrain the tangent along the centreline from the underside of the nose into the lip support.
 mids=I[[1317,1307,385,416,1154,1170,1186,1202]]
 mv=np.searchsorted(ids,mids)
 assert np.all(ids[mv]==mids)
 theta=np.deg2rad([24.2,31.3,36.9,39.3,38.0,35.4,32.])
 direction=np.c_[np.zeros(len(theta)),np.cos(theta),np.sin(theta)]
 factors=weight9mid*np.array([.72,.95,1.,1.,1.12,1.3,1.1])
 section=ev9[np.isin(ev9,free9).any(1)]
 link=np.searchsorted(ids,section)
 assert np.all(ids[link]==section)
 start,end=link.T
 distance=np.linalg.norm(v9[section[:,1]]-v9[section[:,0]],axis=1)
 # Bound new compression in the supports feeding the oral fan.
 lower=.805*distance
 upper=np.maximum(distance*1.22,distance+.88)
 def fit(p):
  res=(axes*p[at]).sum((1,2))-rhs
  g=np.zeros_like(p);np.add.at(g,at,axes*(cost*res)[:,None,None])
  slope=(direction*np.diff(p[mv],axis=0)).sum(1)
  a=(factors*slope)[:,None]*direction
  g[mv[1:]]+=a;g[mv[:-1]]-=a
  spans=p[end]-p[start]
  mag=np.maximum(1.e-7,np.linalg.norm(spans,axis=1))
  dev=mag-np.clip(mag,lower,upper)
  constrain=spacer9*dev/mag
  np.add.at(g,end,constrain[:,None]*spans)
  np.add.at(g,start,-constrain[:,None]*spans)
  return cost*res@res+np.sum(factors*slope*slope)+spacer9*dev@dev,g
 return fit
new9=newcode.replace("  spring=pull(Q,ids,position8)","  spring=pull(Q,ids,position8)\n  contour9=guideprofile9(Q,ids,fitwt9,share9)")
new9=new9.replace("  epos,gpos=spring(v)","  ep,gp=contour9(v);L+=ep;grad+=gp\n  epos,gpos=spring(v)")
ns8.update(guideprofile9=guideprofile9)
exec(new9,ns8)
def resolve9(w=30.,frac=.34,strength=3.15,pos=32,shade=1150.,passes=5,pin=1.6,cost=285000.):
 ns8.update(fitwt9=w,share9=frac,cost9=cost)
 return polish9(strength,4.6,amp=.9,shade=shade,pos=pos,passes=passes,stiff=pin)
def see9(z):
 p=side9(z)[0];q0=side9(v9)[0]
 d=dihed(z)
 print('profile, depth, peak, move, angle',np.round([np.mean((p-ref9)**2)**.5,np.mean(dist8(z)**2)**.5,np.linalg.norm(z-v9,axis=1).max(),np.linalg.norm(z-i90,axis=1).max(),turn9(z,lIDs[-1]).max()],3))
 print('Δ',(p-q0)[3:18].round(2))
 probe7(z)

