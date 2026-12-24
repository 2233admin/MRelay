from m11contour import *
D11=toq(readface('mouth11d1')['co'])
LP11=toq(readface('mouth11d1')['lip'])
def round11(ret=1.3,full=1.25,top=1.7,rad=39.,shade=2940.,nasal=.67,jaw=.84,soft=.6):
 base=unify11(ret,nose=.75,pad=-.14,blend=full,radius=rad,up=top)
 x,d,h=base.T
 for k in mov11:
  aa=x[k];b1=h[k]
  # Widen and fair the supporting cheek along both horizontal and diagonal sections.
  broad=np.exp(-((aa-32.)/15.)**2-((b1-253.)/5.9)**2)
  bulge=np.exp(-((aa-27.)/17.)**2-((b1-264.)/6.9)**2)
  base[k,1]+=soft*(1.2*broad-1.36*bulge)
 v=soften11(base,shade=shade,pin=1.46,rounds=5)
 v=jaw11(v,jaw)
 xx,dd,hh=v.T
 for k in mov11:
  v[k,1]+=nasal*(np.exp(-((hh[k]-251.6)/3.7)**2-(xx[k]/5.35)**2)-.58*np.exp(-((hh[k]-256.8)/3.3)**2-(xx[k]/6.)**2))
 return crease11(v,dep=.123,rim=.060,lower=.086,shade=.94,center=272.24,width=4.51,rise=1.92,slightly=.017)
def projection11(v):
 mask=(R<691)|((R>=1020)&(R<1060))|(R>=1154)
 edges=np.unique(np.sort(np.column_stack([F.ravel(),np.roll(F,1,axis=1).ravel()]),axis=1),axis=0)
 a,b=v[edges[mask[edges].all(1)]].transpose((1,0,2))
 yy=np.arange(250.,289.,2.)
 mask=(a[:,2,None]>yy)!=(b[:,2,None]>yy)
 dx=(yy-a[:,2,None])/np.where(mask,(b[:,2]-a[:,2])[:,None],1.)
 h=np.max(np.where(mask,a[:,1,None]+(b[:,1]-a[:,1])[:,None]*dx,-np.inf),axis=0)
 return h
def checksum11(q,p):
 profile=projection11(q)
 print('max(profile error)',np.round([np.mean((profile-ref9.mean(0))**2)**.5,np.abs(profile-ref9.mean(0)).max()],2))
 print('deltas',np.round((profile-ref9.mean(0))[::3],2))
 print('section rows D',np.round(slice10(q,[0,8,16,24,32],[265.,273.,278.]),2))
 d=dihed(q)
 print("max bends",sorted([(round(float(a),1),x)for x,a in d.items()if any(t in s11 for t in x)],reverse=True)[:4])
 print('motion',np.max(abs(q-D11),axis=0).round(2),np.max(abs(p-LP11),axis=0).round(2))

