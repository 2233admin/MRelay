from qJawFinish import *
from q5core import *
r=readface('earF')
q=toq(r['co'])
def prof():
 p=np.array([80.683,80.683,80.717,80.799,80.914,81.079,81.341,81.719,82.164,82.721,83.451,84.427,85.704,87.299,89.323,91.743,94.158,95.309,95.676,95.691,95.617,95.565,95.464,95.317,95.155,95.01,94.881,94.756,94.594,94.395,94.165,93.895,93.594,93.26,92.897,92.482,92.024,91.546,91.071,90.584,90.074,89.531,88.953,88.342,87.703,87.03,86.314,85.548,84.711,83.818,82.903,81.967,80.996,79.994,78.954,77.862,76.738,75.639,74.556,73.461,72.355])
 return [np.c_[p,232.+np.arange(len(p))]]
coeff,ncount=fairguide(q,R,prof())
X,Y,H=q.T
indices=np.flatnonzero(zone(q,R))
active=indices[(H[indices]>=223)&(H[indices]<=283)&(X[indices]<70)&~np.isin(R[indices],np.r_[1060:1151,1170:1250])]

import inspect
s=inspect.getsource(soften_mid).replace('135.,0.','135.,0.').replace('  bend=np.maximum(0.,warp-cutoff[:,None,None])','  bend=np.maximum(0.,warp-cutoff[:,None,None])\n  fair=alpha*fair0').replace(' fair=np.where(socket,',' fair0=np.where(socket,')
s=s.replace('  intense=np.maximum(0.,warp-.046)','  intense=np.maximum(0.,warp-.044)').replace('  L+=.5*(penalty*intense','  penalty*=beta\n  L+=.5*(penalty*intense')
ns=soften_mid.__globals__.copy()
ns.update(alpha=1.,beta=1.)
exec(s,ns)
soften_mid=ns['soften_mid']
def stats(q1):
 ix=active
 x,d,h=q1.T
 err=depth(coeff,x[ix],h[ix])-d[ix]
 print('fit',len(ix),'rms/peak', np.round([np.mean(err**2)**.5,max(abs(err))],3))
 facecheck(q1)
def fit(power=1.8, amount=1.,flowamt=.35,it=3):
 def guides(q1,add):
  flowrules(q1,add,active,flowamt)
  x,y,h=q1[active].T
  dz=depth(coeff,x,h)-y
  fx=(depth(coeff,x+.01,h)-depth(coeff,x-.01,h))/.02
  fy=(depth(coeff,x,h+.01)-depth(coeff,x,h-.01))/.02
  trans=np.c_[-fx,np.ones(len(active)),-fy]
  shift=trans*(dz/(trans**2).sum(1))[:,None]
  anchor=q1[active]+shift
  for k,i in enumerate(active):
   w=np.array([1.,.94,1.])
   if R[i]>=1040 and R[i]<=1070:w*=.74
   add(np.array([i]),np.ones(1),anchor[k],w*power)
 st=np.full_like(q,[1.35,.48,1.48])
 st[H>275]*=1.76
 st[(X>59)]*=1.32
 st[(R>=1040)&(R<=1070)]*=np.array([1.54,2.75,1.53])
 st[(R>=1154)&(R<=1185)]*=2.6
 st[np.isin(R,[1310,355,1320])]=[3.,1.94,1.68]
 st[np.isin(R,[1317,1307,385,416])]=[2.,1.16,1.2]
 return soften_mid(1.12,q,active,st,guides,fac=amount,rounds=it)
def put(q1,name):
 t=r.copy();t['co']=native(q1);(b/(name+'.json')).write_text(json.dumps(t),encoding='utf8')
 print('max change',round(float(np.max(np.abs(q1-q))),2), 'num',len(active))

