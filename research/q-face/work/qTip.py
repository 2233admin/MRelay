from qNoseFit import *
from qSmoothC import hinges
v3=toq(readface('qsC3')['co'])
def tip(v3,seamW=.65,stretch=1.0):
 x,d,h=v3.T
 part=(x<23)&(d>67)&(h>218)&(h<267)&((R<418)|(R>=1300)&(R<1350))
 opt=np.where(part&~np.isin(R,[*label,280,385,416]))[0]
 guide=v3.copy()
 for j,dd,dh,dx in [(325,-.17,.14,0),(1310,-.32,.19,0),(355,-.35,-.12,0),(1320,-.28,.1,0),(1311,.31,-.58,.23),(1301,.38,-.38,0),(356,.38,-.31,.28),(1321,.33,-.21,.08),(1313,.40,0,.1),(1312,.42,-.26,0),(1302,.17,0,0),(1303,.19,.0,0),(301,.25,-.10,0)]:
  guide[I[j]]+=np.array([dx,dd,dh])*stretch
 st=np.full_like(p,[.72,1.43,1.03])
 st[(R>=1300)&(R<1350)]=[1.06,1.57,1.18]
 st[I[[325,1310,1317,1307,1320,356,1321,300]]]=[1.32,3.46,1.79]
 st[I[[281,301,327,357,387,417]]]=[1.41,1.94,1.81]
 st[I[355]]=[0.,7.9,6.6]
 def rules(v,add):
  flowrules(v,add,opt,.72)
  for i in opt:
   js=list(graph[i]);ind=np.r_[i,js];w=np.r_[.45,np.full(len(js),.55/len(js))]
   add(ind,w,w@guide[ind],[.56,.86,.57])
 return soften_mid(seamW,guide,opt,st,rules,1.44,3)
def ridge(V):
 p=V[F];n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 x,d,h=p.mean(1).T;idx=np.where((np.sum(p[:,:,0]==0,1)==2)&(d>66)&(h>232)&(h<262))[0]
 idx=idx[h[idx].argsort()]
 print('ridge',np.round(2*np.degrees(np.arcsin(n[idx,0])),1))

