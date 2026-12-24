from qFacePlanes import *
v2a=toq(readface('qal2')['co'])
def sweep(V,amount=1.):
 x,d,h=V.T
 U=V.copy()
 def g(a,b,c,r):return np.exp(-((x-a)/c)**2-((h-b)/r)**2)
 # Spread the cheek tangency across the lateral pad. Ease outer commissure into the lip ring.
 delta=2.2*g(36,262,17,16)+1.38*g(26,249,16,8)+1.56*g(36,275,12,10)-1.62*g(14,271,10,10)-1.18*g(11,263,9,9)-.88*g(20,279,9,6)
 sel=(d>38)&(h>237)&(h<292)&(x<66)&((R<570)|((R>=1154)&(R<1180))|((R>=1302)&(R<=1307))|((R>=1022)&(R<=1027)))
 sel&=~np.isin(R,[355,356,325,1307,1306,1170,1178,416,385])
 opt=np.where(sel)[0]
 U[opt,1]+=amount*delta[opt]
 for i,d0 in [(1154,84.96),(1155,85.55),(1156,87.84),(1171,82.92),(1172,83.54),(1173,83.47),(1174,82.51),(1175,80.58),(1176,79.27),(1177,78.22),(1161,77.25),(1162,77.22),(417,87.43),(386,89.66)]:U[I[i],1]=d0
 st=np.full_like(V,[.40,1.08,.51])
 st[(R>=1154)&(R<1180)]=[.52,1.25,.76]
 st[(R>=1300)]=[.86,1.66,1.32]
 st[I[[1154,1171,386,417,1161,1162,1177]]]=[1.26,2.9,1.47]
 st[I[[327,1026,1027,1022,1023,1024,1025]]]=[.81,1.45,1.15]
 st[I[[387,418,1156,1157,1158,1159,1160,477]]]=[.46,1.36,.66]
 def rules(v,add):
  flowrules(v,add,opt,.69)
  for i in opt:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.62,np.full(len(t),.38/len(t))]
   add(l,w,w@U[l],[.58,.8,.58])
 return soften_mid(1.75,U,opt,st,rules,1.86,3)

