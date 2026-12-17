from qProject import *
v7a=toq(readface("qal7")['co'])
lip0=toq(readface("qsC4")['lip'])
def relief(v,step=1.94,edge=1.,fac=1.97):
 x,d,h=v.T
 def gauss(i,j,u,e):return np.exp(-((x-i)/u)**2-((h-j)/e)**2)
 g=v.copy()
 # Fade out tangentially, retaining a single rigid lip margin and the original expression.
 rigid=(R>=1186)&(R<1300)
 k=smooth((h-251)/13.)*smooth((294-h)/12.)
 lift=step*k*(1.-smooth((x-7)/14.))
 pad=-1.86*gauss(19,265,8.8,11)-1.78*gauss(20,277,8.,9.)-.76*gauss(27,271,9,9)+1.59*gauss(39,267,11,15)+.89*gauss(36,280,10,9)
 hold=~np.isin(R,[1170,1171,1177,1178,1161,1162])
 sel=((R<575)&(h>242)&(h<295)&(d>35)&(x<65))|((R>=1302)&(R<=1307))|((R>=1154)&(R<1182))
 opt=np.where(sel&hold)[0]
 g[opt,1]+=(lift+edge*pad)[opt]
 g[rigid|~hold,1]+=step
 for j,delta in [(385,step*.84),(416,step*1.06),(1154,step*1.07),(1307,step*.37),(1306,step*.33),(386,step*.73),(417,step*.87),(1155,step*.97),(1172,step*.81),(1173,step*.36),(1176,step*.77)]:g[I[j],1]=v[I[j],1]+delta
 st=np.full_like(v,[.36,1.34,.46]);st[(R>=1154)&(R<=1178)]=[.57,1.1,.64]
 st[I[[385,416,1154,417,386,1307,1155,1306]]]=[1.05,3.6,1.6]
 st[I[[356,355,326,327,1302,1303,1304,1305]]]=[2.69,3.67,2.9]
 st[I[[387,418,1156,1157,1158,1159,419,357,358,388,389]]]=[.34,1.25,.49]
 st[(h>285)]*=1.75
 def rules(v,add):
  flowrules(v,add,opt,.75)
  for i in opt:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.59,np.full(len(t),.41/len(t))]
   add(l,w,w@g[l],[.47,.72,.51])
 return soften_mid(1.46,g,opt,st,rules,fac,3)
def withMouth(v,name,lift):
 dump(v,name,{'eye':[.98,-.18],'browOffset':.86,'lip':native(lip0+[0,lift,0])})

