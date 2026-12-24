from qSaddle import *
v2=toq(readface('qsC2')['co'])
def patch(v2,fac=1.,asp=.75,normal=.76):
 x,d,h=v2.T
 supra=((R>=1019)&(R<=1029))|((R>=1039)&(R<=1049))|((R>=1059)&(R<=1069))
 sel=((h>=234)&(h<280)&(x<=76)&(d>=31)&(R<490))|supra|((R>=1154)&(R<=1159))|((R>=1300)&(R<=1355))|(R==1357)
 opt=np.where(sel&~np.isin(R,[*label,355,1170,416,1154,385,300]))[0]
 st=np.full_like(q,[.48,.68,.72])
 st[(R>1038)&(R<1070)]=[.64,.99,.91]
 st[(R>1058)&(R<1070)]=[1.26,1.65,1.55]
 st[(R>=1300)&(R<1350)]=[.78,1.43,.85]
 st[I[[325,1310,1317,1307,1320,356,1321]]]=[1.43,3.41,1.79]
 st[I[[327,328,329,357,358,359,387,388,389,418,1157,1025,1026,1027]]]=[.34,.60,.48]
 st[I[[1019,1039,1059,1029,1049,1069]]]*=2.05
 guide=v2.copy()
 # Roll the acute centre ridge only at the tip and the first tangent ring.
 guide[I[[356,1321,1311,1316]],1]+=[.55,.38,.33,.08]
 guide[I[[356,1321,1311,1316]],2]+=[.04,-.03,-.21,-.1]
 # Keep cross sections sampled along their original normals.
 def rules(v,add):
  flowrules(v,add,opt,asp)
  for i in opt:
   js=list(graph[i]);ind=np.r_[i,js];w=np.r_[.54,np.full(len(js),.46/len(js))]
   add(ind,w,w@guide[ind],[.49,normal,.51])
 return soften(guide,opt,st,rules,fac,3)
def hinges(Q):
 pts=Q[F]
 norm=unit(np.cross(pts[:,2]-pts[:,0],pts[:,3]-pts[:,1]))
 mp={}
 for i,f in enumerate(R[F]):
  for j,k in zip(f,np.roll(f,-1)):
   e=tuple(sorted((int(j),int(k))))
   mp.setdefault(e, []).append(i)
 for zone,rng in [('lower',(1020,1069)),('nose',(1300,1322))]:
  rp=sorted([(round(float(degrees(norm[i]@norm[j])),2),a)for a,o in mp.items() if len(o)==2 for i,j in [o] if rng[0]<=min(a)<=rng[1] and max(a)<=rng[1] and Q[I[a[0]],2]>=230], reverse=True)
  print(zone,rp[:3])

