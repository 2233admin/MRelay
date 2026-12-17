from topoflow import *
def readface(n):return json.loads((b/(n+'.json')).read_text())
src=readface('baseQ2')
q=toq(src['co']);assert np.array_equal(R,src['vid']) and np.array_equal(F,src['faces'])
X,D,H=q.T
def listing(r0,QQ=q):
 for row in r0: print(" ".join(('%d:%g/%g/%g'%(i,*np.round(QQ[I[i]],1))) for i in row if I[i]>=0))
edges=np.unique(np.sort(np.stack([F.ravel(),np.roll(F,1,axis=1).ravel()],axis=1)),axis=0)
def sliceD(Q,xs,hs):
 a=Q[edges][:,0];z=Q[edges][:,1]
 print('D at widths',xs)
 for h in hs:
  keep=(a[:,2]>h)!=(z[:,2]>h)
  p=a[keep]+(z[keep]-a[keep])*((h-a[keep,2])/(z[keep,2]-a[keep,2]))[:,None];p=p[(p[:,1]>5)&(p[:,0]>=0)]
  p=p[p[:,0].argsort()]
  print(h,' '.join(f'{y:.1f}'for y in np.interp(xs,p[:,0],p[:,1])))
def facecheck(Q,verbose=False):
 p=Q[F];e=unit(np.roll(p,-1,axis=1)-p);ct=np.cross(e,np.roll(e,-1,axis=1))
 n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 ns=unit(ct);twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 x,d,h=p.mean(1).T
 near=(x<25)&(d>68)&(h>236)&(h<270)
 orbit=(x>=25)&(x<77)&(h>232)&(h<273)&(d>28)&(R[F].max(1)<1071)
 for k,sel in zip(['nasal','cheek'],[near,orbit]):
  print(k,'twist RMS/max',np.round([np.mean(twist[sel]**2)**.5,max(twist[sel])],2),'corner',np.round(np.sum(ct*n[:,None,:],-1)[sel].min(),3))
  if verbose:
   print('peak',[(R[F[j]].tolist(),round(float(twist[j]),1))for j in np.argsort(-twist*sel)[:4]])
def out(Q,n):
 t=src.copy();t['co']=native(Q);(b/(n+'.json')).write_text(json.dumps(t))
 print(n,'moved',np.sum(np.max(abs(Q-q),1)>.01),'maxXYZ',np.max(abs(Q-q),0).round(2))
def linesN(P,seq):
 n=normals(P)
 u=np.c_[np.arctan2(n[:,0],n[:,1]),np.arcsin(n[:,2])]
 for seq0 in seq:
  print(' '.join('%d:%d,%d'%(j,*np.round(np.degrees(u[I[j]]))) for j in seq0))
chains=[[1028,1027,1026,1025,1024,1023,1022,1021],[326,327,328,329,330,331,1350],[1303,1304,357,358,359,360,361,1352],[1305,386,387,388,389,390,391],[416,417,418,419,420,421],[1154,1155,1156,1157,446,447],[1086,1066,1046,1026,328,358,388,419,446],[1084,1064,1044,1024,330,360,390,420,447],[1082,1062,1042,1022,1350,1352,1354,422]]

p=toq(readface('qsN1')['co'])
def fit_patch(p,am=1.0,smooth=1.0):
 x,d,h=p.T
 supra=((R>=1020)&(R<=1028))|((R>=1040)&(R<=1048))|((R>=1060)&(R<=1067))
 plane=(x>8)&(d>25)&(h>233)&(h<=281)&(R<550)
 sel=plane|supra|np.isin(R,[*range(1350,1356),1357,*range(1155,1160),1302,1303,1304,1305])
 opt=np.where(sel&~np.isin(R,[*label,326,301]))[0]
 guide=p.copy()
 def gauss(x0,z0,rx,rz):return np.exp(-((x-x0)/rx)**2-((h-z0)/rz)**2)
 # Fan out the foreshortened transition between the lower orbital ridge and malar pad.
 delta=1.6*gauss(34,251,17,7)+1.14*gauss(48,254,16,9)+.61*gauss(19,249,9,7)+1.12*gauss(44,265,14,8)-.39*gauss(27,264,10,6)
 mask=np.ones(len(p));mask[(R>=1040)&(R<1050)]=.42;mask[(R>=1060)&(R<1070)]=.12
 guide[opt,1]+=(delta*mask*am)[opt]
 stiff=np.full_like(q,[.22,.48,.29])
 stiff[R>=1350]=[.23,.45,.34]
 stiff[supra]=[.54,.72,.65]
 stiff[(R>=1060)&(R<=1067)]=[2.3,2.61,2.77]
 stiff[(R>=1300)&(R<1330)]=[1.69,1.7,1.44]
 stiff[(R>=1155)&(R<1180)]=[.35,.96,.47]
 stiff[I[[386,417,1155,327]]]=[.6,1.33,.78]
 stiff[I[[328,358,388,389,359,357,387,418,1157]]]=[.15,.37,.29]
 def rules(v,add):
  flowrules(v,add,opt,.65)
  for i in opt:
   js=list(graph[i]);ind=np.r_[i,js];w=np.r_[.47,np.full(len(js),.53/len(js))]
   add(ind,w,w@guide[ind],[.31,.61,.32])
 return solve(guide,opt,stiff,rules,smooth,3)

