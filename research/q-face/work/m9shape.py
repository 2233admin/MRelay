from m9ease import *
def smooth9(amp=1.,barrier=1100.,shade=460.,pos=6.,stiff=1.,passes=4,first=v9):
 v=first
 ns8.update(kk=290.,position8=pos,force8=1340.,hard9=barrier,loops=lIDs,stiff8=6500.,th8=.79,intensity=shade,restNormals=v)
 scale=np.full_like(v,[1.1,2.,1.4])*stiff
 scale[I[np.r_[327:331,357:361,390,421,448,480,509:511,1316:1318,1305]]]*=9.
 scale[I[lIDs[-2]]]*=21.
 scale[I[[1157,476,477,388,418,419,1156,1158]]]*=2.8
 scale[I[lIDs[-1]]]*=[2.45,4.3,2.8]
 scale[I[np.r_[385,416,1307,1154,1162]]]*=4.
 def guide(z,add):
  flowrules(z,add,free9,.67)
  def target(i,p,w):
   j=I[i];add(np.array([j]),np.ones(1),v[j]+(np.array(p)-v[j])*amp,w)
  target(1306,[8.16,92.91,257.96],[4.1,2.9,3.9])
  target(386,[8.33,92.08,260.67],[6.6,3.8,5.1])
  target(417,[8.06,90.23,263.66],[3.5,3.1,3.1])
  target(1307,[0.,91.98,259.38],[1.,7.6,4.4])
  target(385,[0.,90.33,262.09],[1.,6.45,5.6])
  target(416,[0.,88.13,265.00],[1.,3.4,3.2])
  target(446,[29.5,88.38,271.64],[2.5,2.3,2.3])
  target(478,[27.54,83.94,278.54],[1.7,1.83,2.23])
  target(419,[29.91,90.43,267.89],[2.33,2.2,2.5])
  target(388,[24.17,93.11,263.41],[2.1,1.9,2.2])
  target(418,[19.34,93.14,261.97],[2.2,2.11,2.5])
  target(1158,[23.,87.62,272.86],[2.13,2.22,2.24])
  target(1159,[20.23,83.54,278.26],[1.95,2.36,2.17])
  n=normals8(z)
  for row,chain in enumerate(chains9):
   for a,b,c in zip(chain,chain[1:],chain[2:]):
    if b not in oral9 or b==1157:continue
    inds=I[[a,b,c]];A,B,T=z[inds]
    p,r=np.linalg.norm(A-B),np.linalg.norm(T-B)
    f=(.85*r/(p+r)+.075)
    w=np.array([-f,1.,f-1])
    norm=n[I[b]];sag=norm.dot(w@z[inds])
    gain=2.37 if b in [446,419,386,478,1306] else .86
    add(inds,w,norm*sag*.92,gain)
 return ns8['soften_mid'](1.1,v,free9,scale,guide,1.,passes)

mid9=toq(readface("oral9mix")["co"])
def make9(ff,ids,rm,j,k,force=1.,loopgain=1.):
 # Penalize bends of actual quad normals and turns of edge chains independently.
 a,b,c,d=ff.T
 limits=np.zeros(len(j));gain=np.zeros(len(j))
 values=dihed(v9)
 for p,r in enumerate(rm):
  edge=tuple(sorted(map(int,r)))
  if not any(v in oral9 or 1186<=v<=1194 for v in edge):continue
  degree=values.get(edge,180.)
  limit,amount=180.,0.
  if degree>19.:
   limit,amount=min(degree-.4,22.65),5500.
  if edge in [(389,419),(419,446),(446,478),(388,418),(388,389),(478,510)]:
   limit,amount=18.25,8100.
  if edge in [(328,357),(328,329),(390,420),(420,447),(447,479),(358,359),(359,389)]:
   limit,amount=22.55,11200.
  if edge in [(1306,1316),(386,1306),(386,417),(417,418),(1305,1306),(386,387),(1306,1307),(416,417),(385,386)]:
   limit,amount=min(degree+.36,10.05),7650.
  if any(v in lIDs[-1] for v in edge):
   limit,amount=min(degree+1.45,8.12),8900.
  if any(v in lIDs[-2] for v in edge) and not any(v in lIDs[-1] for v in edge):
   limit,amount=min(degree+1.,6.3),8200.
  if all(1186<=v<=1194 for v in edge):limit,amount=min(degree+.12,6.69),31500.
  limits[p]=limit;gain[p]=amount
 use=gain>0;gain=gain[use]*force;limits=2*np.sin(np.pi/360*limits[use]);j=j[use];k=k[use]
 row={int(R[v]):idx for idx,v in enumerate(ids)}
 ts=[]
 def addchain(v,goals,weights):
  for i,(goal,w) in enumerate(zip(goals,weights)):
   if w<=0:continue
   aa,bb,cc=[row[int(t)]for t in v[i:i+3]]
   ts.append((aa,bb,cc,goal,w))
 addchain(lIDs[-1],[18,30,43,35,30,25,20],[95,145,405,205,127,130,115])
 addchain(lIDs[-2],[24,28,36,34,30,27,20],[55,85,265,210,78,63,52])
 addchain(chains9[2],[17,26,23],[68,105,50])
 addchain(chains9[3],[21,27,25],[69,109,60])
 addchain(chains9[4],[20,28],[44,76])
 addchain(chains9[5],[6.6,6.3,5.,4.2,4.],[226,323,317,148,122])
 addchain(chains9[6],[14,12,9,9,9],[153,247,148,111,86])
 addchain(chains9[1],[20,24,27],[79,125,51])
 addchain([388,1157,1158,1159],[29,31],[73,110])
 addchain([389,419,446,478,510],[16,19,17],[55,94,60])
 T=np.array(ts)
 x,y,z=T[:,:3].astype(int).T
 turns=2*np.sin(T[:,3]*np.pi/360.)
 linegain=T[:,4]*loopgain
 def scatter(q,g,n):
  return np.array([np.bincount(q,weights=q0,minlength=n)for q0 in g.T]).T
 def differentiate(A):
  size=np.maximum(1e-8,np.linalg.norm(A,axis=1,keepdims=True))
  m=A/size
  def retro(G):
   return (G-m*(G*m).sum(1)[:,None])/size
  return m,retro
 def evaluate(v):
  s=v[c]-v[a];t=v[d]-v[b]
  n,back=differentiate(np.cross(s,t))
  q=n[j]-n[k]
  length=np.maximum(np.linalg.norm(q,axis=1),1e-8)
  err=np.maximum(0.,length-limits)
  E=np.sum(gain*err*err)
  di=q*(err*gain/length)[:,None]
  zeta=back(scatter(j,di,len(ff))-scatter(k,di,len(ff)))
  ds=np.cross(t,zeta);dt=np.cross(zeta,s)
  grad=scatter(c,ds,len(v))+scatter(d,dt,len(v))-scatter(a,ds,len(v))-scatter(b,dt,len(v))
  f,db=differentiate(v[y]-v[x]);r,dr=differentiate(v[z]-v[y])
  w=f-r
  L=np.maximum(1e-8,np.linalg.norm(w,axis=1));e=np.maximum(0.,L-turns)
  dfr=w*(e*linegain/L)[:,None]
  E+=np.sum(linegain*e*e)
  da=db(dfr);dc=dr(-dfr)
  grad+=scatter(y,da-dc,len(v))+scatter(z,dc,len(v))-scatter(x,da,len(v))
  return E,grad
 return evaluate
newcode=codeD.replace(" def value(u):",patch9+"\n sharp9=make9(ff,ids,rm,j,k,scale9,weight9)\n def value(u):")
newcode=newcode.replace("  E8,g8=","  Eh,gh=sharp9(v);L+=Eh;grad+=gh\n  E8,g8=")
newcode=newcode.replace("  L+=.5*(penalty*intense*intense).sum()", """  high=np.maximum(0.,warp-.0521)
  L+=.5*cost9*(high*high).sum()
  L+=.5*(penalty*intense*intense).sum()""").replace("  zz=penalty*intense*e","  zz=(penalty*intense+cost9*high)*e")
ns8.update(make9=make9,cost9=96000.)
exec(newcode,ns8)
def polish9(scale=1.,weight=1.,amp=.86,**kw):
 ns8.update(scale9=scale,weight9=weight)
 return smooth9(amp=amp,barrier=1150.,**kw)
def result9(z):
 measure9(z)
 print('turn',np.round([turn9(z,lIDs[-1]).max(),turn9(z,lIDs[-2]).max(),turn9(z,chains9[5]).max(),turn9(z,chains9[6]).max()],2))

