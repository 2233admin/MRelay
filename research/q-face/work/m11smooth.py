from m11vol import *
A11=toq(readface("mouth11a")["co"])
def form11(retract=.8,wing=.55,pad=.0,nose=.37):
 x,d,h=ref11.T
 bump=lambda a,b,c:np.exp(-((h-a)/b)**2-(x/c)**2)
 volume=newvol(oral=pad)
 jx=volume[:,0];jz=volume[:,2]
 shift=np.exp(-((jx-37.)/17.)**2)*np.exp(-((h-254)/11.5)**2)
 displacement=-retract*bump(255.,11.35,26.) +nose*bump(251.2,3.6,5.75)+wing*shift
 displacement+=.88*bump(242.,7.3,14.)+.63*bump(292.,6.5,22.)
 volume[mov11,1]+=displacement[mov11]*softstep(61,41,x[mov11])*softstep(298,292,h[mov11])
 return volume
# Normal-field and quad fairness are evaluated on the actual cage. Preserve the new rounded sagittal profile.
exec11=code8.replace('  E8,g8=shade8','  Em,gm=bound11(v);L+=Em;grad+=gm\n  E8,g8=shade8')
exec11=exec11.replace(' def value(u):',''' bound11=guard11(ff,ids,q0,ee,j,k)
 edge_gain[:]=0.
 variable11=np.isin(R[f],R[opt]).any(1)
 def value(u):''')
exec11=exec11.replace('  penalty[region]+=15200.',"""  region=variable11&(xx<64)&(hh>235)&(hh<296)&(dd>37)
  penalty[region]+=32000.""").replace('warp[region]-.046','warp[region]-.047')
exec11=exec11.replace('  L+=.5*(penalty*intense*intense).sum()',"""  crip=np.maximum(0.,warp-.061)
  L+=.5*(penalty*intense*intense).sum()+.5*110000.*(crip*crip).sum()""").replace('zz=penalty*intense*e','zz=(penalty*intense+110000.*crip)*e')
def guard11(ff,ids,q,ee,j,k):
 a,b,c,d=ff.T
 rm=R[ee]
 pt=q[ff].mean(1);x,depth,h=pt.T
 v=(q[j*0][:,0] if False else ref11[ee].mean(1))
 xm,dm,hm=v.T
 allowed=np.full(len(ee),19.)
 allowed[(hm>246)&(xm<34)]=14.
 allowed[(hm>=257)&(xm<28)]=10.0
 allowed[(hm>=265)&(xm<21)]=7.5
 allowed[(hm>=286)]+=4.
 allowed[(hm<247)]+=6.
 allowed[(hm<243)]+=7.
 allowed[(xm>49)]+=4.
 valid=np.isin(rm,s11).any(1)&(dm>37)&(hm<296)
 allowed[~valid]=170.
 allowed=np.deg2rad(allowed)
 tol=2*np.sin(.5*allowed)
 gain=np.where(valid,1800.,0.)
 seam=(q[ff,0]==0).sum(1)==2
 tip=seam&(h>242)&(h<287)&(depth>68)
 dl=np.where(tip,.040,2.)
 def scatter(i,u,n):
  return np.stack([np.bincount(i,weights=b,minlength=n)for b in u.T],axis=1)
 def fit(u):
  m=u[c]-u[a];n=u[d]-u[b];P=np.cross(m,n)
  L=np.maximum(np.linalg.norm(P,axis=1),1e-8)
  N=P/L[:,None]
  err=N[j]-N[k];mag=np.maximum(np.linalg.norm(err,axis=1),1e-8)
  diff=np.maximum(mag-tol,0.)
  e=(gain*diff*diff).sum()
  r=(gain*diff/mag)[:,None]*err
  g=scatter(j,r,len(ff))-scatter(k,r,len(ff))
  proj=N[:,0];extra=proj-np.clip(proj,-dl,dl)
  g[:,0]+=1850.*extra;e+=1850.*(extra*extra).sum()
  gd=(g-N*(g*N).sum(1)[:,None])/L[:,None]
  dm=np.cross(n,gd);dn=np.cross(gd,m)
  return e,scatter(c,dm,len(u))-scatter(a,dm,len(u))+scatter(d,dn,len(u))-scatter(b,dn,len(u))
 return fit
local11=ns8.copy()
local11.update(guard11=guard11)
exec(exec11,local11)
def soften11(base,shade=765.,pin=1.,rounds=4):
 local11.update(kk=260.,intensity=shade,restNormals=base)
 strength=np.full_like(base,[1.3,1.9,1.4])
 strength[I[np.r_[325,326,331,361,391,421,422,448,449,480,481,512,513,544,545,571:576,1023:1028]]]*=3.4
 strength[I[np.r_[1304:1308,1310:1318,1320:1322,355,356,385,416,475,507,539]]]*=3.0
 strength[L8[-1]]*=[4.,6.,3.]
 active=mov11[~np.isin(R[mov11],np.r_[1170:1250])]
 def guide(z,add):
  flowrules(z,add,active,.69)
  for i in active:
   j=R[i]
   if j>=1300 or j in [325,355,385,416,475,507,539]:add(np.array([i]),np.ones(1),base[i],[2.3,4.,3.65])
   if j in lIDs[-1]:add(np.array([i]),np.ones(1),base[i],[2.67,5.8,3.66])
   if j in [358,359,387,388,389,390,418,419,446,478,328,329,330,1024,1025,1026]:add(np.array([i]),np.ones(1),base[i],[.65,2.4,1.3])
  for i,j in [(1154,1155),(385,386),(416,417),(1307,1306),(1162,1161),(475,476)]:
   add(I[[i,j]],np.array([1.,-1.]),[0,.15,-.28],[0,4.,3.2])
 dst=local11['soften_mid'](12.,base,active,strength*pin,guide,1.,rounds)
 return dst
def outcome11(q):
 diff=q-ref11
 print('peak deltas',abs(diff).max(0).round(2),'profile',q[I[[1317,1307,385,416,1154,1247,1162,475]],1].round(1))
 quality11(q)

