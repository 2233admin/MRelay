from m6n2 import *
vn=toq(readface('n6w0')['co'])
maskN=np.r_[327,328,329,330,357:362,387:392,417:422,446:449,476:481,508:511,1155:1162,1171:1177]
iiN=I[maskN]
ns2=ns.copy()
s2=sx.replace('(xx<62)&(hh>237)','(xx<68)&(hh>235)').replace('penalty[region]+=3900.','penalty[region]+=9000.').replace('warp[region]-.048','warp[region]-.045')
s2=s2.replace(' sel[(pt.mean(1)[:,0]<13)&(pt.mean(1)[:,2]<257)]=.44',''' hinge=(x>16.)&(x<34.)&(h>257.)&(h<280.)&(d>71.)
 firm=np.isin(rm,[1157,1158]).any(1)
 edge_gain[hinge&firm]=kk*6.1
 edge_limit[hinge&firm]=.236
 edge_gain[hinge&~firm]=kk*1.68
 edge_limit[hinge&~firm]=.307
 crest=(x>12)&(x<38)&(h>248)&(h<260)&(d>74)
 edge_gain[crest]=kk*2.5
 edge_limit[crest]=.385

 edge_limit[(x>=28)&(h>258)&(h<280)&(d>52)]=.317
 edge_gain[(x>=28)&(h>258)&(h<280)&(d>52)]=kk*1.42
 sel[(pt.mean(1)[:,0]<13)&(pt.mean(1)[:,2]<257)]=.44''')
exec(s2,ns2)
def soften_outer(k=420.,st0=1.):
 ns2['kk']=k
 st=np.full_like(vn,[1.55,3.38,2.22])*st0
 st[I[[328,329,330,357,358,387,417,418,421,448,476,477,478,479,480,508,509,510]]]*=[1.7,2.,2.]
 st[I[np.r_[1171:1177]]]=[21.,80.,75.]
 st[I[[1157,1158,388,419,446]]]=[.75,2.62,1.67]
 def guide(v,add):
  flowrules(v,add,iiN,.52)
  for j in [387,358,388,477,478,446,1157,1158]:
   i=I[j]
   add(np.array([i]),np.ones(1),vn[i],([.34,4.73,4.68] if j in [477,478,446]else[.34,3.45,2.73]))
 return ns2['soften_mid'](1.05,vn,iiN,st,guide,.92,4)
def metricC(q):
 p=q[F];n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 e=unit(np.roll(p,-1,axis=1)-p);ct=np.cross(e,np.roll(e,-1,axis=1))
 ns=unit(ct);twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 neig=np.isin(R[F],maskN).any(1)
 edges={}
 for i,ids in enumerate(F):
  for a,b in zip(ids,np.roll(ids,1)):
   edges.setdefault(tuple(sorted([int(R[a]),int(R[b])])),[]).append(i)
 data=[]
 for (a,b),ff in edges.items():
  if len(ff)==2 and (a in maskN or b in maskN):
   data.append((float(np.degrees(np.arccos(np.clip(np.dot(*n[ff]),-1.,1.)))),a,b))
 print('mean/peak twist',np.round([np.mean(twist[neig]**2)**.5,twist[neig].max()],2))
 for label,grp in [('cheek',data),('outer',[(an,a,b)for an,a,b in data if 1154<=b<=1162 and a<1163]),('mouth',[(an,a,b)for an,a,b in data if a>=1170])]:
  print(label,' '.join('%.1f %d-%d'%u for u in sorted(grp,reverse=True)[:3]))
 print('shift',round(float(np.max(abs(q-vn))),3),'n',np.sum(np.linalg.norm(q-vn,axis=1)>.0002))

