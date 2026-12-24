from qJawFinish import *
r=readface('finJ0');Q=toq(r['co'])
X,Y,H=Q.T
local=np.flatnonzero((X<40)&(Y>64)&(H>251)&(H<297))
lip=toq(r['lip'])
def info(nums):
 for ii in nums:
  print(' '.join('%d %.1f/%.2f/%.2f'%(j,*Q[I[j]])for j in ii))

ang=np.arctan(.65);ca,sa=np.cos(ang),np.sin(ang)
def chart(v):
 x,d,h=v.T
 return np.stack([x,ca*(h-274.5)-sa*(d-82),sa*(h-274.5)+ca*(d-82)],-1)
def back(v):
 x,t,w=v.T
 return np.stack([x,82+ca*w-sa*t,274.5+sa*w+ca*t],-1)
def rings(a):
 return [np.arange(k,k+9)for k in np.arange(1154,1235,16)]+[np.arange(1247,1250)]
rings6=rings(Q)
def listing6(v):
 v=chart(v)
 for rr in [[355,1320,1317,1307,385,416],*rings6,[475,507,539],[417,418,387,388,389,419,446,478,477],[1190,1174,1158,446,447]]:
  print(rr[0],' '.join('%.1f/%.1f/%.2f'%tuple(v[I[j]])for j in rr))
from m6basis import *
from qNoseFit import soften_mid
def plan6():
 z=chart(Q).copy()
 ring=[
 [[0,-5.46],[5.15,-5.24],[9.94,-4.31],[13.51,-3.06],[14.72,-.59],[13.29,3.55],[10.07,5.57],[5.23,6.44],[0,6.42]],
 [[0,-4.0],[3.38,-3.34],[6.11,-2.21],[8.49,-.96],[9.22,1.05],[8.08,2.87],[6.01,3.88],[3.06,4.07],[0,3.99]],
 [[0,-3.01],[2.42,-2.54],[4.36,-1.55],[6.08,-.34],[6.8,1.04],[6.1,2.35],[4.42,2.69],[2.31,2.12],[0,1.90]],
 [[0,-2.27],[1.79,-1.96],[3.47,-1.15],[4.89,-.14],[5.51,.98],[4.84,1.81],[3.55,1.50],[1.82,.81],[0,.49]],
 [[0,-1.79],[1.26,-1.61],[2.41,-1.14],[3.46,-.48],[4.23,.58],[3.58,.89],[2.44,.36],[1.26,-.19],[0,-.45]],
 [[0,-1.27],[1.26,-1.10],[2.43,-.68]]]
 for rid,vals in zip(rings6[1:],ring):
  z[I[rid],:2]=vals
 n=np.r_[np.concatenate(rings6),385,386,416,417,418,475,476,477]
 ix=I[n];x,t,_=z[ix].T
 w=surface6(x,t)
 f=np.ones(len(ix));f[np.isin(n,[418,475,476,477,385,386])]=.48
 f[np.isin(n,[1157,1158,1159,1160])]=.36
 z[ix,2]+=f*(w-z[ix,2])
 v=back(z)
 for j in [385,386,416,417,418,475,476,477,*range(1154,1163)]:
  k=I[j]
  v[k,2]=.84*Q[k,2]+.16*v[k,2];v[k,1]+=(Q[k,2]-v[k,2])*.64
 return v
def measure(v):
 q=v[F];e=unit(np.roll(q,-1,axis=1)-q);ct=np.cross(e,np.roll(e,-1,axis=1))
 ns=unit(ct);twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 n=unit(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1]))
 corner=(ct*n[:,None,:]).sum(-1).min(1)
 for k in [1154,1170,1186,1202,1218,1234]:
  sel=(R[F].min(1)>=k)&(R[F].min(1)<k+16)&(R[F].max(1)<1250)
  j=np.argmin(np.where(sel,corner,9));b=np.argmax(twist*sel)
  print(k,'rms/max',np.round([np.mean(twist[sel]**2)**.5,twist[b]],2),R[F[b]],'min',round(float(corner[j]),2),R[F[j]])
 j=corner.argmin();print('worst',round(float(corner[j]),3),R[F[j]])
def stats6(v):
 fids=np.where(np.isin(R[F],np.concatenate(rings6)).any(1))[0]
 p=v[F];n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 edges={}
 for j in fids:
  for k,l in zip(F[j],np.roll(F[j],1)):
   a=tuple(sorted([k,l]))
   edges.setdefault(a,[]).append(j)
 a=[];b=[]
 for e,pp in edges.items():
  if len(pp)<2:continue
  angle=float(degrees(np.array([(n[pp[0]]*n[pp[1]]).sum()]))[0])
  a.append((angle,list(R[list(e)])))
  if min(R[list(e)])>=1170:b.append((angle,list(R[list(e)])))
 for ar in [a,b]:
  print('bend',len(ar),np.round(np.percentile([i[0]for i in ar],[50,90,100]),2),[l[1]for l in sorted(ar,reverse=True)[:3]])

