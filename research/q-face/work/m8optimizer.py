from m8loop import *
import scipy.sparse as sps
from collections import defaultdict
v80=toq(readface('loops8raw')['co'])
def normal_operator(q,faces,ids,energy):
 # Linear consistency of tangential derivatives of interpolated shading normals across triangles.
 rows=[];col=[];val=[]
 def add(indices,weights,coef):
  if coef<=0:return
  rows.extend([len(rows)//4]*4);col.extend(indices);val.extend(weights*coef)
 def hinges(i,j,k,l,amount):
  u=q[j]-q[i];den=np.dot(u,u)
  if den<1.e-7:return
  x,y=q[k]-q[i],q[l]-q[i]
  a=np.dot(x,u)/den;b=np.dot(y,u)/den
  rx,ry=x-a*u,y-b*u
  dx=np.linalg.norm(rx);dy=np.linalg.norm(ry)
  if min(dx,dy)<.06 or np.dot(rx,ry)>-.18*dx*dy:return
  t=dy/(dx+dy);w=1.-t
  coef=np.clip(6./(dx+dy),.24,2.1)
  wt=np.array([t*a+w*b-1.,-t*a-w*b,t,w])
  add([i,j,k,l],wt,amount*coef)
 nbr=defaultdict(list)
 for row in faces.tolist():
  for z in range(4):
   i,j,k,l=row[z:]+row[:z];nbr[min(i,j),max(i,j)].append((k,l))
  x,d,h=q[row].mean(0)
  if d>52 and 235<h<279 and x<51 and (R[ids[row]].max()<1185 or R[ids[row]].max()>1299):
   hinges(row[0],row[2],row[1],row[3],.92)
   hinges(row[1],row[3],row[0],row[2],.92)
 for (i,j),pair in nbr.items():
  if len(pair)!=2:continue
  a,b=pair
  x,d,h=(q[i]+q[j])*.5
  if h<=237 or h>281 or d<50 or x>54:continue
  if any(1061<=v<=1150 or 1186<=v<=1250 for v in R[ids[[i,j]]]):continue
  mult=1.42 if x<22 and h<267 else 1.
  for k in a:
   for l in b:hinges(i,j,k,l,.5*mult)
 M=sps.csr_matrix((val,(rows,col)),shape=(len(val)//4,len(q)))
 return energy*(M.T@M).tocsr()
def shadegrad(f,ids,q,energy):
 i,j,k,l=f.T
 prev=np.roll(f,1,axis=1).ravel();nxt=np.roll(f,-1,axis=1).ravel()
 at=f.ravel()
 cen=q[:,0]==0
 H=normal_operator(q,f,ids,energy)
 def scatter(idx,t):
  return np.stack([np.bincount(idx,weights=p,minlength=len(q))for p in t.T],axis=1)
 def unitg(x):
  z=np.maximum(np.sqrt(np.sum(x*x,axis=-1,keepdims=True)),1.e-10)
  n=x/z
  def rev(g):return (g-n*np.sum(g*n,axis=1,keepdims=True))/z
  return n,rev
 def apply(v):
  s=v[k]-v[i];t=v[l]-v[j]
  normal,dnormal=unitg(np.cross(s,t))
  left,dleft=unitg(v[prev]-v[at]);right,dright=unitg(v[nxt]-v[at])
  cs=np.clip(np.sum(left*right,axis=1),-.9999999,.9999999)
  angles=np.arccos(cs)
  summed=scatter(at,(normal[:,None,:]*angles.reshape(-1,4,1)).reshape(-1,3))
  summed[cen,0]=0
  nm,dnm=unitg(summed)
  dnm0=H@nm
  energy=float(np.sum(nm*dnm0))
  dz=dnm(dnm0);dz[cen,0]=0
  grad=dz[at].reshape(-1,4,3)
  fn=dnormal((grad*angles.reshape(-1,4,1)).sum(1))
  dA=-np.sum(grad*normal[:,None,:],axis=-1).ravel()/np.sqrt(1.-cs*cs)
  gl=dleft(dA[:,None]*right);gr=dright(dA[:,None]*left)
  gs=np.cross(t,fn);gt=np.cross(fn,s)
  derivative=scatter(k,gs)-scatter(i,gs)+scatter(l,gt)-scatter(j,gt)
  derivative+=scatter(prev,gl)+scatter(nxt,gr)-scatter(at,gl+gr)
  return energy,derivative
 return apply
# Include the loops traced on the mirrored mesh and their adjacent strips. The seam and inner support remain fixed.
sel8=np.r_[300,301,325:332,355:362,385:392,416:422,446:449,476:481,509:511,1023:1029,1301:1308,1310:1318,1320:1322,lIDs[-1],lIDs[-2]]
free8=I[sel8]
ns8=C7.copy()
code8=sv7.replace(" def value(u):",""" shade8=shadegrad(ff,ids,restNormals[ids],intensity)
 def value(u):""").replace("  err=W@v.ravel()-target","  E8,g8=shade8(v);L+=E8;grad+=g8\n  err=W@v.ravel()-target")
code8=code8.replace("penalty[region]+=7700.","penalty[region]+=15200.").replace('warp[region]-.045','warp[region]-.046')
ns8.update(shadegrad=shadegrad)
exec(code8,ns8)
def dorsal(v,amp=1.):
 target=v.copy()
 # Spread the tight alar turn onto the actual rows of the quad cage.
 goals={
  355:(0.,93.45,249.68),356:(2.93,93.38,249.92),1320:(0.,95.02,252.36),1321:(3.64,94.56,252.62),
  1310:(0.,88.15,244.88),1311:(3.41,88.55,245.63),1312:(6.49,90.17,247.23),
  1313:(7.19,92.84,250.19),1314:(7.60,94.02,252.77),1315:(7.84,94.01,255.00),
  1316:(4.96,94.26,255.62),1317:(0.,94.12,256.20),
  1301:(5.33,82.56,240.85),1302:(9.21,86.83,245.36),1303:(11.64,91.83,249.89),
  1304:(11.95,93.35,252.79),1305:(11.85,93.6,255.87),1306:(8.9,92.52,258.78),
  327:(16.73,89.22,248.94),357:(17.64,92.77,253.65),387:(17.91,93.84,258.10),
  328:(24.36,91.56,255.77),358:(23.94,94.08,259.7),388:(24.,93.57,263.93)}
 for j,k in goals.items():
  target[I[j]]+=(k-v[I[j]])*amp
 return target
def solve8(v,amt=1.,intensity=120.,kg=281.,pin=2.2,steps=3):
 target=dorsal(v,amt)
 ns8.update(kk=kg,intensity=intensity,restNormals=target)
 st=np.full_like(v,[.75,1.44,1.03])
 st[I[np.r_[300,301,325,326,330,331,361,391,421,448,476:481,509:511,1023:1029]]]*=2.
 st[L8[-1]]*=[2.,1.9,2.15]
 st[L8[-2]]*=[5.,8.,8.]
 def guide(z,add):
  flowrules(z,add,free8,.61)
  for i in free8:
   j=R[i]
   if j>=1300 or j in [355,356,327,328,357,387,358,388]:
    gain=pin if j>=1300 or j in [355,356] else pin*.67
    add(np.array([i]),np.ones(1),target[i],[1.62,gain,gain*1.09])
   if j in [387,388,358,478,446,477,509]:
    add(np.array([i]),np.ones(1),v[i],[1.,3.9,3.25])
   if j in [385,416,1307,386,417]:
    add(np.array([i]),np.ones(1),v[i],[2.2,4.7,4.63])
  for row,weight in zip(L8[-2:],[13.2,2.68]):
   for i in row:add(np.array([i]),np.ones(1),v[i],[weight,weight,weight])
 return ns8['soften_mid'](1.1,v,free8,st,guide,1.,steps)
def showmetric(v):
 p=shadegrad(F,np.arange(len(v)),base8,1.)
 print('smooth energy',round(p(v)[0],3));probe7(v);ringstats(v)

