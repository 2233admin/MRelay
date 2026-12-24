from m8light import *
from collections import defaultdict,Counter
def trace_oral_quads(faces,labels,coords):
 # The only seed is the three control vertices along the centre of the closed lip.
 # Every ring after that follows the opposite edges of the next band of quads.
 core={1247,1248,1249}
 def edge(a,b):return (min(a,b),max(a,b))
 def edges(row):
  return [edge(a,b) for a,b in zip(row,row[1:]+row[:1])]
 adj=defaultdict(set);neighbors=defaultdict(set)
 for i,f in enumerate(faces):
  for a,b in edges(f):
   adj[a,b].add(i);neighbors[a].add(b);neighbors[b].add(a)
 inside=set(i for i,f in enumerate(faces)if any(labels[v]in core for v in f))
 assert inside and all(len(faces[i])==4 for i in inside)
 rim=defaultdict(set)
 for e in set(e for i in inside for e in edges(faces[i])):
  if len(adj[e]&inside)==1:
   a,b=e;rim[a].add(b);rim[b].add(a)
 if not rim or not all(len(v)==2 for v in rim.values()):raise ValueError('口缝核心没有唯一边界')
 start=max((v for v in rim if abs(coords[v][0])<1e-6),key=lambda i:coords[i][2])
 loop=[start,max(rim[start],key=lambda i:coords[i][0])]
 while len(loop)<len(rim):
  u,v=loop[-2:];nxt=next(iter(rim[v]-{u}))
  if nxt in loop:raise ValueError('口缝边界提前闭合')
  loop.append(nxt)
 assert start in rim[loop[-1]]
 rings=[];joins=[];poles=[]
 for depth in range(15):
  assert len(loop)==len(set(loop)) and all(len(adj[e])==2 for e in edges(loop))
  rings.append(loop)
  poles.append([i for i in loop if len(neighbors[i])!=4])
  strip=[adj[e]-inside for e in edges(loop)]
  if not all(len(fs)==1 for fs in strip):break
  strip=[next(iter(fs)) for fs in strip]
  if len(set(strip))!=len(loop) or not all(len(faces[j])==4 for j in strip):break
  match=defaultdict(set)
  for a,b,j in zip(loop,loop[1:]+loop[:1],strip):
   f=faces[j]
   for i,k in ((a,b),(b,a)):
    side=[m for m in f if m!=k and edge(i,m) in edges(f)]
    assert len(side)==1
    match[i].add(side[0])
  if any(len(pts)!=1 for pts in match.values()):break
  following=[next(iter(match[i]))for i in loop]
  if len(set(following))<len(loop) or set(following)&set(loop):break
  if not all(e in adj for e in edges(following)):break
  joins.append(strip);inside.update(strip);loop=following
 else:raise ValueError('环线没有在口周分流处结束')
 return rings,joins,poles

def network(v):
 mirror=np.arange(len(v));mirror[v[:,0]>1e-8]=np.arange(len(v),len(v)+sum(v[:,0]>1e-8))
 orig=np.r_[np.arange(len(v)),np.where(v[:,0]>1e-8)[0]]
 pv=v[orig].copy();pv[len(v):,0]*=-1
 rr,ff,pp=trace_oral_quads(F.tolist()+mirror[F[:,::-1]].tolist(),R[orig],(pv*np.array([1,-1,-1])+[0,0,732])/100)
 loops=orig[np.array(rr)]
 assert len(loops)==6 and len(set(map(len,loops)))==1
 return loops[:,:loops.shape[1]//2+1],orig[pp[-1]],orig,mirror
L8,P8,orig8,mirror8=network(base8)
lIDs=R[L8];lHalf=base8[L8]
def ringcheck(v):
 r=chart(v)[L8]
 tan=np.diff(r,axis=1);rad=np.diff(r,axis=0)
 turn=degrees((unit(tan[:,1:])*unit(tan[:,:-1])).sum(-1))
 mer=degrees((unit(rad[1:])*unit(rad[:-1])).sum(-1))
 print('radial steps',np.round(np.linalg.norm(rad,axis=-1),2))
 print('radial turn',np.round(mer,1))
 print('half loop turn',np.round(turn,1))

