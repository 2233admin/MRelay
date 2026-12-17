from m6last4 import *
r7=readface('outer220');v7=toq(r7['co']);vref=v7.copy()
def save7(v,name):
 assert ((v[:,0]==0)==(v7[:,0]==0)).all()
 d=r7.copy();d['co']=native(v)
 (b/(name+'.json')).write_text(json.dumps(d),encoding='utf8')
def dihed(v):
 n=unit(np.cross(v[F[:,2]]-v[F[:,0]],v[F[:,3]]-v[F[:,1]]))
 edges={}
 for fi,f in enumerate(R[F]):
  for i,j in zip(f,np.roll(f,1)):edges.setdefault(tuple(sorted([int(i),int(j)])),[]).append(fi)
 return {e:float(np.degrees(np.arccos(np.clip(n[p[0]]@n[p[1]],-1.,1.)))) for e,p in edges.items() if len(p)==2}
def get(d,i,j):return d[tuple(sorted([i,j]))]
def summary7(v):
 d=dihed(v)
 z=[[1307,1306,386,385,416,417,1155,1154,1170,1171,1187,1186],[1317,1307,385,416,1154,1170,1186],[1306,386,417,1155,1171,1187],[387,418,1156,1172,1188],[358,388,1157,1158,1159,1160],[359,389,419,446,478,477]]
 for line in z:
  print(line[0], ' '.join('%d:%.1f'%(j,d.get(tuple(sorted([i,j])),0.))for i,j in zip(line,line[1:])))
 p=chart(v)
 print('centre',np.round(p[I[z[1]],2],3))
 def ang(row):
  line=p[I[row]]
  t,ww=line[:,1:].T
  print('sec',row[0],np.round(np.degrees(np.arctan2(np.diff(ww),np.diff(t))),2))
 ang(z[1]);ang(z[2])

