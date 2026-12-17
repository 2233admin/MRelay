from m11fair import *
edges11=np.unique(np.sort(np.c_[F.ravel(),np.roll(F,1,axis=1).ravel()],axis=1),axis=0)
def space11(ids):
 use=np.isin(edges11,mov11).any(1)&np.isin(edges11,ids).all(1)
 omit=(R[edges11].max(1)>=1170)&(R[edges11].max(1)<1300)
 links=edges11[use&~omit]
 start,end=np.searchsorted(ids,links).T
 le=np.linalg.norm(ref11[links[:,0]]-ref11[links[:,1]],axis=-1)
 lo=le*.76;hi=le*1.30
 lo=np.maximum(np.minimum(1.68,.95*le),lo)
 def test(p):
  dif=p[end]-p[start];l=np.maximum(np.linalg.norm(dif,axis=1),1.e-8)
  e=l-np.clip(l,lo,hi);g=np.zeros_like(p)
  w=360.;dd=dif*(w*e/l)[:,None];np.add.at(g,end,dd);np.add.at(g,start,-dd)
  return w*(e@e),g
 return test
local11.update(space11=space11)
code11=exec11.replace(" def value(u):"," space=space11(ids)\n def value(u):").replace("  Em,gm=bound11(v)","  Ea,ga=space(v);L+=Ea;grad+=ga\n  Em,gm=bound11(v)")
assert "space=space11(ids)" in code11 and "Ea,ga=space(v)" in code11
exec(code11,local11)
def minedge(z):
 links=edges11[np.isin(edges11,mov11).any(1)&~np.isin(R[edges11],np.r_[1154:1250]).any(1)]
 ds=np.linalg.norm(z[links[:,0]]-z[links[:,1]],axis=1)
 print('tight',R[links[ds.argmin()]],round(float(ds.min()),4))

