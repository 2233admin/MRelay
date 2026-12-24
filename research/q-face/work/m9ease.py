from m8final import *
v9=toq(readface('oral8')['co'])
oral9=np.r_[327:331,357:361,385:391,416:422,446:449,476:481,509:511,1305:1308,1316:1318,1154:1163,1170:1179]
free9=I[oral9]
chains9=[[1172,1156,418,387,357],[1156,1157,419,420,421],[1174,1158,446,447,448],[1175,1159,478,479,480],[1176,1160,477,509],[1317,1307,385,416,1154,1170,1186],[1316,1306,386,417,1155,1171,1187],[1305,1306,386,417,1155,1171],[389,419,446,478,510],[388,1157,1158,1159,1160]]
assert all(I[a] in graph[I[b]] for chain in chains9 for a,b in zip(chain,chain[1:]))
def turn9(v,chain):
 u=unit(np.diff(v[I[chain]],axis=0));return degrees((u[:-1]*u[1:]).sum(1))
def measure9(z):
 d=dihed(z)
 l=[(389,419),(419,446),(446,478),(388,418),(388,389),(386,417),(386,1306),(385,386),(416,417)]
 print('d',np.round([d[p]for p in l],1),'turn',np.round([turn9(z,chains9[i])[1]for i in [2,3,6,7]],1))
 print('delta',round(np.linalg.norm(v9-z,axis=1).max(),2),'guide',round(np.mean(dist8(z)**2)**.5,3))
 probe7(z)
patch9="""
 def on9(edges):
  return np.isin(np.sort(rm,axis=1)@[10000,1],np.sort(np.array(edges),axis=1)@[10000,1])
 qupper=on9([(328,357),(328,329),(357,1304),(358,387),(390,420),(420,447),(447,479),(507,508),(508,509),(359,389),(387,1305)])
 edge_limit[qupper]=np.minimum(edge_limit[qupper],.334)
 edge_gain[qupper]=np.maximum(edge_gain[qupper],3800.)
 outercheek=on9([(389,419),(419,446),(446,478),(478,510),(388,418),(388,389),(387,418)])
 transition=on9([(420,447),(447,479),(479,511),(420,390),(390,389),(477,478),(476,477),(476,1161),(387,386)])
 bridge=on9([(1306,386),(386,417),(386,387),(1305,1306),(417,418),(1155,417),(1307,1306),(385,386),(416,417)])
 for band,limit,coef in [(outercheek,.257,hard9),(transition,.35,hard9*.62),(bridge,.150,hard9*.67)]:
  edge_limit[band]=np.minimum(edge_limit[band],limit);edge_gain[band]=np.maximum(edge_gain[band],coef)
"""
exec(codeD.replace(" def value(u):",patch9+"\n def value(u):"),ns8)
def smooth9(amp=1.,barrier=1100.,shade=460.,pos=6.,stiff=1.,passes=4,first=v9):
 v=first
 ns8.update(kk=290.,position8=pos,force8=1340.,hard9=barrier,loops=lIDs,stiff8=6500.,th8=.79,intensity=shade,restNormals=v)
 scale=np.full_like(v,[1.1,2.,1.4])*stiff
 scale[I[np.r_[327:331,357:361,390,421,448,480,509:511,1316:1318,1305]]]*=9.
 scale[I[lIDs[-2]]]*=17.
 scale[I[[1157,476,477,388,418,419,1156,1158]]]*=1.45
 scale[I[lIDs[-1]]]*=[1.56,3.2,1.8]
 scale[I[np.r_[385,416,1307,1154,1162]]]*=4.
 def guide(z,add):
  flowrules(z,add,free9,.67)
  def target(i,p,w):
   j=I[i];add(np.array([j]),np.ones(1),v[j]+(np.array(p)-v[j])*amp,w)
  target(1306,[8.16,92.91,257.96],[4.1,2.9,3.9])
  target(386,[8.33,92.08,260.67],[6.6,3.8,5.1])
  target(417,[8.06,90.23,263.66],[3.5,3.1,3.1])
  target(1307,[0.,92.03,259.17],[1.,3.4,2.9])
  target(385,[0.,90.30,262.04],[1.,3.3,3.4])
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

