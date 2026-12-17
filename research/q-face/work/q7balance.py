from q7broad import *
vA=toq(readface('broad7live')['co'])
scope7=np.r_[327:331,357:362,386:392,417:422,446:449,476:481,508:513,1024:1027,1304,1305,1306,1155:1162,1171:1177]
A7=I[scope7]
cage7={
1155:(7.42,-8.46,.315),1156:(15.56,-10.27,2.27),1157:(22.61,-10.91,3.89),1158:(22.05,-5.47,3.68),1159:(20.05,1.74,3.15),1160:(14.52,6.5,2.04),
417:(8.85,-13.50,.76),418:(17.32,-15.96,2.44),388:(23.48,-15.28,3.61),419:(29.,-10.6,4.15),446:(28.28,-6.52,4.42),478:(26.43,1.52,4.52),
387:(17.04,-19.85,1.31),386:(8.94,-17.12,.46),389:(29.6,-13.52,3.18),390:(39.70,-9.4,-.49),
420:(39.2,-7.,.18),447:(37.42,-1.84,1.12),479:(37.,6.07,.13)}
sv7=s7.replace('kk*6.8','kk*5.42').replace('kk*6.6','kk*4.1').replace('kk*4.7','kk*3.58')
sv7=sv7.replace(" def value(u):",""" special1=np.isin(rm,[1305,1306,387,418,386,417,1155,1156]).all(1)
 edge_gain[special1]=kk*2.8
 edge_limit[special1]=np.where(np.isin(rm[special1],1305).any(1),.361,.22)
 mouthband=np.isin(rm,[1172,1173,1174,1175,1176,1188,1189,1190,1191]).all(1)
 edge_gain[mouthband]=kk*2.2
 edge_limit[mouthband]=.102
 knee=np.isin(rm,[477,478,479,509,508,510]).all(1)
 edge_limit[knee]=.352
 edge_gain[knee]=kk*6.6
 rail=np.isin(rm,[387,1305,1304,1306,1315,357]).all(1)
 edge_gain[rail]=kk*4.9;edge_limit[rail]=.367
 def value(u):""")
C7=ctx7.copy();exec(sv7,C7)
def solve7extra(amp=.8,k=160,cw=1.75,steps=5):
 w=chart(vA)
 for j,a in cage7.items():
  i=I[j];w[i]+=(a-w[i])*amp
 trg=vA.copy();trg[A7]=back(w[A7])
 st=np.full_like(vA,[1.16,1.67,1.47])
 st[I[np.r_[508:513,327,330,357,476,480,1024:1027,1304:1307]]]*=3.
 st[I[np.r_[1171:1177]]]=[18.,83.,83.]
 C7['kk']=k
 def rules(v,add):
  flowrules(v,add,A7,.47)
  for j,t in [(1306,.117),(386,.58),(417,.757),(1155,.24)]:
   i=I[j];m=chart(n7)[i].copy();m[2]=t
   add(np.array([i]),np.ones(1),back(m),[5.4,28.,28.])
  for j in scope7:
   i=I[j]
   if j in cage7:
    scale=1. if j in [1155,1156,1157,1158,1159,418,417]else .66
    add(np.array([i]),np.ones(1),trg[i],np.array([1.64,.87,1.06])*cw*scale)
   if j in [387,358,388,446,477,478,1304,1305,1306]:
    f=n7[i].copy()
    if j in [388,358]:f[1]+=.31
    if j in [446,477,478]:f[1]+=.32;f[2]+=.16
    add(np.array([i]),np.ones(1),f,[.55,6.77,6.32])
   if j in [386,417,1155,1171,1172,1173,1174,1175,1176]:
    a=14.7 if j>=1171 else 8.86
    add(np.array([i]),np.ones(1),n7[i],[a*.75,a,a])
   if j in [1171,1172,1173,1174,1175,1176]:add(np.array([i]),np.ones(1),v7[i],[19.,32.,32.])
 return C7['soften_mid'](1.1,vA,A7,st,rules,.96,steps)
def spacings(q):
 mask=[1174,1158,446,447,448]
 print('arc lengths',np.round(np.linalg.norm(np.diff(q[I[mask]],axis=0),axis=1),2))
 p=chart(q)
 print('positions',np.round(p[I[[1156,1157,1158,1159]],0],1))

