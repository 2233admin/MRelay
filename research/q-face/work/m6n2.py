from m6f import *
vf=toq(readface('recF')['co'])
j6=np.r_[300,301,325,326,327,355,356,357,1301:1307,1310:1318,1320:1322]
def finalnose(amp=.9,reg=3.15,kk=390.):
 targ=vf.copy()
 iv=I[j6]
 x,d,h=targ[iv].T
 core=np.exp(-((h-242.35)/6.9)**2-(x/14.45)**2)
 targ[iv,1]-=amp*1.24*core
 targ[iv,2]+=amp*.87*core
 targ[I[300],1]+=.27
 for j in [355,356]:
  targ[I[j],2]-=.99
  targ[I[j],1]-=.26
 for j in [1320,1321]:
  targ[I[j],2]+=1.09
  targ[I[j],1]+=.43
 targ[I[1310],2]-=.52
 targ[I[1310],1]+=.29
 targ[I[325],1]-=.35
 targ[I[1317],1]+=.39
 targ[I[1312],2]-=.39
 targ[I[1320],1]+=.15
 ns['kk']=kk
 st=np.full_like(vf,[1.4,1.15,1.23])
 st[I[[357,1305,1306,1314,1315,1316,1317,1320,1321]]]*=3.91
 st[I[[355,356,1313]]]=[3.4,4.01,4.44]
 def rules6(v,add):
  flowrules(v,add,iv,.38)
  for i in iv:
   k=reg if R[i] in [325,326,1301,1302,1310,1311,355,356,1320,1321,1317]else .44*reg
   add(np.array([i]),np.ones(1),targ[i],np.array([.41,1.,.91])*k)
 return ns['soften_mid'](1.17,vf,iv,st,rules6,.87,4)
def save6n(v,k):
 t=readface('recF');t['co']=native(v)
 (b/(k+'.json')).write_text(json.dumps(t),encoding='utf8')
 print('moves',np.sum(np.linalg.norm(v-vf,axis=1)>.0002),'peak',round(float(np.max(abs(v-vf))),3))
