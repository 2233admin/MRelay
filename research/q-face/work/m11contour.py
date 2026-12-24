from m11mouth import *
C11=toq(readface("mouth11c")['co'])
def unify11(ret=3.4,nose=1.4,pad=.0,blend=1.,radius=42.,up=1.85):
 z=newvol(oral=.06);x,d,h=z.T
 def g(x0,h0,wx,wh):return np.exp(-((x-x0)/wx)**2-((h-h0)/wh)**2)
 # Lower face envelope. One shared surface between the two cheeks and the lip.
 broad=np.exp(-(x/radius)**4)*softstep(230.,248.,h)*softstep(297.,274.,h)
 smoothing=up*g(0,241,13.,6.5) + blend*g(37.,253.,17.,12.)
 shelf=-ret*broad+pad*g(0.,270.,10.7,6.1)
 shelf+=nose*g(0,250.65,5.84,4.6)
 shelf+=.58*g(0,291.5,23.,6.)-.51*g(0,283.5,18.,4.)
 dx=(smoothing+shelf)*softstep(61.,41.,x)*softstep(298,291,h)
 z[mov11,1]+=dx[mov11]
 return z
def jaw11(q,ratio=1.):
 v=q.copy()
 for row,delta in [([539,540,541,542,543,544],[1.35,1.13,.71,.44,.0,-.06]),([571,572,573,574,575],[1.95,1.42,.9,.61,.36]),([665,672,679,686],[1.5,1.22,1.03,.77]),([666,673,680,687],[1.15,.91,.76,.58]),([667,674,681,688],[.60,.46,.46,.38]),([668,675,682,689],[.31,.22,.17,.12])]:
  for k,d in zip(row,delta):
   if I[k]>=0 and R[I[k]]==k and v[I[k],2]>286:v[I[k],2]-=ratio*d
 return v
def compute11(ret,nose=1.68,pad=.02,blend=1.14,radius=42,up=1.78,sh=1590.,pin=1.66,jaw=.88):
 v=soften11(unify11(ret,nose,pad,blend,radius,up),shade=sh,pin=pin,rounds=4)
 v=jaw11(v,jaw)
 return crease11(v,dep=.11,rim=.05,lower=.067,shade=.94,center=272.25,width=4.45,rise=1.96)
def info11(z,p):
 q=normals8(z)
 print('nose side',z[I[[1310,355,1320,1317,1307,385,416,1154,1247,1162,475,539]],1].round(2))
 print('profile',np.round(side9(z)[0]-ref9.mean(0),1)[::2])
 print('chin pts',[(int(i),int(z[I[i],2]))for i in [665,672,679,686]])
 print('lip',np.round([p.min(0),p.max(0)],2))

