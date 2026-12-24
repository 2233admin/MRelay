from m11last import *
import m11fair as fair
U11=toq(readface('mouth11last0')['co'])
def polish11(amt=1.,rate=6000.,extent=9.,light=580.,forward=.5):
 # Match normals to an arc-length neighbourhood, using the mirror for the middle column.
 z=U11.copy()
 base=U11.copy()
 x,d,h=U11.T
 base[mov11,1]+=forward*(np.exp(-(x[mov11]/34.)**4)*softstep(234.,254.,h[mov11])*softstep(297.,288.,h[mov11]))
 for k,dh in ((328,-1.25),(329,-1.34),(330,-.72),(357,-1.09),(358,-.34),(359,-.73),(360,-.53),(388,.58),(389,1.10),(390,.77),(387,.39),(1307,-.3),(1306,-.21),(386,.18)):
  w=I[k];n=normals8(U11)[w];base[w,2]+=dh;base[w,1]-=n[2]/n[1]*dh
 local11.update(shadegrad=shade11)
 for iteration in range(2):
  fair.goal11=normals8(z);targets=compute_normal_goal(z,extent)
  fair.scale11=np.zeros(len(z))
  for i in mov11:
   a=x[i];hh=h[i]
   weight=softstep(233.,248.,hh)*softstep(284.,267.,hh)*softstep(63.,45.,a)
   if 1154<=R[i]<=1250:weight*=.22
   fair.goal11[i]+=amt*(targets[i]-fair.goal11[i])
   fair.scale11[i]=(weight+.045)*rate
  fair.goal11=unit(fair.goal11)
  z=soften11(base,shade=light,pin=1.26,rounds=5)
 z[:,1]+=np.isin(R,s11)*.14*(np.exp(-((z[:,2]-251.7)/4.25)**2-(z[:,0]/6.)**2)-.55*np.exp(-((z[:,2]-256.)/3.75)**2-(z[:,0]/5.35)**2))
 p=toq(readface('mouth11last0')['lip'])
 p[:,1]=contact(z,p)+.103
 return z,p

