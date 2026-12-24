from qSweep import *
v3a=toq(readface('qal3')['co'])
def shiftEyes(z,fac=1.,lid=.0):
 x,d,h=z.T
 x=np.abs(x)
 def rise(a):
  q=np.clip(a,0.,1.);return q*q*(3-2*q)
 phi=3.08+1.93*np.exp(-((x-23.)/13.)**2)+.57*np.exp(-((h-208.)/9.)**2)
 phi+=2.55*rise((210.-h)/27.)+.53*rise((h-229.)/13.)
 phi*=1.-.25*rise((x-65)/20)
 phi*=.40+.60*rise((x-1)/19)
 phi*=rise((h-122.)/60.)*rise((264.-h)/22.)
 phi*=1.-.96*(1.-rise((x-1)/20))*rise((h-219)/23)
 phi*=rise((95.-x)/12.)*rise((d+2.)/20.)
 # A single smooth mapping for all front-of-eye parts, including linked mirror data.
 out=z.copy()
 out[:,1]-=fac*phi
 out[:,2]+=lid*rise((h-164.)/28.)*rise((248-h)/13.)*rise((x-8)/17)*rise((89.-x)/18.)*rise((d+1.)/17.)
 return out

def inset(V,fac=.98,lid=-.18,energy=1.28):
 u=shiftEyes(V,fac,lid);x,d,h=V.T
 sel=(x<79)&(d>23)&(h>228)&(h<271)&(R<450)
 sel|=np.isin(R,[*range(1020,1029),*range(1040,1049),1350,1351,1352,1353,1354,1355,1301,1302,1303,1304,1305])
 opt=np.where(sel&~np.isin(R,[355,356,385,416,387,418,261,239,425]))[0]
 # Interpolate down through the malar pad. Preserve the eyelid margin, return and lid thickness.
 st=np.full_like(V,[.62,1.08,.67])
 st[(R>=1040)&(R<1050)]=[2.8,3.45,3.04]
 st[(R>=1020)&(R<1030)]=[1.2,1.54,1.16]
 st[(R>=1300)&(R<1350)]=[1.42,1.71,1.78]
 st[I[[300,325,301]]]=[1.1,2.75,2.41]
 st[I[[419,420,421,422,423]]]=[2.,2.5,2.]
 def rules(v,add):
  flowrules(v,add,opt,.61)
  for i in opt:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.58,np.full(len(t),.42/len(t))]
   add(l,w,w@u[l],[.53,.89,.56])
 return soften_mid(1.58,u,opt,st,rules,energy,3)

