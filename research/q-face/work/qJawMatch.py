from qNewFit import *
def smooth(t):
 t=np.clip(t,0,1);return t*t*(3.-2.*t)
def jawFit(v):
 x,d,h=v.T
 guide=v.copy()
 # lower envelope in the levelled frontal drawing, symmetrized on x
 r=PchipInterpolator([0,8,15,23,30,40,50,60,65,70,74,78,83],[0,.38,.74,.94,1.16,1.17,1.25,1.63,2.03,2.39,2.1,1.,0])
 a=np.clip(x,0,83)
 w=smooth((h-246)/21)*smooth((d+30)/38)*smooth((78-d)/29)
 m=r(a)*w
 s=smooth((x-28)/47)
 guide[:,2]-=m*(1.-.48*s)
 guide[:,0]-=m*s*.62
 at=np.where((x>.01)&(x<84)&(h>256)&(d>-24)&(d<76)&((R<694)|((R>=1350)&(R<1374)))&~np.isin(R,[423,425]))[0]
 ref=v.copy();ref[at]=guide[at]
 st=np.full_like(ref,[1.06,1.65,1.18])
 st[I[[483,515,514,546,578,687,672,679,686]]]=[2.12,2.86,2.42]
 def rules(v,add):
  flowrules(v,add,at,.42)
  for i in at:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.54,np.full(len(t),.46/len(t))]
   add(l,w,w@ref[l],[.58,.62,.66])
 return soften_mid(1.34,ref,at,st,rules,.96,2)

