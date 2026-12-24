from qMouth import *
a11=readface('qal11')
v11=toq(a11['co'])
def support(V,rare=1.08):
 x,d,h=V.T
 def bell(a,b,w,r):return np.exp(-((x-a)/w)**2-((h-b)/r)**2)
 low=V.copy()
 # Move the lips together with the jaw support loops, and taper to the cheek, with zero slope at the return.
 core=(1-smooth((x-8.)/15.))*smooth((h-259)/11.)*smooth((287.-h)/8.)
 core[R>=1186]=np.where(R[R>=1186]<1300,1.,0.)
 low[:,1]-=rare*core*smooth((d-21.)/35.)
 b0=smooth((x-9.)/13.)*smooth((d-35.)/19.)
 aft=smooth((77.-d)/24.)*smooth((d+7)/19.)
 low[:,1]+=b0*(1.55*bell(29,280,14,10)+.78*bell(45,273,8,11))
 low[:,2]-=aft*(.68*bell(38,294,8,9)+.61*bell(71,270,5,7))
 low[:,0]-=aft*(.18*bell(38,294,8,9)+.51*bell(71,270,5,7))
 low[(d<0.)|(h<251.)]=V[(d<0.)|(h<251.)]
 low[x==0,0]=0.
 # pin fitting to the originally drawn central seam
 sel=(h>253)&(h<298)&(x<81)&(d>0)&((R<690)|((R>=1154)&(R<=1178))|((R>=1354)&(R<=1357)))
 opt=np.where(sel&~np.isin(R,[571,572,1170,1171,1177,1178,423]))[0]
 st=np.full_like(V,[1.5,1.05,1.45])
 st[(R>=1154)&(R<1186)]=[.82,1.45,1.19]
 st[I[[385,416,1154,417,386,1155,327,328,357]]]=[1.7,3.6,2.6]
 st[(h>=287)|(x>=65)]=[2.12,2.37,2.9]
 def rules(v,add):
  flowrules(v,add,opt,.51)
  for i in opt:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.61,np.full(len(t),.39/len(t))]
   add(l,w,w@low[l],[.61,.88,.73])
 return soften_mid(1.63,low,opt,st,rules,1.17,3)
def savelo(v,n,amount):
 t=a11.copy();t['co']=native(v);t['lip']=native(toq(a11['lip'])-[0,amount,0]);(b/(n+'.json')).write_text(json.dumps(t))

