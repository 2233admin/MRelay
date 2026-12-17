from m8join import *
gx=np.arange(-90.,91.,6.)
gh=np.arange(200.,305.,4.)
def N(x,g):
 a=np.atleast_1d(x).astype(float)[:,None]
 step=g[1]-g[0]
 t=g[0]+np.arange(-3,len(g)+3)*step
 if a.min()<g[2] or a.max()>g[-3]:raise ValueError('超出引导面的有效范围')
 y=((a>=t[:-1])&(a<t[1:])).astype(float)
 for i in range(1,6):
  u=(a-t[:-i])/(step*i)
  y=u[:,:-1]*y[:,:-1]+(1-u[:,1:])*y[:,1:]
 return y
def depth(C,x,h):
 return ((N(x,gx)@C)*N(h,gh)).sum(1)

sheet=json.loads(Path("work/coeff8.json").read_text())
net=np.array(sheet['coeff'])
samples=I[np.array(sheet['active'])]
b83=toq(readface('join8b3')['co'])
def dist8(v):
 x,d,h=v[samples].T
 return d-depth(net,x,h)
def pull(v,ids,k):
 sel=np.isin(ids,samples)&np.isin(ids,free8);ii=ids[sel]
 x,d,h=v[ii].T
 A=lambda x,h:depth(net,x,h)
 val=A(x,h)
 dx=(A(x+.01,h)-A(x-.01,h))/.02
 dh=(A(x,h+.01)-A(x,h-.01))/.02
 axes=np.array([-dx,np.ones_like(x),-dh]).T
 E=(val-d)+(axes*v[ii]).sum(1)
 st=np.where(np.isin(ii,L8[-1]),.31,np.where((x<14)&(h<260),.46,1.))*k
 def fit(z):
  r=(z[sel]*axes).sum(1)-E
  g=np.zeros_like(z)
  g[sel]=(st*r)[:,None]*axes
  return r@(st*r),g
 return fit
codeC=src8.replace('  rules(Q,add)','  rules(Q,add)\n  spring=pull(Q,ids,position8)').replace('  err=W@','  epos,gpos=spring(v);L+=epos;grad+=gpos\n  err=W@')
ns8.update(pull=pull)
exec(codeC,ns8)
def align8(w=24.,k=3070.,thr=.887,s=823.):
 ns8.update(position8=w)
 return fin8(k,thr,s)
def assess(z):
 r=dist8(z)
 print('guide',round(np.mean(r*r)**.5,3),'peak',round(abs(r).max(),2),'delta',round(np.linalg.norm(z-b83,axis=1).max(),2))
 showmetric(z)

