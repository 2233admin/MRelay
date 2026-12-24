import numpy as np
# Greville abscissae for a non-rational uniform quintic B-spline.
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
def zone(q,ids):
 x,d,h=q.T
 fr=((ids<690)|((ids>=1020)&(ids<=1070))|((ids>=1154)&(ids<1186))|((ids>=1300)&(ids<1358)))
 return fr&(x<=76)&(h>=214)&(h<=292)&(d>np.maximum(23,66-.0095*x*x-.47*np.maximum(h-262,0)))
def fairguide(q,ids,profiles):
 sel=zone(q,ids)
 x,d,h=q[sel].T
 ii=ids[sel]
 # Harder attachments to the supporting ring under the eye and to the corners of the patch.
 weight=np.ones(len(x))
 weight[(ii>=1040)&(ii<=1070)]=1.85
 weight[(ii>=1300)&(ii<=1321)]=.54
 weight[(ii>=1154)&(ii<=1185)]=1.64
 weight[(h<228)|(h>284)|(x>61)]=1.55
 def phi(x0,h0,width,height):
  return np.exp(-((x-x0)/width)**2-((h-h0)/height)**2)
 # Let the malar pad carry the lateral volume. Do not run the nasal ridge across the whole midface.
 core=-2.45*phi(13,246,10,5.8)-1.15*phi(14,254,9,6.2)
 core+=.82*phi(37,245,13,6.5)+1.25*phi(45,255,16,9.5)
 core+=.74*phi(33,265,11,8)
 core*=np.clip((h-230)/11,0.,1.)*np.clip((279-h)/12,0.,1.)
 d=d+core
 # Image silhouettes measure extrema, not the whole median section. Nose -> cheek is a change of contact.
 hh=np.array([234.,237.,240.,243.,245.,247.,249.,251.,253.,256.,260.,264.,268.,272.,276.,280.,284.,288.])
 dd=np.mean([np.interp(hh,y,xp) for xp,y in [t.T for t in profiles]],0)
 xx=np.array([0.,0.,0.,0.,0.,0.,0.,0.,0.,16.,21.,23.,23.,22.,21.,19.,15.,11.])
 # Offset where the two side drawings disagree or the tangent is obscured.
 dd-=np.array([.72,.56,.4,.45,.19,.57,1.32,1.,1.7,2.51,2.1,1.68,1.7,1.66,1.64,1.77,1.5,1.3])
 w=np.array([1,1,1,1,1.3,1.5,1.5,1.75,1.2,.68,.79,.84,.71,.61,.41,.32,.27,.2])
 # Independent design sections for the cheek and the alar transition. Interior depths are inferred.
 grid=np.array([
 [238.,80.7,79.6,76.,70.,63.2,60.2,56.2,49.8,42.8],
 [244.,85.8,84.7,81.3,75.2,69.1,63.,56.9,50.1,44.9],
 [248.,92.3,90.,86.0,81.4,75.2,70.,62.7,55.1,46.1],
 [252.,94.6,92.2,89.6,87.,82.,77.,69.,59.2,47.7],
 [256.,92.8,92.,91.7,90.5,87.5,82.6,73.5,61.5,49.7],
 [260.,90.9,91.,92.,92.,90.,84.3,75.6,63.,50.],
 [265.,88.4,89.1,90.9,91.6,90.,84.1,75.2,62.9,49.3],
 [270.,84.7,86.,88.2,88.9,87.6,82.,73.4,61.4,47.],
 [276.,81.6,82.1,83.6,84.2,82.2,78.,66.5,54.,35.]])
 xx0,hh0=np.meshgrid(np.arange(0.,65.,8.),grid[:,0])
 ok=~((xx0>=32)&(hh0<244))&~((xx0>=56)&(hh0>270))&~((xx0<9)&(hh0>270))
 w0=np.where((xx0==0)|(xx0>=56),.51,.81)
 h=np.r_[h,hh,hh0[ok]];x=np.r_[x,xx,xx0[ok]];d=np.r_[d,dd,grid[:,1:][ok]]
 weight=np.r_[weight,w,w0[ok]]
 nx,nh=len(gx),len(gh)
 # Use the same coefficients for both halves and penalise variation of curvature along and across the sections.
 fold=np.eye((nx+1)//2)[np.minimum(np.arange(nx),np.arange(nx)[::-1])]
 A=((N(x,gx)@fold)[:,:,None]*N(h,gh)[:,None,:]).reshape(len(x),-1)
 rhs=(A.T*weight**2)@d
 B=(A.T*weight**2)@A
 def deriv(deg,grid):
  m=np.diff(grid,deg,axis=0)
  return m.T@m
 for i,j,wg in [(3,0,.025),(0,3,.026),(2,1,.053),(1,2,.051),(2,0,.001),(0,2,.001)]:
  B+=wg*np.kron(deriv(i,fold),deriv(j,np.eye(nh)))
 coeff=fold@np.linalg.solve(B,rhs).reshape(-1,nh)
 return coeff,(int(sel.sum()),len(hh),int(ok.sum()))

