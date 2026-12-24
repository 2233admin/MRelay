from q5fair import *
def refine_support(cv,profiles):
 # Keep the muzzle support local to the malar pad. The side curve touches the median plane at the nose only.
 x,h=np.meshgrid(gx,gh,indexing='ij')
 def gauss(x0,h0,wx,wh):
  return (np.exp(-((x-x0)/wx)**2)+np.exp(-((x+x0)/wx)**2))*np.exp(-((h-h0)/wh)**2)
 # The drawing is a projection. Keep the contact points in the lateral cheek after the tip.
 hh=np.arange(248.,286.,1.)
 dd=np.mean([np.interp(hh,y,xp)for xp,y in [t.T for t in profiles]],axis=0)
 xx=np.linspace(0.,36.,37)
 gap=dd-np.array([np.max(depth(cv,xx,z))for z in hh])
 delta=gauss(23.,256.,13.8,7.4)*np.interp(258,hh,gap)*.81
 delta+=gauss(27.,279.5,13.7,9.1)*np.interp(278,hh,gap)*.91
 delta+=gauss(37.,253.,12.6,9.4)*1.05+gauss(46.,259.,12.,13.)*1.12
 delta+=gauss(38.,272.,13.,12.)*.93
 delta+=gauss(5.8,252.,8.,6.5)*.73
 delta+=gauss(21.,241.,10.,7.)*.63
 delta+=gauss(34.,244.,13.,5.)*.85
 return cv+delta

c0=coeff.copy();coeff=refine_support(coeff,prof())
fit.__globals__['coeff']=coeff

ns.update(alpha=5.2,beta=5.8)
p=s.replace('  penalty*=beta','''  penalty*=beta
  wing=(np.isin(R[f],[1061,1062,1063,1064,1042,1043,1044,1045,1024,1025]).any(1))&(R[f].max(1)<1071)
  mid=np.isin(R[f],[325,301,326,385,386,387,1301,1302,1304,1305]).any(1)
  wing|=(np.isin(R[f],[330,329,328,360,359,358,389,390,419,420,446,447,448,478,479,1024,1025,1026,1027,1157,1158,1159]).any(1))&(R[f].max(1)<1180)
  penalty[wing]+=13300.
  penalty[mid]+=5300.
  intense[wing|mid]=np.maximum(0.,warp[wing|mid]-.047)''')
exec(p,ns);fit.__globals__['soften_mid']=ns['soften_mid']


