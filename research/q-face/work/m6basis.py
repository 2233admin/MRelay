# Projected chart in the plane of the mouth. The five-degree tensor spline has simple interior knots.
import numpy as np
ca=(1.+.65**2)**-.5;sa=ca*.65
def chart6(v):
 x,d,h=v.T
 return np.stack([x,ca*(h-274.5)-sa*(d-82),sa*(h-274.5)+ca*(d-82)],-1)
def unchart6(v):
 x,t,w=v.T
 return np.stack([x,82+ca*w-sa*t,274.5+sa*w+ca*t],-1)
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

# x = 0 ... 36, step 4. Each row advances by 4 pixels down the rotated chart.
def control6():
 a=np.array([
 [-1.52,-1.6,-2.05,-3.4,-5.9,-7.3,-9.2,-10.4,-11.1,-14.6],
 [ .00,-.07,-.10,-.02, .6,1.43,1.72, .53,-1.7,-5.2],
 [ .00, .09, .45,1.08,1.82,2.72,3.62,3.83,2.48, .3],
 [ .46, .52, .91,1.58,2.37,3.35,4.39,4.73,4.2,2.1],
 [ .72, .80,1.08,1.68,2.62,3.66,4.65,4.94,4.46,2.1],
 [1.03,1.07,1.28,1.90,2.73,3.65,4.55,5.08,4.27,1.4],
 [1.22,1.20,1.42,1.87,2.64,3.62,4.43,4.84,3.77, .9],
 [1.11,1.10,1.36,1.91,2.65,3.47,4.02,4.14,3.02, .3],
 [1.26,1.27,1.57,1.97,2.47,2.81,2.79,2.25,1.01,-.7],
 [1.84,1.73,1.58,1.62,1.79,1.56,1.04,-.6,-1.8,-3.1],
 [2.10,1.93,1.38,1.04, .78, .24,-.59,-1.4,-3.,-5.6],
 [1.11,1.04, .82, .13,-.64,-1.7,-3.63,-4.8,-6.,-8.]])
 a=np.vstack([2*a[0]-a[1],a,2*a[-1]-a[-2]])
 return np.c_[a[:,:0:-1],a].T
xx6=np.arange(-36.,37.,4.)
tt6=np.arange(-28.,25.,4.)
def support6(x,t):
 x=np.asarray(x);t=np.asarray(t)
 return np.sum((N(x,xx6)@control6())*N(t,tt6),axis=-1)
def surface6(x,t):
 # The centreline follows the reference frown. A broad support and a small lip valley replace the deep slot.
 x=np.asarray(x);t=np.asarray(t)
 arc=-1.307+.100*x*x-.00084*x**4
 u=t-arc
 k=np.exp(-((x/5.12)**6))
 return support6(x,t)+k*(.034*np.exp(-((u+1.2)/1.18)**2)+.037*np.exp(-((u-1.36)/1.13)**2)- .077*np.exp(-(u/.94)**2))-.050*np.exp(-((x*x-24)/17)**2-(u/1.48)**2)

