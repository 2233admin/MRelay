from qTip import *
bk=toq(readface('qsC4')['co'])
frontpts=[(203,266.5),(206,271.5),(210,275.5),(213,278.5),(218,281.6),(223,284.1),(228,286.1),(234,288),(243,290),(251,291.9),(261,293.3),(271,294.3),(280,293),(288,291.6),(295,290.1),(303,288.4),(313,284.6),(318,282.6),(323,280.1),(328,276.4),(333,272.4),(338,266.5)]
A=[(644.5,233),(644,237),(643,239),(641,242),(638.2,244),(634,246),(629.6,248.3),(629.1,251.5),(629.7,256),(630.2,260),(631.4,264),(633,268),(635,272),(637.7,276),(640.7,280),(644.4,284),(647.5,287),(649.6,289)]
B=[(1864.2,233),(1864.8,237),(1865.4,239),(1867.8,242),(1870.5,244),(1875,246),(1878.1,247.6),(1878.3,251),(1877.7,256),(1877,260),(1875.9,264),(1874,268),(1872,272),(1869.6,276),(1866,280),(1862,284),(1858.5,287),(1856.3,289)]
AJ=[(654,292.8),(658,295.2),(662,296.8),(667,297.4),(675,297.3),(682,296.6),(690,295.5),(698,294),(706,292.4)]
BJ=[(1852,292.6),(1848,294.8),(1844,296.1),(1837,296.7),(1829,296),(1820,295.1),(1812,293.5),(1805,292.1)]
role=np.arctan(4/91)
fr=((np.array(frontpts)-[270,248])@np.array([[np.cos(role),np.sin(role)],[-np.sin(role),np.cos(role)]])+[270,248]-[270.5,-2.88])/.99625
def match(Q):
 def at(axis,vals,proj):
  a,c=Q[edges].transpose(1,0,2);vals=np.array(vals)[None,:]
  k=(a[:,axis,None]>vals)!=(c[:,axis,None]>vals)
  p=a[:,proj,None]+(vals-a[:,axis,None])*(c[:,proj]-a[:,proj])[:,None]/np.where(k,(c[:,axis]-a[:,axis])[:,None],1.)
  return np.max(np.where(k,p,-1.e5),axis=0)
 front=at(0,abs(fr[:,0]),2)-fr[:,1]
 side=[]
 for xx,yy,r,s in [(723.427,2.36,A,AJ),(1783.573,1.36,B,BJ)]:
  arr=np.array(r);end=np.array(s)
  d=at(2,(arr[:,1]-yy)/.98876,1)-abs(arr[:,0]-xx)/.98876
  bottom=at(1,abs(end[:,0]-xx)/.98876,2)-(end[:,1]-yy)/.98876
  side.append(np.r_[d,bottom])
 return front,*side
def summary(Q,detail=False):
 res=match(Q)
 print('abs mean/peak',np.round([(abs(v).mean(),abs(v).max())for v in res],2).tolist())
 if detail:print('front',np.round(res[0],1),'side',np.round(res[1],1))
def dump(Q,n,other=None):
 t=readface('qsC4');t['co']=native(Q)
 if other:t.update(other)
 (b/(n+'.json')).write_text(json.dumps(t))

