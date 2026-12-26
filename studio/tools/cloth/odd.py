import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator'); import compose,pack,fitted,numpy as np
from scipy.spatial import cKDTree
n,who,k=sys.argv[1],int(sys.argv[2]),sys.argv[3]; d=sys.argv[4] if len(sys.argv)>4 else '/home/user/audit/work_clothes/new/'
h,a=pack.read(d+n+'.people'); b=compose.Body(compose.cast()[who]['appearance']); P=np.asarray(compose.garment_points(a,h,k,b)); T=a['index'].astype(int); uv=a['uv']/65535*h['metres']; W=a["shares"]/a["shares"].sum(1,keepdims=True); arm=np.where(np.isin(a["bones"],compose.ARMS),W,0).sum(1)
one=np.unique(np.round(P,5),axis=0,return_inverse=True)[1].reshape(-1)
for j,kk in enumerate(fitted.panels(uv/h['metres'],T,arm<.5,P)):
    m=np.zeros(len(P),bool); m[kk]=True; t=T[m[T].all(1)]; e1,e2=uv[t[:,1]]-uv[t[:,0]],uv[t[:,2]]-uv[t[:,0]]; s=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]; sg=np.sign(np.median(s)); bad=t[s*sg<=1e-9]; print(n,'panel',j,len(kk),'uv-flipped faces',len(bad))
    for f in bad[:12]: print('   ',f,uv[f].round(3).tolist(),P[f].mean(0).round(3))
    c=np.bincount(one[kk]); two=np.flatnonzero(c>1); print('   same place twice in one panel',len(two))
    for z in two[:8]: q=kk[one[kk]==z]; print('      ',q,uv[q].round(3).tolist(),P[q[0]].round(3))
