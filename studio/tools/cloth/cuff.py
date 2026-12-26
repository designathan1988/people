import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator'); import compose,pack,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
for f in sys.argv[1:]:
    h,a=pack.read(f); b=compose.Body(compose.cast()[11]['appearance']); P=np.asarray(compose.garment_points(a,h,'m',b)); T=a['index'].astype(int); one=np.unique(np.round(P,5),axis=0,return_inverse=True)[1].reshape(-1); c=connected_components(coo_matrix((np.ones(3*len(T)),(one[T].ravel(),np.roll(one[T],-1,1).ravel())),(one.max()+1,)*2),directed=False)[1][one]; used=np.unique(T); print(f,'wrists',b.joints[9].round(2))
    for z in np.unique(c[used]):
        m=used[c[used]==z]
        if abs(P[m,0].mean())>.4 and len(m)<800: W=np.bincount(a['bones'][m].ravel(),a['shares'][m].ravel()/255,minlength=53)/len(m); print('  comp',len(m),P[m].min(0).round(2),P[m].max(0).round(2),{int(i):round(float(W[i]),2) for i in np.flatnonzero(W>.02)})
