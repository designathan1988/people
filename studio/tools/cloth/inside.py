# inside.py who... : how deep each garment of a person lies in the visible skin, and how much of the skin comes through; standing
import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator')
import compose,numpy as np
from scipy.spatial import cKDTree
import fitted
for w in map(int,sys.argv[1:]):
    b=compose.Body(compose.cast()[w]['appearance']); o,hid=compose.outfit(b); n=b.b; tri=b.c['skin_triangles'].astype(int).reshape(-1,3); tri=tri[(tri<n).all(1)]; N=b.normals(b.p)
    for g in o:
        if g['slot'] not in ('top','bottom','full'): continue
        P=g['P']; idx,s=fitted.nearest(P,b.p,tri); S=(b.p[idx]*s[...,None]).sum(1); M=(N[idx]*s[...,None]).sum(1); M/=np.linalg.norm(M,axis=1,keepdims=True); d=((P-S)*M).sum(1); T=np.unique(g['index']); d=d[T]; Q=P[T]
        bad=d<-.002; print(w,g['name'],'inside >2mm: %d of %d, >8mm: %d, deepest %.0f mm'%(bad.sum(),len(d),(d<-.008).sum(),-d.min()*1000),'y of bad',np.percentile(Q[bad,1],[5,50,95]).round(2) if bad.any() else '', 'gap median %.0f mm'%(np.median(d)*1000))
