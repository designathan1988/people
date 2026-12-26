"""hide.py outdir garment ... : what poke.py found is hidden too"""
import sys, os, shutil, numpy as np; sys.path.insert(0,'/home/user/citizens/studio/generator'); import pack, compose
from scipy.spatial import cKDTree
W=dict(f=(0,1,2,3,5),g=(6,),m=(8,9,10,11,13),b=(14,)); WOMEN=('tank','tee_fitted','blouse','shirt_fitted','blazer_fitted'); QUADS=compose.read('library/core')[1]['body_quads'].astype(int); BODY={}
D='/home/user/citizens/people/outfits/'; K='/home/user/audit/keep_clothes/b3/'
for n in sys.argv[1:]:
    q=np.load(f'poke/{n}.npy'); h,a=pack.read(D+n+'.people'); a=dict(a); bits=np.unpackbits((pack.read(K+n+'.people')[1] if os.path.exists(K+n+'.people') else a)['hides'],bitorder='little').copy(); old=int(bits.sum()); add=q[:,0]; T=a['index'].astype(int); ok=np.ones(len(add),bool)
    for k,who in W.items():
        if 'fit_'+k not in a or n in WOMEN and k!='f' or n.startswith('dress') and k in 'mb': continue
        for w in who:
            b=BODY.get(w) or BODY.setdefault(w,compose.Body(compose.cast()[w]['appearance'])); P=np.asarray(compose.garment_points(a,h,k,b)); e=np.unique(np.round(P,5),axis=0,return_inverse=True)[1].reshape(-1)[T]; g=np.sort(np.stack([e,np.roll(e,-1,1)],2).reshape(-1,2),1); _,inv,c=np.unique(g,axis=0,return_inverse=True,return_counts=True); rim=P[np.unique(np.stack([T,np.roll(T,-1,1)],2).reshape(-1,2)[c[inv.reshape(-1)]==1])]; J=b.joints; X=b.p[QUADS[add]].mean(1)
            d,i=cKDTree(P[np.unique(T)]).query(X); near=np.minimum(np.linalg.norm(X-J[51],axis=1),np.linalg.norm(X-J[52],axis=1)); r_=cKDTree(rim).query(X)[0]; ok&=(d<.035)&(d<.55*r_)&(near<.21*J[43,1]/.84)&(r_>.040)&(X[:,1]<J[51,1]+.02)
    add=add[ok]; bits[add]=1
    if not os.path.exists(K+n+'.people'): shutil.copy2(D+n+'.people',K)
    a['hides']=np.packbits(bits,bitorder='little'); h.pop('arrays',None); pack.write(D+n+'.people',a,**h); print(n,old,'->',int(bits.sum()),'in poses, most',int(q[:,1].max()) if len(q) else 0)
