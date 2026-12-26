import sys,numpy as np; from draw import load
for n in sys.argv[1:]:
    h,o=load(n)
    for p in o:
        if p.get('slot') not in('top','full'): continue
        T=p['T']; uv=p['uv']; R=[]
        for nm in ('rest','P'):
            P=np.asarray(p[nm],float); e1,e2=P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]; a=np.linalg.norm(np.cross(e1,e2),axis=1); u1,u2=uv[T[:,1]]-uv[T[:,0]],uv[T[:,2]]-uv[T[:,0]]; b=np.abs(u1[:,0]*u2[:,1]-u1[:,1]*u2[:,0]); r=np.sqrt(a/np.maximum(b,1e-12)); R.append(r/np.median(r))
        ok=(b>1e-7)&(R[0]>.7); new=ok&(R[1]<.6*R[0]); d=np.linalg.norm(p['P']-p['rest'],axis=1); C=p['rest'][T[new]].mean(1) if new.any() else np.zeros((1,3)); print(n,p['name'],'crushed live',new.sum(),'of',ok.sum(),'y',np.percentile(C[:,1],[10,50,90]).round(2),'|x|',np.percentile(abs(C[:,0]),[10,50,90]).round(2))
