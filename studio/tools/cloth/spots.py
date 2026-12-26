# spots.py sim part-slot : faces whose cloth is much smaller or larger than on the flat piece
import sys,numpy as np
sys.path.insert(0,'.'); from draw import load
h,o=load(sys.argv[1]); 
for p in o:
    if p.get('slot')!='top' : continue
    T=p['T']; uv=p['uv']; 
    for nm,P in (('live',p['P']),('rest',p.get('rest'))):
        if P is None: continue
        P=np.asarray(P,float); e1,e2=P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]; a=np.linalg.norm(np.cross(e1,e2),axis=1); u1,u2=uv[T[:,1]]-uv[T[:,0]],uv[T[:,2]]-uv[T[:,0]]; b=np.abs(u1[:,0]*u2[:,1]-u1[:,1]*u2[:,0]); r=np.sqrt(a/np.maximum(b,1e-12)); m=np.median(r); r/=m; ok=b>1e-7
        print(nm,'faces',len(T),'scale pct',np.percentile(r[ok],[1,5,50,95,99]).round(2),'<.6:',(r[ok]<.6).sum(),'>1.5:',(r[ok]>1.5).sum())
