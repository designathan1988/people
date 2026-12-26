"""poke.py k n : which body faces deep under a top come out through it in a pose; share k of n of the garments. Writes poke/<garment>.npy and tells"""
import json, subprocess, sys, os
import numpy as np
from scipy.spatial import cKDTree
from draw import load
W=dict(f=(0,1,2,3,5),g=(6,),m=(8,9,10,11,13),b=(14,)); FIT={w:k for k,v in W.items() for w in v}
C=json.load(open('/home/user/citizens/people/library/cast.json'))['cast']
WOMEN=('tank','tee_fitted','blouse','shirt_fitted','blazer_fitted')
G=['shirt','blouse','tee','tee_fitted','shirt_short','shirt_fitted','polo','tee_long','tee_wide','sweater','hoodie','jersey','track_jacket','denim_jacket','blazer','blazer_fitted','coat','tank','dress_summer','dress_long','dress_office']
POSES=[('sitIdle',1),('motoRide',1),('bikePedal',1),('carDrive',1),('idle',1),('walk',.3),('phone',2),('cheer',1),('drink',2)]
k,n=int(sys.argv[1]),int(sys.argv[2])
for name in (sys.argv[3:] or G[k::n]):
    J=[]
    for w,fit in FIT.items():
        if name in WOMEN and fit!='f' or name.startswith('dress') and fit in 'mb': continue
        a=json.loads(json.dumps(C[w]['appearance'])); o=a['outfit']
        if name.startswith('dress'): o['full']=dict(name=name); o['top']=o['bottom']=None
        else: o['full']=None; o['top']=dict(name=name); o['bottom']=o['bottom'] or dict(name='jeans')
        J+=[dict(out=f'/home/user/audit/work_clothes/h/poke/t{k}_{w}_{i}',person=a,clip=c,t=t,settle=25) for i,(c,t) in enumerate(POSES)]
    json.dump(J,open(f'poke/j{k}.json','w')); subprocess.run(['node','sim.mjs',f'poke/j{k}.json'],check=True,stdout=subprocess.DEVNULL); hit={}
    for j in J:
        h,parts=load(j['out']); b=parts[0]; p=[q for q in parts if q['name']==name][0]; S=p['S']; T=S[p['T']]; R=p['rest']; P=p['P']
        e=np.unique(np.round(R,5),axis=0,return_inverse=True)[1].reshape(-1)[T]; g=np.sort(np.stack([e,np.roll(e,-1,1)],2).reshape(-1,2),1); _,inv,c=np.unique(g,axis=0,return_inverse=True,return_counts=True); rim=R[np.unique(np.stack([T,np.roll(T,-1,1)],2).reshape(-1,2)[c[inv.reshape(-1)]==1])]
        Jt=np.array(h['joints']).reshape(-1,3)
        if name in ('blazer','blazer_fitted','coat'): rim=rim[(np.abs(rim[:,0])>Jt[51,0]+.05)|(rim[:,1]<Jt[43,1]+.02)]
        tr=b['T'][:len(b['F'])]; F=b['F']; ok=F>=0; tr=tr[ok]; F=F[ok]; X=b['P'][tr]; mid=X.mean(1)
        A=P[T]; cen=A.mean(1); nor=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]); l=np.linalg.norm(nor,axis=1); good=l>1e-10; A,cen,nor=A[good],cen[good],nor[good]/l[good][:,None]; tree=cKDTree(cen)
        # rest places of the skin: taken from the garment beneath which it lies: nearest cloth in the pose tells how far from a rim it is
        rt=R[T][good].mean(1); edge=cKDTree(rim).query(rt)[0]
        d,i=tree.query(mid,k=10,distance_upper_bound=.06); near=np.isfinite(d[:,0]); m=np.flatnonzero(near)
        pts=np.concatenate([mid[m][:,None],X[m]],1); out=np.zeros(len(m),bool)
        for q in range(4):
            x=pts[:,q]; best=np.full(len(m),9.); sg=np.zeros(len(m)); ed=np.zeros(len(m))
            for z in range(10):
                t=i[m,z]; v=t<len(A); a=A[np.where(v,t,0)]; nn=nor[np.where(v,t,0)]
                # closest point of a triangle, by projecting and clamping
                ab,ac,ap=a[:,1]-a[:,0],a[:,2]-a[:,0],x-a[:,0]; d00,d01,d11,d20,d21=[(s*r).sum(1) for s,r in ((ab,ab),(ab,ac),(ac,ac),(ap,ab),(ap,ac))]; de=np.maximum(d00*d11-d01*d01,1e-14); vv=np.clip((d11*d20-d01*d21)/de,0,1); ww=np.clip((d00*d21-d01*d20)/de,0,1); s=np.maximum(vv+ww,1); vv/=s; ww/=s; cp=a[:,0]+ab*vv[:,None]+ac*ww[:,None]; dd=np.linalg.norm(x-cp,axis=1); dd[~v]=9; bet=dd<best; best=np.where(bet,dd,best); sg=np.where(bet,((x-cp)*nn).sum(1),sg); ed=np.where(bet,edge[np.where(v,t,0)],ed)
            out|=(sg>.0008)&(best<.045)&(ed>.045)
        for f in F[m][out]: hit[int(f)]=hit.get(int(f),0)+1
        for x in ('.json','.bin'): os.remove(j['out']+x)
    np.save(f'poke/{name}.npy',np.array(sorted(hit.items())).reshape(-1,2)); print(name,'faces',len(hit),flush=True)
