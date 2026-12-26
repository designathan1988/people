"""seen.py sim ... : body faces seen in the clothes near the shoulders, from many sides"""
import sys, numpy as np
from draw import *
def seen(f, near=(51,52), far=.20, below=.24):
    h,parts=load(f); W=np.array(h['world']).reshape(-1,16)[:,12:15]; b=parts[0]; J=np.array(h['joints']).reshape(-1,3); out={}
    for yaw in range(0,360,20):
        for pitch in (-20,10,40):
            M=frame(yaw,pitch); hh=900; ww=900
            for s in near:
                c=W[s]+np.array([0,-.06,0]); k=hh/.5; z=np.full((hh,ww),-1e9); hit=np.zeros((hh,ww),'i8'); part=np.full((hh,ww),-1,'i8'); bary=np.zeros((hh,ww,2))
                for i,p in enumerate(parts): Q=(p['P']-c)@M.T; rast(np.stack([ww/2+Q[:,0]*k,hh/2-Q[:,1]*k,Q[:,2]],1),p['T'],z,hit,bary,part,i)
                t,n=np.unique(hit[part==0],return_counts=True)
                for a,m in zip(t,n):
                    if a<len(b['F']): q=b['P'][b['T'][a]].mean(0); 
                    else: continue
                    if np.linalg.norm(q-W[s])<far and q[1]<W[s][1]+.03: e=out.setdefault(int(b['F'][a]),[0,0,s]); e[0]+=int(m); e[1]=max(e[1],int(m))
    return out
if __name__=='__main__':
    for f in sys.argv[1:]:
        o=seen(f); print(f,len(o),'faces, pixels',sum(v[0] for v in o.values())); print(sorted(((v[0],k,v[2]) for k,v in o.items()),reverse=True)[:12])
