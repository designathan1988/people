import sys; sys.path.insert(0,'.')
from draw import *
def pairs(T,S):
    t=S[T]; e=np.stack([t,np.roll(t,-1,1)],2).reshape(-1,2); k=np.sort(e,1); key=k[:,0]*100000+k[:,1]; o=np.argsort(key,kind='stable'); key=key[o]; f=np.repeat(np.arange(len(T)),3)[o]; i=np.flatnonzero(key[1:]==key[:-1]); return f[i],f[i+1],k[o][i]
def flips(p,deg=110,pos='P'):
    P=p[pos]; T,S=p['T'],p['S']; t=S[T]; n=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]); a=np.linalg.norm(n,axis=1); n/=np.maximum(a,1e-12)[:,None]; i,j,e=pairs(T,S); d=(n[i]*n[j]).sum(1); m=(d<np.cos(np.radians(deg)))&(a[i]>1e-6)&(a[j]>1e-6); return i[m],j[m],P[e[m]].mean(1)
if __name__=='__main__':
    for n in sys.argv[1:]:
        h,ps=load(n)
        for p in ps[1:]:
            if p['slot']=='shoes': continue
            i,j,c=flips(p); i0,_,c0=flips(p,pos='rest'); print(n,p['name'],'creased live',len(i),'at rest',len(i0), 'free max', round(float(p['free'].max()),2) if 'free' in p else '')
