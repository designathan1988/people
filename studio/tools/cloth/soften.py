"""soften.py garment rounds reach outdir : bone shares of a top go over into each other more widely round the armpit"""
import sys, numpy as np; sys.path.insert(0,'/home/user/citizens/studio/generator'); import pack, compose
from scipy.sparse import coo_matrix
name,K,reach,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
h,a=pack.read(f'/home/user/citizens/people/outfits/{name}.people'); a=dict(a); T=a['index'].astype(int); fit='m' if 'fit_m' in a and name not in('blouse','tee_fitted','shirt_fitted') else 'f'
b=compose.Body(compose.cast()[10 if fit=='m' else 2]['appearance']); P=np.asarray(compose.garment_points(a,h,fit,b)); n=len(P)
one=np.unique(np.round(P,5),axis=0,return_inverse=True)[1].reshape(-1); m=one.max()+1; W=np.zeros((m,53)); cnt=np.zeros(m); Q=np.zeros((m,3)); np.add.at(Q,one,P); np.add.at(cnt,one,1); Q/=cnt[:,None]
for k in range(4): np.add.at(W,(one,a['bones'][:,k].astype(int)),a['shares'][:,k]/255.)
W/=np.maximum(W.sum(1,keepdims=True),1e-9); e=one[T]; i=np.concatenate([e[:,0],e[:,1],e[:,2],e[:,1],e[:,2],e[:,0]]); j=np.concatenate([e[:,1],e[:,2],e[:,0],e[:,0],e[:,1],e[:,2]]); A=coo_matrix((np.ones(len(i)),(i,j)),shape=(m,m)).tocsr(); A.data[:]=1; l=1/(np.linalg.norm(Q[i]-Q[j],axis=1)+.002); A=coo_matrix((l,(i,j)),shape=(m,m)).tocsr(); d=np.asarray(A.sum(1)).reshape(-1); 
from scipy.sparse import diags
A=diags(1/np.maximum(d,1e-9))@A
J=b.joints; zone=np.zeros(m); ez=lambda x:(lambda x:x*x*(3-2*x))(np.clip(x,0,1))
ARM={51:(51,18),52:(52,19)}
for s,(u,f) in ARM.items():
    sg=np.sign(J[u][0]); arm=(J[f]-J[u])/np.linalg.norm(J[f]-J[u]); down=np.array([-arm[1]*-1,0,0]); pit=J[u]+arm*.05+np.array([-sg*.02,-.075,0])*(J[43,1]/.84)
    r=np.linalg.norm((Q-pit)*[1,1,.8],axis=1); zone=np.maximum(zone,ez(1.6-1.6*r/reach)*ez((J[u][1]-.015-Q[:,1])/.05))
hood=np.isin(np.arange(53),[26,11]); 
for v in range(K): W+=(A@W-W)*(.6*zone)[:,None]
W=W[one]; o=np.argsort(-W,1)[:,:4]; w=np.take_along_axis(W,o,1); w/=w.sum(1,keepdims=True); s=np.round(w*255); s[:,0]+=255-s.sum(1); ch=zone[one]>.001; a['bones']=np.where(ch[:,None],o,a['bones']).astype('u1'); a['shares']=np.where(ch[:,None],s,a['shares']).astype('u1'); a['bones'][a['shares']==0]=0
h.pop('arrays',None); pack.write(f'{out}/{name}.people',a,**h); print(name,'points',int(ch.sum()))
