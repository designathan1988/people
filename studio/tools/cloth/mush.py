import sys, numpy as np; from draw import *; import draw as D
from scipy.sparse import coo_matrix, diags
def ez(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def zone_of(Q,J,reach):
    z=np.zeros(len(Q)); S=J[43,1]/.84
    for u,f in ((51,18),(52,19)):
        sg=np.sign(J[u][0]); pit=J[u]+(J[f]-J[u])/np.linalg.norm(J[f]-J[u])*.05+np.array([-sg*.02,-.075*S,0]); r=np.linalg.norm((Q-pit)*[1,1,.8],axis=1); z=np.maximum(z,ez(1.7-1.7*r/(reach*S))*ez((J[u][1]-.01-Q[:,1])/.05))
    return z
if __name__=='__main__':
    f,K,reach=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); h,parts=load(f); W=np.array(h['world']).reshape(-1,16); J=np.array(h['joints']).reshape(-1,3); p=[q for q in parts if q.get('slot')=='top'][0]; S=p['S']; T=S[p['T']]; R=p['rest']; X=p['P'].copy(); n=len(R)
    i=np.concatenate([T[:,0],T[:,1],T[:,2],T[:,1],T[:,2],T[:,0]]); j=np.concatenate([T[:,1],T[:,2],T[:,0],T[:,0],T[:,1],T[:,2]]); A=coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)).tocsr(); A.data[:]=1; d=np.asarray(A.sum(1)).reshape(-1); A=diags(1/np.maximum(d,1))@A
    z=zone_of(R,J,reach)*(d>0); a=X.copy(); r=R.copy(); k=(.6*z)[:,None]
    for v in range(K): a+=(A@a-a)*k; r+=(A@r-r)*k
    # turn of each point: of its neighbourhood, from rest to pose, by the best fit
    m=np.flatnonzero(z>.001); B=np.tile(np.eye(3),(n,1,1)); Ac=(A.tolil().rows)
    for q in m:
        o=Ac[q]; M=(r[o]-r[q]).T@(a[o]-a[q]); U,s,V=np.linalg.svd(M); D_=np.diag([1,1,np.sign(np.linalg.det(V.T@U.T))]); B[q]=V.T@D_@U.T
    new=a+(B@(R-r)[...,None])[...,0]*(.6 if len(sys.argv)<5 else float(sys.argv[4])); X[m]=new[m]; p['P']=X[S]
    c=W[51,12:15]; pp=[p]
    draw(pp,110,c+np.array([0,-.12,-.05]),.40,w=850,h=1000,pitch=10).save('a.jpg',quality=92); draw(pp,55,c+np.array([0,-.1,0]),.40,w=850,h=1000,pitch=5).save('b.jpg',quality=92)
