import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator')
import compose,pack,numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
for n,w,k in (('blazer',11,'m'),('blazer_fitted',3,'f')):
    f='/home/user/audit/bako/'+n; h,a=pack.read(f+'.people'); b=compose.Body(compose.cast()[w]['appearance']); P=np.asarray(compose.garment_points(a,h,k,b)); T=a['index'].astype(int); one=np.unique(np.round(P,5),axis=0,return_inverse=True)[1].reshape(-1); t=one[T]; c=connected_components(coo_matrix((np.ones(3*len(t)),(t.ravel(),np.roll(t,-1,1).ravel())),(one.max()+1,)*2),directed=False)[1]; c=c[t[:,0]]
    I=np.array(Image.open('/home/user/audit/keep_clothes/'+n+'_info.png')); s=len(I); uv=a['uv'][T].mean(1)/65535; Z=I[np.clip(((1-uv[:,1])*s).astype(int),0,s-1),np.clip((uv[:,0]*s).astype(int),0,s-1)][:,2]; J=b.joints; print(n,'neck',J[26].round(3),'wrist',J[9].round(3),'metres',h['metres'])
    for q in np.unique(c):
        m=c==q; X=P[T[m]].reshape(-1,3); u=a['uv'][T[m]].reshape(-1,2)/65535; print('  comp',q,'faces',m.sum(),'zone',np.bincount((Z[m]/255*2).round().astype(int),minlength=3),'x %.3f..%.3f y %.3f..%.3f z %.3f..%.3f'%(X[:,0].min(),X[:,0].max(),X[:,1].min(),X[:,1].max(),X[:,2].min(),X[:,2].max()),'uv %.2f-%.2f %.2f-%.2f'%(u[:,0].min(),u[:,0].max(),u[:,1].min(),u[:,1].max()))
