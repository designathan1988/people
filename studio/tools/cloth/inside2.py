import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator')
import compose,numpy as np,fitted
for w,slot in ((8,'bottom'),(10,'bottom'),(13,'bottom'),(1,'bottom'),(5,'top'),(13,'top')):
    b=compose.Body(compose.cast()[w]['appearance']); o,hid=compose.outfit(b); n=b.b; tri=b.c['skin_triangles'].astype(int).reshape(-1,3); tri=tri[(tri<n).all(1)]; N=b.normals(b.p)
    g=[g for g in o if g['slot']==slot][0]; P=g['P']; idx,s=fitted.nearest(P,b.p,tri); S=(b.p[idx]*s[...,None]).sum(1); M=(N[idx]*s[...,None]).sum(1); d=((P-S)*M).sum(1); gone=g.get('gone'); T=g['levels'][0]; 
    use=np.zeros(len(P),bool); use[T]=True; bad=use&(d<-.006); h0=g['h'] if 'h' in g else None
    print(w,g['name'],'keys',[k for k in g if k not in('P','N')][:20],'pelvis',b.joints[27].round(3),'thigh',b.joints[43].round(3)); X=P[bad]; print('  visible bad',bad.sum())
    for lo in np.arange(.5,1.6,.05):
        m=bad&(P[:,1]>=lo)&(P[:,1]<lo+.05)
        if m.sum()>3: print('   y %.2f n %d |x| %.3f..%.3f med %.3f z %.3f..%.3f med %.3f d %.0f'%(lo,m.sum(),abs(P[m,0]).min(),abs(P[m,0]).max(),np.median(abs(P[m,0])),P[m,2].min(),P[m,2].max(),np.median(P[m,2]),d[m].min()*1000))
