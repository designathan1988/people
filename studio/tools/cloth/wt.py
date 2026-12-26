import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator')
import compose,numpy as np,time
for w in range(6):
    b=compose.Body(compose.cast()[w]['appearance']); t=time.time(); Q=b.worn(.55); dt=time.time()-t; J=b.joints; S=J[43,1]/.84
    P=b.p[:b.b]; Q=Q[:b.b]
    for nm,X in (('skin',P),('worn',Q)):
        o=[]
        for y in np.arange(J[43,1]-.10,J[51,1]+.03,.04):
            m=(np.abs(X[:,1]-y)<.012)&(np.abs(X[:,0])<.075)&(np.abs(X[:,0])>.03)&(X[:,2]>0); s=(np.abs(P[:,1]-y)<.012)&(np.abs(X[:,2]-J[27,2])<.05)&(np.abs(X[:,0])<.24); o.append((round(float(X[m][:,2].max()),3) if m.any() else None, round(float(np.abs(X[s][:,0]).max()),3) if s.any() else None))
        print(w,nm,o)
    print('  time',round(dt,3),'max out mm',round((np.linalg.norm(Q-P,axis=1)).max()*1000))
