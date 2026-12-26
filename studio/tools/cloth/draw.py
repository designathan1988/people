"""python3 draw.py out.jpg sim yaw [cx cy cz high] ... : a quick picture of what sim.mjs wrote"""
import json, sys, os
import numpy as np, numba as nb
from PIL import Image
OUT='/home/user/citizens/people/outfits/'; NEW=os.environ.get('NEW')
def load(f):
    h=json.load(open(f+'.json')); raw=open(f+'.bin','rb').read(); o=[]
    for p in h['parts']:
        g=lambda k,t: np.frombuffer(raw,t,p[k][1],p[k][0]) if p.get(k) else None
        q=dict(p); q['P']=g('P','f4').reshape(-1,3).astype('f8'); q['T']=g('T','u4').reshape(-1,3).astype('i8')
        for k,t,w in (('rest','f4',3),('A','u4',3),('uv','f4',2)):
            if p.get(k): q[k]=g(k,t).reshape(-1,w)
        if p.get('S'): q['S']=g('S','u4').astype('i8')
        for k in ('press','on'):
            if p.get(k): q[k]=g(k,'f4')
        if p.get('aim'): q['aim']=g('aim','f4').reshape(-1,3)
        if p.get('F'): q['F']=g('F','i4')
        if p.get('free'): q['free']=g('free','f4')
        o.append(q)
    return h,o
@nb.njit(cache=True)
def rast(S,T,z,hit,bary,part,k):
    H,W=z.shape
    for f in range(len(T)):
        a,b,c=S[T[f,0]],S[T[f,1]],S[T[f,2]]
        x0=max(0,int(min(a[0],b[0],c[0]))); x1=min(W-1,int(max(a[0],b[0],c[0]))+1); y0=max(0,int(min(a[1],b[1],c[1]))); y1=min(H-1,int(max(a[1],b[1],c[1]))+1)
        d=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(d)<1e-12: continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px,py=x+.5,y+.5; u=((px-a[0])*(c[1]-a[1])-(py-a[1])*(c[0]-a[0]))/d; v=((b[0]-a[0])*(py-a[1])-(b[1]-a[1])*(px-a[0]))/d
                if u<0 or v<0 or u+v>1: continue
                q=a[2]+(b[2]-a[2])*u+(c[2]-a[2])*v
                if q>z[y,x]: z[y,x]=q; hit[y,x]=f; part[y,x]=k; bary[y,x,0]=u; bary[y,x,1]=v
def frame(yaw,pitch=0):
    a=np.radians(yaw); e=np.radians(pitch); f=np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)]); r=np.array([np.cos(a),0,-np.sin(a)]); return np.stack([r,np.cross(f,r),f])
PIC={}
def pic(n):
    if n not in PIC: PIC[n]=np.array(Image.open((NEW+'/'+n) if NEW and os.path.exists(NEW+'/'+n) else OUT+n).convert('RGB')).astype('f4')/255
    return PIC[n]
def normals(P,T,S):
    t=S[T] if S is not None else T; n=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]); N=np.zeros_like(P)
    for e in range(3): np.add.at(N,t[:,e],n)
    if S is not None: N=N[S]
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
def smooth_body(P,T): return normals(P,T,None)
def draw(parts,yaw,c,high,w=900,h=1100,ss=2,pitch=0,fold=True,mark=None):
    M=frame(yaw,pitch); k=h*ss/high; H,W=h*ss,w*ss; z=np.full((H,W),-1e9); hit=np.zeros((H,W),'i8'); part=np.full((H,W),-1,'i8'); bary=np.zeros((H,W,2))
    for i,p in enumerate(parts):
        Q=(p['P']-c)@M.T; S=np.stack([W/2+Q[:,0]*k,H/2-Q[:,1]*k,Q[:,2]],1); p['Q']=Q; rast(S,p['T'],z,hit,bary,part,i)
    sun=np.array([.45,.72,.55]); sun/=np.linalg.norm(sun); u=np.cross([0,1,0],sun); u/=np.linalg.norm(u); L=np.stack([u,np.cross(sun,u),sun]); Z=1400; sz=np.full((Z,Z),-1e9); d1=np.zeros((Z,Z),'i8'); d2=np.zeros((Z,Z),'i8'); d3=np.zeros((Z,Z,2)); mid=np.array([0,.9,0.])
    for p in parts:
        Q=(p['P']-mid)@L.T; rast(np.stack([Z/2+Q[:,0]*Z/2.4,Z/2-Q[:,1]*Z/2.4,Q[:,2]],1),p['T'],sz,d1,d3,d2,0)
    img=np.empty((H,W,3)); img[:]=[.55,.57,.60]
    for i,p in enumerate(parts):
        m=part==i
        if not m.any(): continue
        f=p['T'][hit[m]]; b=np.concatenate([1-bary[m].sum(1,keepdims=True),bary[m]],1); N=p.get('N'); N=normals(p['P'],p['T'],p.get('S')) if N is None else N; n=(N[f]*b[...,None]).sum(1); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12; X=(p['P'][f]*b[...,None]).sum(1)
        g=n; back=(n@M[2])<-.05; ao=np.ones(len(n))
        if p['name']=='body': col=np.tile([.62,.40,.30],(len(n),1))
        else:
            col=np.tile(p['colour'],(len(n),1)).astype(float); uv=(p['uv'][f]*b[...,None]).sum(1)
            if os.path.exists(OUT+p['name']+'_fold.png'):
                F=pic(p['name']+'_fold.png'); s=F.shape[0]; ix=np.clip((uv[:,0]*s).astype(int),0,s-1); iy=np.clip(((1-uv[:,1])*s).astype(int),0,s-1); t=F[iy,ix]*2-1; I=pic(p['name']+'_info.png')[iy,ix]; ao=.55+.45*np.clip((I[:,0]-.35)/.5,0,1); zz=I[:,2]*2; col=np.where(((zz>.5)&(zz<1.5))[:,None],np.array(p['colour2']),col); col=np.where((zz>=1.5)[:,None],np.array(p['colour3']),col)
                if p.get('pattern'): v=uv*p['metres']; q=np.sin(v[:,1]*2*np.pi/.03)>0; col=np.where(q[:,None],col,np.array(p['colour2'])) # stripes stand for any print
                if fold:
                    A=p['P'][f]; U=p['uv'][f]; e1,e2=A[:,1]-A[:,0],A[:,2]-A[:,0]; d1_,d2_=U[:,1]-U[:,0],U[:,2]-U[:,0]; det=d1_[:,0]*d2_[:,1]-d1_[:,1]*d2_[:,0]; sg=np.sign(det)[:,None]; tx=(e1*d2_[:,1:]-e2*d1_[:,1:])*sg; ty=(e2*d1_[:,:1]-e1*d2_[:,:1])*sg
                    tx-=n*(tx*n).sum(1,keepdims=True); ty-=n*(ty*n).sum(1,keepdims=True); tx/=np.linalg.norm(tx,axis=1,keepdims=True)+1e-12; ty/=np.linalg.norm(ty,axis=1,keepdims=True)+1e-12; g=tx*t[:,:1]+ty*t[:,1:2]+n*np.maximum(t[:,2:],.05); g/=np.linalg.norm(g,axis=1,keepdims=True)
        g=np.where(back[:,None],-g,g); Q=(X-mid)@L.T; sx=np.clip((Z/2+Q[:,0]*Z/2.4).astype(int),0,Z-1); sy=np.clip((Z/2-Q[:,1]*Z/2.4).astype(int),0,Z-1); lit=(sz[sy,sx]<Q[:,2]+.006)*1.0
        li=1.25*lit*np.maximum(g@sun,0); amb=.42+.33*g[:,1]+.12*(g@M[2]); c_=col*(li[:,None]*[1,.95,.88]+np.maximum(amb,.05)[:,None]*[.92,.97,1.08]*ao[:,None])
        if back.any() and p['name']!='body': c_[back]*=.55
        img[m]=np.clip(c_,0,1)**(1/2.2)
    im=Image.fromarray((np.clip(img,0,1)*255).astype('u1')).resize((w,h),Image.LANCZOS); return im
if __name__=='__main__':
    a=sys.argv[1:]; out,f=a[:2]; h,parts=load(f); views=a[2:]; ims=[]
    J=np.array(h['world']); hip=J[27][12:15]
    for v in views:
        q=[float(x) for x in v.split(',')]; yaw=q[0]; dy=q[1] if len(q)>1 else 0; high=q[2] if len(q)>2 else 1.0; ims.append(draw(parts,yaw,hip+np.array([0,dy,0]),high,w=int(1000*(q[3] if len(q)>3 else .8)),h=1000,pitch=q[4] if len(q)>4 else 0))
    o=Image.new('RGB',(sum(i.width for i in ims),1000)); x=0
    for i in ims: o.paste(i,(x,0)); x+=i.width
    o.save(out,quality=90)
