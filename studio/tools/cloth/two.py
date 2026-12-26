# two.py out sims... : each sim seen from 45 and 90, small
import sys; from draw import *
out,view=sys.argv[1:3]; rows=[]
for n in sys.argv[3:]:
    h,ps=load(n); hip=np.array(h['world'])[27][12:15]; ims=[]
    for v in view.split('/'):
        q=[float(x) for x in v.split(',')]; ims.append(draw(ps,q[0],hip+np.array([0,q[1],0]),q[2],w=int(700*(q[3] if len(q)>3 else 1)),h=700,pitch=q[4] if len(q)>4 else 0))
    rows.append(np.concatenate([np.asarray(i) for i in ims],1))
w=max(r.shape[1] for r in rows); Image.fromarray(np.concatenate([np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows],0)).save(out,quality=88)
