"""look.py out sim joint yaw,pitch,high[,dx,dy,dz] : quick picture round a joint"""
import sys; import draw as D; from draw import *
out,f,j,v=sys.argv[1:5]; h,parts=load(f); W=np.array(h['world']).reshape(-1,16)[:,12:15]; q=[float(x) for x in v.split(',')]; q+=[0]*(6-len(q))
if len(sys.argv)>5: parts=[p for p in parts if p['name']!='body']
draw(parts,q[0],W[int(j)]+np.array(q[3:6]),q[2],w=850,h=1000,pitch=q[1]).save(out,quality=92)
