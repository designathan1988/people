"""page.py name,who,view,yaw,zoom,px,py,clip,t[,settle] ... : the real page; one start, each picture a file of its own in audit/one"""
import json,subprocess,sys
from PIL import Image
C=json.load(open('/home/user/citizens/people/library/cast.json'))['cast']; shots=[]
for s in sys.argv[1:]:
    q=s.split(','); n,who,view,yaw,zoom,px,py,clip,t=q[:9]; shots.append(dict(file=f'/home/user/audit/one/{n}.png',person=C[int(who)]['appearance'],settle=int(q[9]) if len(q)>9 else 80,face={},set=dict(view=view,yaw=float(yaw),pitch=0,zoom=float(zoom),pan=[float(px),float(py),0],clip=clip,t=float(t),light='studio')))
j=f'/home/user/audit/one/_cl_{sys.argv[1].split(",")[0]}.json'; json.dump(dict(width=1400,height=1700,shots=shots),open(j,'w')); subprocess.run(['node','/home/user/citizens/studio/tools/shots.cjs',j],stdout=subprocess.DEVNULL)
for s in shots:
    f=s['file']; Image.open(f).convert('RGB').save(f[:-4]+'.jpg',quality=93); print('done',f[:-4]+'.jpg')
