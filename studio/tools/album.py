"""album.py [who ...] : ten pictures of each person, one file each"""
import json,sys,subprocess,os,concurrent.futures as F
from PIL import Image
R='/home/user/citizens/'; C=json.load(open(R+'people/library/cast.json'))['cast']; who=[int(x) for x in sys.argv[1:]] or range(16)
V=[('01_face','face',0,'idle',1,1,'studio',{}),('02_three_quarters','face',35,'idle',1.6,1,'studio',{}),('03_eye','eyes',12,'idle',1,1,'studio',{}),('04_smile','face',10,'idle',1,1,'day',dict(joy=1,open=.12)),('05_hair_against_light','bust',165,'idle',1,1,'backlight',{}),('06_walking','body',28,'walkN1',.4,1,'day',{}),('07_sitting','body',-40,'sitIdle',1,1,'day',{}),('08_hand','hands',60,'idle',1,1,'day',{}),('09_back','body',180,'idle',1,1,'day',{}),('10_running','body',20,'run',.3,1,'day',{})]
O=os.environ.get('ONLY','').split(','); V=[v for v in V if O==[''] or v[0][:2] in O]
def go(i):
    c=C[i]; n='%02d_%s_%s_%s'%(i,c['sex'],c['age'],c['wear']); d='/tmp/album/'+n; os.makedirs(d,exist_ok=True)
    s=[dict(file=d+'/'+v[0]+'.png',person=c['appearance'],settle=70,face=v[7],set=dict(view=v[1],yaw=v[2],pitch=2,clip=v[3],t=v[4]+float(os.environ.get('LATE','0')),zoom=v[5],light=v[6],**({'gaze':[0,0]} if v[3]=='idle' and 'light' not in v[0].split('_') and v[1] in('face','bust','eyes') and abs(v[2])<60 else {}))) for v in V]
    json.dump(dict(width=1400,height=1700,shots=s),open('/tmp/album/%d.json'%i,'w')); r=subprocess.run(['node',R+'studio/tools/shots.cjs','/tmp/album/%d.json'%i],capture_output=True,text=True); o=R+'pictures/people/'+n; os.makedirs(o,exist_ok=True)
    for v in V: Image.open(d+'/'+v[0]+'.png').convert('RGB').save(o+'/'+v[0]+'.jpg',quality=88); os.remove(d+'/'+v[0]+'.png')
    return n,[x for x in r.stdout.splitlines() if 'ms' not in x][:3]
with F.ThreadPoolExecutor(1) as p:
    for r in p.map(go,who): print(*r,flush=True)
