import json,sys,copy
C=json.load(open('/home/user/citizens/people/library/cast.json'))['cast']
def who(i,**o):
    a=copy.deepcopy(C[i]['appearance'])
    if o:
        a['outfit']=dict(top=None,bottom=None,full=None,shoes=None,accessory=None)
        for k,v in o.items(): a['outfit'][k]=v if isinstance(v,dict) else dict(name=v)
    return a
H='/home/user/audit/work_clothes/h/'
def job(n,i,clip,t=1,settle=60,**o): return dict(out=H+n,person=who(i,**o),clip=clip,t=t,settle=settle)
