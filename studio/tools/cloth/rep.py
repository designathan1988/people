import sys
class R:
    def __init__(s,f): s.f=f; s.s=open(f).read()
    def __call__(s,a,b,n=1):
        assert s.s.count(a)==n,(s.s.count(a),a[:100]); s.s=s.s.replace(a,b)
    def save(s): open(s.f,'w').write(s.s)
