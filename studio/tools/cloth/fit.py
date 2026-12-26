import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'/home/user/citizens/studio/generator'); import fitted, vee, paths, os
N='/home/user/audit/work_clothes/new'
os.makedirs(N+'/p',exist_ok=True)
if not os.path.exists(N+'/p/outfits'): os.symlink(N,N+'/p/outfits')
class P: PEOPLE=N+'/p'
for n in sys.argv[1:]:
    if n in fitted.KIND: fitted.take_in(n,N)
    if n in fitted.LEGS: fitted.falls(n,N)
    vee.paths=P
    if n in ("skirt_midi","skirt_flared"): vee.quiet(n)
    vee.hem(n,*vee.WHO['m' if n in vee.MEN else 'f'])
    if os.environ.get("COVER"): import covers; covers.hides(n,N)
