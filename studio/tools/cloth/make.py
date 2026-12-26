import sys,os,time; sys.path.insert(0,'/home/user/citizens/studio/generator'); sys.dont_write_bytecode=True
import sewing; sewing.OUT='/home/user/audit/made'
import wardrobe
for k in sys.argv[1:]:
    t=time.time(); wardrobe.G[k][1](k); print(k,'%.0f s'%(time.time()-t),flush=True)
