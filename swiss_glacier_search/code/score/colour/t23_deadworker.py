"""t23_deadworker.py: one worker is killed in the middle (by itself, os._exit); the run must go on with new workers and the lost cells must be tried again"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import os,glob; import nirsweep3 as n3, fastread
for f in glob.glob(S+"/search/score/colour/out/dw26_*"): os.remove(f)
flag=S+"/search/score/colour/out/dw26_flag.txt"; r=fastread.read
def bad(a,E0,N0,E1,N1,conns=4):
    if not os.path.exists(flag): open(flag,"w").write("x"); os._exit(9)
    return r(a,E0,N0,E1,N1,conns=conns)
fastread.read=bad; sys.argv=["nirsweep3.py","2026","2","2","both","n=6","seed=5","tag=dw26"]; n3.main()
