"""t22_restart.py: does a stopped run go on where it was, and are failed cells tried again? First run with a reader that fails for some cells, second run with the normal reader"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import os,glob; import nirsweep3 as n3, fastread
for f in glob.glob(S+"/search/score/colour/out/rt26_*"): os.remove(f)
r=fastread.read
def bad(a,E0,N0,E1,N1,conns=4):
    if int(round((E0+6)/200))%2: raise IOError("made up failure")
    return r(a,E0,N0,E1,N1,conns=conns)
A=["nirsweep3.py","2026","2","2","both","n=6","seed=4","tag=rt26"]
sys.argv=A; fastread.read=bad; print("--- run with failures"); n3.main(); fastread.read=r; print("--- run again, normal"); n3.main(); print("--- third run"); n3.main()
