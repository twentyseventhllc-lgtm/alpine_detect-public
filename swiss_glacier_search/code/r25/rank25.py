"""rank25.py LIST STEP [...]: rank_year.py of round r46 for the 2025 flights with a longer window list (nmax 15000 instead of 6000). Same words as rank_year.py.
Files go to search/r46/work/i25_* and c25_* (own names, nothing of the 2024/2026 round is touched)."""
import os,sys
R="/data/glacier_work/search/r46/"; sys.path.insert(0,R)
import cv2; cv2.setNumThreads(1)
import rank_year as ry
ry.RUNS["i25"]["nmax"]=int(os.environ.get("NMAX","15000"))
L,st=sys.argv[1],sys.argv[2]; assert L in("i25","c25"); q=ry.RUNS[L]; a=sys.argv[3:]
if st=="first": ry.step_first(L,q)
if st=="fetch": ry.fetch(ry.todo(L),float(a[0]),int(a[1]))
if st=="measure": ry.step_measure(L,q,float(a[0]))
if st=="second": ry.step_second(L,q) if q["kind"]=="ir" else ry.step_colour([L])
