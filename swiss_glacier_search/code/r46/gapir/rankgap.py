"""rankgap.py LIST STEP [...] : rank_year.py for the infrared lists of the gap search (score/colour/gapfill.py -> out/gap_ns3_*_ir.csv). LIST g25 | g24 | g26. STEP first | fetch SEC [CONN] | measure SEC | second | prune KEEP
Files: r46/work/LIST_*"""
import os,sys
R="/data/glacier_work/search/r46/"; sys.path.insert(0,R); sys.dont_write_bytecode=True
import cv2; cv2.setNumThreads(1)
import rank_year as ry
G4=ry.G4; NM=int(os.environ.get("NMAX","1500"))
ry.RUNS.update(g25=dict(tag="gap_ns3_2025",kind="ir",pset="p25",pick=G4(2025),nmax=NM,year=2025),g24=dict(tag="gap_ns3_2024i",kind="ir",pset="r46",pick=G4(2024),nmax=NM,year=2024),g26=dict(tag="gap_ns3_2026",kind="ir",pset="r46",pick=G4(2026),nmax=NM,year=2026))
L,st=sys.argv[1],sys.argv[2]; q=ry.RUNS[L]; a=sys.argv[3:]
if st=="first": ry.step_first(L,q)
if st=="fetch": ry.fetch(ry.todo(L),float(a[0]),int(a[1]) if len(a)>1 else 6)
if st=="measure": ry.step_measure(L,q,float(a[0]))
if st=="second": ry.step_second(L,q)
if st=="prune": ry.step_prune(L,q,int(a[0]))
