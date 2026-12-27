# final_measure.sh TAG : whole measuring of w/TAG.pt with three processes: painted set, 460 test cells, real people
S=/data/glacier_work; O=$S/search/stdphoto; P="$S/cenv/bin/python -u -W ignore"; cd $O; T=$1; rm -f out/w_${T}_a_test25*.csv
(for q in 0 1 2; do $P measure25.py w/$T.pt a part=$q parts=3 > fm_w$q.log 2>&1; done; $P people25.py w/$T.pt tag=$T > fm_p.log 2>&1; $P people25.py w/$T.pt tag=$T list=extra_people.csv name=_extra >> fm_p.log 2>&1; $P people25.py w/$T.pt tag=$T list=jj_all.csv name=_jj >> fm_p.log 2>&1; $P cells25.py w/$T.pt a part=old lo=-2.5 tag=${T}_2 > fm_c2.log 2>&1) &
$P cells25.py w/$T.pt a part=new skip=0 step=2 lo=-2.5 tag=${T}_0 > fm_c0.log 2>&1 &
$P cells25.py w/$T.pt a part=new skip=1 step=2 lo=-2.5 tag=${T}_1 > fm_c1.log 2>&1 &
wait
$S/venv/bin/python -W ignore - $T <<'P'
import sys,pandas as pd; t=sys.argv[1]; O="/data/glacier_work/search/stdphoto/out/"
for e in ("","km."): pd.concat([pd.read_csv(f"{O}c_{t}_{k}_a.{e}csv") for k in (0,1,2)]).drop_duplicates().to_csv(f"{O}c_{t}_a.{e}csv",index=False)
P
echo READY
