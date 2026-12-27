# test_restart.sh NET : the search program is killed twice (kill -9 of the main program) and started again; result must be the same as without a stop
S=/data/glacier_work; O=$S/search/stdphoto; P="$S/cenv/bin/python -u -W ignore"; cd $O; rm -f out/rs.* 
$P stdsweep.py 3 60 cells=lists/rs60.csv tag=rs $1 > rs_1.log 2>&1 & p=$!; sleep 28; kill -9 $p; sleep 4; wc -l out/rs.done out/rs.csv; pgrep -fc "stdsweep.py 3 60 cells=lists/rs60.csv"
printf '2700000 11' >> out/rs.done                    # a line cut off in the middle, as after a power failure
$P stdsweep.py 3 60 cells=lists/rs60.csv tag=rs $1 > rs_2.log 2>&1 & p=$!; sleep 24; kill -9 $p; sleep 4; wc -l out/rs.done out/rs.csv
$P stdsweep.py 3 60 cells=lists/rs60.csv tag=rs $1 > rs_3.log 2>&1; tail -n 2 rs_3.log; head -n 1 rs_3.log; wc -l out/rs.done out/rs.csv out/rs.failed
