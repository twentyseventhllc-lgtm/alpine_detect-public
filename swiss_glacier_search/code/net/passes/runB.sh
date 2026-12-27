#!/bin/bash
# runB.sh SET WORKERS years... : like runA.sh but with the repaired program check/netsweep2.py (25 cm squares are listed in TAG.skipped, not counted as searched); waits until no other sweep runs; can be started again
s=$1; w=$2; shift 2; S=/data/glacier_work; cd $S/search/net/check
while pgrep -f "tag=c25_2020|tag=X_2024" > /dev/null; do sleep 5; done
for y in "$@"; do
  low=$(python3 -c "import json;L=json.load(open('$S/search/net/model/limits.json'));print(L.get('$y',L['all'])['low'])")
  for t in 1 2 3; do nice -n 10 $S/cenv/bin/python -u -W ignore netsweep2.py $y $w 400 conns=${CONNS:-4} cells=$S/search/net/passes/${s}_$y.csv tag=${s}_$y low=$low review=$low net=$S/search/net/model/w/final_2026-12-27.pt >> $S/search/net/passes/${s}_$y.log 2>&1; tail -1 $S/search/net/passes/${s}_$y.log | grep -q " 0 cells failed" && break; done
  echo "$(date -u +%H:%M:%S) $s $y $(tail -1 $S/search/net/passes/${s}_$y.log)" >> $S/search/net/passes/run_$s.log
done
echo "$(date -u +%H:%M:%S) END $s" >> $S/search/net/passes/run_$s.log
