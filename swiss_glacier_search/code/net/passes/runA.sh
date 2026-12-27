#!/bin/bash
# runA.sh SET WORKERS years... : plain-photo search of a pass, year after year; can be started again (finished squares are kept)
s=$1; w=$2; shift 2; cd /data/glacier_work/search/net/model
for y in "$@"; do
  low=$(python3 -c "import json;L=json.load(open('limits.json'));print(L.get('$y',L['all'])['low'])")
  for t in 1 2 3; do ../../../cenv/bin/python -u -W ignore netsweep.py $y $w 400 conns=${CONNS:-4} cells=../passes/${s}_$y.csv tag=${s}_$y review=$low net=/data/glacier_work/search/net/model/w/final_2026-12-27.pt >> ../passes/${s}_$y.log 2>&1; done
  echo "$(date -u +%H:%M:%S) $s $y $(tail -1 ../passes/${s}_$y.log)" >> ../passes/run_$s.log
done
echo "$(date -u +%H:%M:%S) END $s" >> ../passes/run_$s.log
