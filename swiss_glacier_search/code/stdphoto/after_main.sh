#!/bin/bash
# waits until the main 25 cm search (tag std25) has ended by itself, then searches the partly covered squares (net/passes/extra25.csv)
S=/data/glacier_work; cd $S/search/stdphoto
while pgrep -f "stdsweep.py 3 600 tag=std25$" >/dev/null; do sleep 20; done
echo "$(date -u +%H:%M:%S) main run has ended, starting std25x" >> out/log_after.txt
exec $S/cenv/bin/python -u -W ignore stdsweep.py 3 600 tag=std25x cells=$S/search/net/passes/extra25.csv >> out/log_std25x_run1.txt 2>&1
