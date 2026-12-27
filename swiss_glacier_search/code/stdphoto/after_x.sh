#!/bin/bash
# waits until the two searches on the newest photos (std25, std25x) are over, then searches the never flown squares on the second newest photo year
S=/data/glacier_work; cd $S/search/stdphoto
while pgrep -f "after_main.sh|stdsweep.py 3 600 tag=std25" >/dev/null; do sleep 30; done
tail -n1 out/log_std25x_run1.txt | grep -q "done:\|finished run:" || { echo "$(date -u +%H:%M:%S) std25x did not end properly, second year not started" >> out/log_after.txt; exit 1; }
echo "$(date -u +%H:%M:%S) starting std25k2" >> out/log_after.txt
STD_K=2 exec $S/cenv/bin/python -u -W ignore stdsweep_k.py 3 900 tag=std25k2 >> out/log_std25k2_run1.txt 2>&1
