#!/bin/bash
# waits until std25 and std25x are over, then searches the never flown squares once more on their best other photo year (dups/run_YEAR.csv, tag std25b)
S=/data/glacier_work; cd $S/search/stdphoto
while pgrep -f "after_main.sh|stdsweep.py 3 600 tag=std25" >/dev/null; do sleep 20; done
for y in 2022 2019 2018 2021 2023 2024 2017 2020; do
  echo "$(date -u +%H:%M:%S) starting std25b $y" >> out/log_after.txt
  STD_Y=$y $S/cenv/bin/python -u -W ignore stdsweep_y.py 3 900 tag=std25b cells=$S/search/stdphoto/dups/run_$y.csv >> out/log_std25b_run1.txt 2>&1
done
echo "$(date -u +%H:%M:%S) std25b finished" >> out/log_after.txt
