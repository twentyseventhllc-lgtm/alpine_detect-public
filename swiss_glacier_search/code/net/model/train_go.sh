#!/bin/bash
# train_go.sh NAME SECONDS [keys of train.py]: training with two processes of one thread each, both held on processors 0 and 1
S=/data/glacier_work; cd $S/search/net/model; N=$1; L=$2
MALLOC_MMAP_THRESHOLD_=4000000000 MALLOC_TRIM_THRESHOLD_=8000000000 nohup timeout $((L+200)) $S/cenv/bin/python -u -W ignore train.py "$@" > out/$N.log 2>&1 &
sleep 14; i=0; for p in $(pgrep -f "train.py $N $L"); do if [ "$(cat /proc/$p/comm)" != timeout ]; then taskset -acp $((i%2)) $p > /dev/null; i=$((i+1)); fi; done
