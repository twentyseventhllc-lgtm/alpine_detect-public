#!/bin/bash
# after chain_gap.sh: the 2025 gap search once more with the softer infrared finder (only infrared)
S=/data/glacier_work; cd $S/search/score/colour; L=out/log_chain.txt
while pgrep -f "chain_gap.sh" >/dev/null; do sleep 20; done
for t in 1 2 3; do nice -n 10 ../../../venv/bin/python -W ignore gapfill.py 2025 ns3_2025 2 120 ironly=1 > out/log_gap_2025soft.txt 2>&1; tail -n1 out/log_gap_2025soft.txt | grep -qi "time limit\|left" || break; done; echo "$(date -u +%H:%M:%S) 2025 soft: $(tail -n1 out/log_gap_2025soft.txt)" >> $L
