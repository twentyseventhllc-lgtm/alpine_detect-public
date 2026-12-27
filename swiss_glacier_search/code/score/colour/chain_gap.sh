#!/bin/bash
# one after the other (small memory): waits for the running 2025 gap search, then the holes of the plain-photo passes, then the gap searches of the other lists
S=/data/glacier_work; cd $S/search/score/colour; L=out/log_chain.txt; say(){ echo "$(date -u +%H:%M:%S) $*" >> $L; }
while pgrep -f "gapfill.py 2025 ns3_2025" >/dev/null; do sleep 15; done; say "2025 gap search has ended"
bash $S/search/net/passes/runB.sh H 1 2018 2019 2020 2021 2022 2023 2024; say "holes of the plain passes done"
for q in "2024 ns3_2024i" "2026 ns3_2026" "2024 ns3_2024" "2022 ns3_2022"; do set -- $q
  for t in 1 2 3; do nice -n 10 ../../../venv/bin/python -W ignore gapfill.py $1 $2 2 120 > out/log_gap_$2.txt 2>&1; tail -n1 out/log_gap_$2.txt | grep -qi "time limit\|left" || break; done; say "$q: $(tail -n1 out/log_gap_$2.txt)"
done; say "END"
