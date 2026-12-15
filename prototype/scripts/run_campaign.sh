#!/usr/bin/env bash
# Final local campaign: 64 nodes (4 zones x 16, 4 JVMs per zone), 1,600 req/s, 3 seeds.
# Phase 0 is a warm-up (discarded); policy order is rotated per seed; 60 s phases, first 15 s excluded in analysis.
cd "$(dirname "$0")/.."
ORD=("GREEDY PO2 EKKOFLEX EKKO" "EKKOFLEX EKKO GREEDY PO2" "PO2 EKKO EKKOFLEX GREEDY")
for s in 1 2 3; do
  P="PO2:100"
  for tref in 100 1000; do for pol in ${ORD[$((s-1))]}; do P="$P,$pol:$tref"; done; done
  PORT_BASE=$((20000 + 5000 * s)) scripts/run_local.sh 4 16 400 60 "$P" results/local64_s$s $s 4 || echo "seed $s failed"
done
"${PY:-python3}" scripts/analyze.py results/local64_s1 results/local64_s2 results/local64_s3 --skipFirst --warm 15 > results/summary_local64.txt
echo CAMPAIGN_DONE
