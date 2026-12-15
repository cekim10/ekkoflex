#!/usr/bin/env bash
# Follow-up: (A) long refresh period T_ref = 5000 ms at 1,600 req/s; (B) higher load 2,400 req/s at T_ref = 100 / 1000 ms.
# Ekko is omitted (it is unaffected by T_ref and collapses at both loads). Phase 0 is a warm-up; order rotated per seed.
cd "$(dirname "$0")/.."
ORD=("GREEDY PO2 EKKOFLEX" "EKKOFLEX GREEDY PO2" "PO2 EKKOFLEX GREEDY")
for s in 1 2 3; do
  O=${ORD[$((s-1))]}
  P="PO2:5000"; for pol in $O; do P="$P,$pol:5000"; done
  echo "seed $s A phases $P"
  PORT_BASE=$((10000 + 5000 * (s - 1))) scripts/run_local.sh 4 16 400 60 "$P" results/tref5000_s$s $s 4 || echo "seed $s A failed"
  P="PO2:100"; for tref in 100 1000; do for pol in $O; do P="$P,$pol:$tref"; done; done
  echo "seed $s B phases $P"
  PORT_BASE=$((25000 + 5000 * (s - 1))) scripts/run_local.sh 4 16 600 60 "$P" results/load2400_s$s $s 4 || echo "seed $s B failed"
done
echo CAMPAIGN_DONE
