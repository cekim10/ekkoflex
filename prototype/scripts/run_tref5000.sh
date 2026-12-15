#!/usr/bin/env bash
# Long refresh period: T_ref = 5000 ms at 1,600 req/s (Greedy, Po2-Hop, EkkoFlex), seeds given as arguments.
cd "$(dirname "$0")/.."
ORD=("GREEDY PO2 EKKOFLEX" "EKKOFLEX GREEDY PO2" "PO2 EKKOFLEX GREEDY")
for s in "$@"; do
  P="PO2:5000"; for pol in ${ORD[$((s-1))]}; do P="$P,$pol:5000"; done
  echo "seed $s phases $P"
  PORT_BASE=$((40000 + 3000 * (s - 1))) scripts/run_local.sh 4 16 400 60 "$P" results/tref5000_s$s $s 4 || echo "seed $s failed"
done
echo CAMPAIGN_DONE
