#!/usr/bin/env bash
# Local multi-JVM run of the EkkoFlex prototype on real sockets (loopback).
# usage: run_local.sh <zones> <nodesPerZone> <ratePerZone> <phaseSec> <phases> <outDir> [seed] [jvmsPerZone]
#   phases: comma list of POLICY:TREF_MS, e.g. EKKO:100,GREEDY:100,PO2:100,EKKOFLEX:100
# Each JVM has its own FreePastry selector thread; several JVMs per zone keep the transport from being the bottleneck.
# JVMs join one after another; the load starts 10 s after every node is ready.
set -uo pipefail
Z=$1; N=$2; RATE=$3; PSEC=$4; PHASES=$5; OUT=$6; SEED=${7:-1}; J=${8:-4}
NJ=$((N / J)); BASE=${PORT_BASE:-$((20000 + 5000 * ((SEED - 1) % 5)))}; RJ=$(echo "$RATE / $J" | bc -l)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CP="$ROOT/build:$ROOT/lib/*"
rm -rf "$OUT"; mkdir -p "$OUT"
JOPTS="-Xmx512m -XX:+UseParallelGC"
PIDS=(); EXTRA=""
cleanup() { for p in ${PIDS[@]+"${PIDS[@]}"}; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT
for z in $(seq 0 $((Z - 1))); do
  for j in $(seq 0 $((J - 1))); do
    joined=0
    for try in 0 1 2; do
      # a JVM that fails to join is killed and restarted on a fresh port range
      port=$((BASE + 1000 * z + 100 * j + 25 * try)); log="$OUT/log_zone${z}_$j.txt"
      java $JOPTS -cp "$CP" rice.pastry.testing.ekko.EkkoFlexProto --zone "$z" --basePort "$BASE" --bootstrapPort "$BASE" --port "$port" --nodes "$NJ" --rate "$RJ" \
        --phaseSec "$PSEC" --phases "$PHASES" --out "$OUT" --seed "$SEED" --startFile "$OUT/START" \
        --extraBootstraps "$EXTRA" > "$log" 2>&1 &
      LAST=$!
      t=0
      until grep -q "zone_ready" "$log" 2>/dev/null; do
        if ! kill -0 "$LAST" 2>/dev/null || [ $t -ge 240 ]; then break; fi
        sleep 1; t=$((t + 1))
      done
      if grep -q "zone_ready" "$log" 2>/dev/null; then joined=1; PIDS+=($LAST); break; fi
      kill "$LAST" 2>/dev/null; rm -f "$OUT/zone${z}_127.0.0.1_$port.csv" "$OUT"/overhead_zone${z}_127.0.0.1_$port.csv
      echo "zone $z jvm $j join attempt $try failed; restarting"
    done
    if [ $joined -eq 0 ]; then echo "zone $z jvm $j failed to join"; exit 1; fi
    EXTRA="127.0.0.1:$port${EXTRA:+,$EXTRA}"
  done
  echo "zone $z ready"
done
echo $(( $(date +%s) * 1000 + 10000 )) > "$OUT/START"
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
PIDS=()
[ $rc -eq 0 ] && echo "all JVMs finished" || echo "a JVM exited with an error"
exit $rc
