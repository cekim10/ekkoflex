#!/usr/bin/env bash
# Run the EkkoFlex prototype on EC2 instances listed in a hosts file (private_ip zone), one JVM per instance.
# usage: run_ec2.sh <hostsFile> <nodesPerHost> <ratePerHost> <phaseSec> <phases> <runName> [seed]
# env: SSH_USER (default ec2-user), SSH_KEY, REMOTE_DIR (default ~/ekko), INTRA_MS, INTER_MS
#   If instances of different zones are in different regions, set INTRA_MS=0 INTER_MS=0 to use real link latency.
set -euo pipefail
HOSTS=$1; N=$2; RATE=$3; PSEC=$4; PHASES=$5; RUN=$6; SEED=${7:-1}
USER=${SSH_USER:-ec2-user}; KEYOPT=${SSH_KEY:+-i $SSH_KEY}; RD=${REMOTE_DIR:-ekko}
INTRA=${INTRA_MS:-5}; INTER=${INTER_MS:-50}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LINES=(); while IFS= read -r l; do LINES+=("$l"); done < <(grep -v "^#" "$HOSTS" | grep -v "^[[:space:]]*$")
BOOT=$(echo "${LINES[0]}" | awk '{print $1}')
NH=${#LINES[@]}
JOIN=$((60 + NH * N / 2))
SSH="ssh -o StrictHostKeyChecking=no $KEYOPT"
# ship code and zone map
for l in "${LINES[@]}"; do
  ip=$(echo $l | awk '{print $1}')
  rsync -az -e "$SSH" "$ROOT/build" "$ROOT/lib" "$USER@$ip:$RD/" &
done; wait
grep -v '^#' "$HOSTS" | grep -v '^\s*$' > /tmp/zonemap.txt
for l in "${LINES[@]}"; do ip=$(echo $l | awk '{print $1}'); scp -q -o StrictHostKeyChecking=no $KEYOPT /tmp/zonemap.txt "$USER@$ip:$RD/zonemap.txt" & done; wait
START=$(( $(date +%s) * 1000 + JOIN * 1000 ))
echo "startAt=$START join=${JOIN}s hosts=$NH nodes=$((NH * N))"
i=0
for l in "${LINES[@]}"; do
  ip=$(echo $l | awk '{print $1}'); z=$(echo $l | awk '{print $2}')
  $SSH "$USER@$ip" "cd $RD && mkdir -p out/$RUN && nohup java -Xmx2g -cp 'build:lib/*' \
    rice.pastry.testing.ekko.EkkoFlexProto --bindIp $ip --zone $z --port 20000 --nodes $N --rate $RATE \
    --bootstrapIp $BOOT --bootstrapPort 20000 --zoneMap zonemap.txt --intraMs $INTRA --interMs $INTER \
    --phaseSec $PSEC --phases $PHASES --seed $SEED --startAt $START --out out/$RUN > out/$RUN/log_$ip.txt 2>&1 &"
  [ $i -eq 0 ] && sleep 5
  i=$((i + 1))
done
echo "launched; collect with: collect_ec2.sh $HOSTS $RUN"
