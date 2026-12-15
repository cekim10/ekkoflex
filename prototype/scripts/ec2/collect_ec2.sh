#!/usr/bin/env bash
# usage: collect_ec2.sh <hostsFile> <runName>   -> results/<runName>/
set -euo pipefail
HOSTS=$1; RUN=$2
USER=${SSH_USER:-ec2-user}; KEYOPT=${SSH_KEY:+-i $SSH_KEY}; RD=${REMOTE_DIR:-ekko}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/results/$RUN"
for ip in $(grep -v '^#' "$HOSTS" | awk 'NF{print $1}'); do
  rsync -az -e "ssh -o StrictHostKeyChecking=no $KEYOPT" "$USER@$ip:$RD/out/$RUN/" "$ROOT/results/$RUN/" &
done; wait
python3 "$ROOT/scripts/analyze.py" "$ROOT/results/$RUN"
