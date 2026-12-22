#!/usr/bin/env bash
# Sequential helpers for the remaining 1,024-direction shards (ids under the 27-range partition), one at a
# time through the memory gate so at most three scoring processes run (worker 0, helper 8, this one).
set -uo pipefail
cd /home/jubooz/landscape_signatures
exec >> v2_data/logs/token_scores_1024_helper.log 2>&1
for id in "$@"; do
  /usr/bin/bash scripts/one_off/_run_token_scores_1024_helper.sh "$id" || echo "helper $id FAILED rc=$? $(date -Is)"
done
echo "sequential helpers done $(date -Is)"
