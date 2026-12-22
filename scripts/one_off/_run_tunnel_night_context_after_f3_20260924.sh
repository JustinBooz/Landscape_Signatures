#!/usr/bin/env bash
set -euo pipefail
R=/home/jubooz/landscape_signatures
cd "$R"
for unit in iso-geom-iso-after-f3-20260924.service f3-landscape-recovery-20260924.service f3-landscape-consumers-recovery-20260924.service; do
  while :; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    case "$state" in active|activating|deactivating) sleep 30;; *) break;; esac
  done
  result=$(systemctl --user show "$unit" -p Result --value)
  if [[ "$result" != success ]]; then
    echo "Dependency $unit ended with $result" >&2
    exit 1
  fi
done
bash scripts/one_off/_gated_run.sh 32 tunnel-night-context \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/one_off/tunnel_night_corpus_context_index.py
