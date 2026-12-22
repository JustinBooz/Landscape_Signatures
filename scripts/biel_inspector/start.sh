#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
if systemctl --user is-active --quiet biel-inspector.service; then
  echo 'Biel inspector is running: http://127.0.0.1:8874/'
  exit 0
fi
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/biel_inspector/prepare_runtime.py
systemctl --user reset-failed biel-inspector.service 2>/dev/null || true
systemd-run --user --collect --unit=biel-inspector \
  --property=WorkingDirectory=/home/jubooz/landscape_signatures \
  --property=Restart=on-failure --property=KillMode=control-group \
  --property=TimeoutStopSec=120 --setenv=PYTHONDONTWRITEBYTECODE=1 \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/biel_inspector/server.py
echo 'Biel inspector: http://127.0.0.1:8874/'
