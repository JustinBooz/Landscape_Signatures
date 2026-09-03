#!/bin/bash
# Make the deployed site's Predict view work: starts the local inference server
# (GPU: DINOv3-7B + the model of record) if needed, then the Cloudflare tunnel.
#
# NAMED mode (preferred; after one-time _setup_named_tunnel.sh): stable
#   https://predict.landscape-signatures.com — nothing to republish, ever.
# QUICK mode (fallback, no domain): ephemeral trycloudflare.com URL, published
#   into the deployed data/remote_config.json (re-run after each reboot).
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
PROJECT="${PROJECT:-swiss-landscape-signatures}"
GREP=/usr/bin/grep
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
CF=/home/jubooz/bin/cloudflared
TLOG=/home/jubooz/landscape_signatures/webapp/predict_tunnel.log
# Pin the inference server to the headless RTX 4090 by UUID. CUDA's device order is
# NOT nvidia-smi's order, so a numeric CUDA_VISIBLE_DEVICES index is unreliable (index
# 1 loaded onto the 5090 display GPU here and OOM'd against a running job). The UUID is
# unambiguous and leaves the 5090 free for v2. Override with PREDICT_GPU_UUID=... ,
# or PREDICT_GPU_UUID= (empty) to let torch pick the default device.
GPU_UUID="${PREDICT_GPU_UUID-GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310}"

# 1. inference server (first start loads ~14 GB of DINOv3-7B — takes minutes)
if ! curl -s -m 3 -o /dev/null "http://127.0.0.1:8766/health"; then
  echo "[predict-tunnel] starting inference server (GPU)"
  systemctl --user reset-failed slsig-infer.service 2>/dev/null || true
  systemd-run --user --unit=slsig-infer -p ManagedOOMPreference=avoid \
    bash -c "${GPU_UUID:+export CUDA_VISIBLE_DEVICES=$GPU_UUID; }cd /home/jubooz/landscape_signatures/webapp && exec $PY inference_server.py --host 127.0.0.1 --port 8766 > inference_server.log 2>&1" \
    2>/dev/null || echo "[predict-tunnel] (unit exists — assuming it is starting)"
  for i in $(seq 1 60); do
    curl -s -m 3 -o /dev/null "http://127.0.0.1:8766/health" && break
    sleep 5
  done
  curl -s -m 3 -o /dev/null "http://127.0.0.1:8766/health" \
    || { echo "[predict-tunnel] inference server did not come up — see inference_server.log"; exit 1; }
fi
echo "[predict-tunnel] inference server healthy"

# 2. tunnel
systemctl --user stop slsig-tunnel.service 2>/dev/null || true
systemctl --user reset-failed slsig-tunnel.service 2>/dev/null || true
rm -f "$TLOG"
if [ -f "$HOME/.cloudflared/config.yml" ] && $GREP -q "predict.landscape-signatures.com" "$HOME/.cloudflared/config.yml"; then
  # ---- NAMED mode: stable hostname, nothing to publish -------------------- #
  systemd-run --user --unit=slsig-tunnel \
    bash -c "exec $CF tunnel run slsig-predict > $TLOG 2>&1"
  URL="https://predict.landscape-signatures.com"
  sleep 5
  echo "[predict-tunnel] named tunnel up: $URL"
else
  # ---- QUICK mode: ephemeral URL, publish it to the deployed site --------- #
  systemd-run --user --unit=slsig-tunnel \
    bash -c "exec $CF tunnel --url http://127.0.0.1:8766 > $TLOG 2>&1"
  URL=""
  for i in $(seq 1 30); do
    URL=$($GREP -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$TLOG" 2>/dev/null | head -1 || true)
    [ -n "$URL" ] && break
    sleep 2
  done
  [ -n "$URL" ] || { echo "[predict-tunnel] no tunnel URL — see $TLOG"; exit 1; }
  echo "[predict-tunnel] quick tunnel: $URL"
fi

# 3. ensure the deployed config points at the tunnel
mkdir -p dist/data
NEW=$(printf '{"api": "%s"}' "$URL")
CUR=$(cat dist/data/remote_config.json 2>/dev/null || echo "")
if [ "$NEW" != "$CUR" ]; then
  printf '%s\n' "$NEW" > dist/data/remote_config.json
  if npx --yes wrangler@3 whoami >/dev/null 2>&1; then
    npx --yes wrangler@3 pages deploy dist --project-name "$PROJECT" --branch main --commit-dirty=true
    echo "[predict-tunnel] published $URL to the deployed site"
  else
    echo "[predict-tunnel] wrangler not authenticated — open the site with ?api=$URL"
  fi
else
  echo "[predict-tunnel] deployed config already points at $URL — nothing to publish"
fi
