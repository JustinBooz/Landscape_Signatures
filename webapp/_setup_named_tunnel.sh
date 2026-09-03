#!/bin/bash
# ONE-TIME: create the named Cloudflare tunnel `slsig-predict` with the stable
# hostname predict.landscape-signatures.com (no more URL rotation on reboots).
# Prereq (browser, one time):  cloudflared tunnel login
#   -> pick the landscape-signatures.com zone; writes ~/.cloudflared/cert.pem
set -euo pipefail
CF=/home/jubooz/bin/cloudflared
GREP=/usr/bin/grep
HOST=predict.landscape-signatures.com

[ -f "$HOME/.cloudflared/cert.pem" ] || {
  echo "Missing ~/.cloudflared/cert.pem — run first:  cloudflared tunnel login"
  echo "(choose the landscape-signatures.com zone in the browser)"
  exit 2
}

$CF tunnel create slsig-predict 2>/dev/null || echo "(tunnel exists — reusing)"
UUID=$($CF tunnel list 2>/dev/null | $GREP -E "slsig-predict" | awk '{print $1}' | head -1)
[ -n "$UUID" ] || { echo "could not resolve tunnel UUID"; exit 1; }

$CF tunnel route dns slsig-predict "$HOST" 2>/dev/null \
  || echo "(DNS route exists — reusing)"

cat > "$HOME/.cloudflared/config.yml" <<EOF
tunnel: $UUID
credentials-file: $HOME/.cloudflared/$UUID.json
ingress:
  - hostname: $HOST
    service: http://127.0.0.1:8766
  - service: http_status:404
EOF

echo "Named tunnel ready: https://$HOST -> 127.0.0.1:8766 (tunnel $UUID)"
echo "Start serving predictions with:  bash _run_predict_tunnel.sh"
