#!/bin/bash
# Build webapp/dist/ for static hosting (Cloudflare Pages): copies the app +
# data payloads, splits any >24 MiB binary into Pages-safe parts (the app's
# fetchMaybeChunked reassembles them), and adds cache headers.
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
rm -rf dist
mkdir -p dist
cp index.html field3d.html app.js style.css dist/
rsync -a --exclude points.bin data/ dist/data/

python3 - <<'EOF'
import json, math, os
SRC = "data/points.bin"
PART = 24 * 1024 * 1024                      # Pages limit is 25 MiB/file
sz = os.path.getsize(SRC)
n = math.ceil(sz / PART)
with open(SRC, "rb") as f:
    for i in range(n):
        with open(f"dist/data/points.bin.part{i}", "wb") as o:
            o.write(f.read(PART))
json.dump({"parts": n, "bytes": sz},
          open("dist/data/points_parts.json", "w"))
print(f"  points.bin ({sz/1e6:.1f} MB) -> {n} parts")
EOF

# Stamp the build id into app.js BEFORE hashing it, so (a) the app.js content
# hash changes every deploy and (b) the fresh app.js appends ?v=<stamp> to every
# data fetch — so a returning browser gets fresh data/*.json + rasters on a
# NORMAL reload (index.html is no-cache → new app.js?v → new BUILD → data miss).
BUILD=$(date +%s)
sed -i "s/__BUILD__/$BUILD/" dist/app.js
echo "  build stamp: $BUILD"

# Content-hash the app assets and reference them versioned: a cached HTML can
# then never pair with a wrong JS/CSS (the 2026-07-09 predict-view breakage was
# exactly a stale cached app.js against fresh HTML).
JH=$(sha1sum dist/app.js | cut -c1-10)
CH=$(sha1sum dist/style.css | cut -c1-10)
sed -i "s|src=\"app.js\"|src=\"app.js?v=$JH\"|; s|href=\"style.css\"|href=\"style.css?v=$CH\"|" dist/index.html
echo "  assets versioned: app.js?v=$JH · style.css?v=$CH"

cat > dist/_headers <<'EOF'
/
  Cache-Control: no-cache
/index.html
  Cache-Control: no-cache
/field3d.html
  Cache-Control: no-cache
/data/remote_config.json
  Cache-Control: no-cache
/data/*.json
  Cache-Control: no-cache
/data/*.txt
  Cache-Control: no-cache
/data/*
  Cache-Control: public, max-age=86400
/*.js
  Cache-Control: public, max-age=604800
/*.css
  Cache-Control: public, max-age=604800
EOF

# named-tunnel deployments carry the stable Predict URL in every build
if [ -f "$HOME/.cloudflared/config.yml" ] && /usr/bin/grep -q "predict.landscape-signatures.com" "$HOME/.cloudflared/config.yml"; then
  printf '{"api": "https://predict.landscape-signatures.com"}\n' > dist/data/remote_config.json
  echo "  remote_config.json -> https://predict.landscape-signatures.com (named tunnel)"
fi

big=$(find dist -type f -size +25M | wc -l)
[ "$big" -eq 0 ] || { echo "ERROR: $big files still exceed 25 MiB:"; find dist -type f -size +25M; exit 1; }
echo "dist ready: $(du -sh dist | cut -f1), $(find dist -type f | wc -l) files, 0 oversize"
