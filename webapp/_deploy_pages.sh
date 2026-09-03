#!/bin/bash
# Deploy webapp/dist/ to Cloudflare Pages (free tier).
# One-time auth:  npx --yes wrangler@3 login     (or export CLOUDFLARE_API_TOKEN)
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
PROJECT="${PROJECT:-swiss-landscape-signatures}"

bash _build_dist.sh

if ! npx --yes wrangler@3 whoami >/dev/null 2>&1; then
  echo "Not authenticated with Cloudflare."
  echo "Run once:   npx --yes wrangler@3 login"
  echo "   (or export CLOUDFLARE_API_TOKEN with Pages:Edit permission)"
  exit 2
fi

npx --yes wrangler@3 pages project create "$PROJECT" --production-branch main >/dev/null 2>&1 || true
npx --yes wrangler@3 pages deploy dist --project-name "$PROJECT" --branch main --commit-dirty=true
echo
echo "Deployed. The site lives at https://${PROJECT}.pages.dev"
echo "Predict needs the GPU tunnel: bash _run_predict_tunnel.sh"
