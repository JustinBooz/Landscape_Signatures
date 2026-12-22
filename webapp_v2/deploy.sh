#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-preview}" in
  preview) branch=v2-preview ;;
  production) branch=main ;;
  *) echo 'Usage: bash webapp_v2/deploy.sh [preview|production]' >&2; exit 2 ;;
esac
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python webapp_v2/build.py
npx --yes wrangler@3 pages deploy v2_data/cloudflare_main_v2_20261008 \
  --project-name swiss-landscape-signatures --branch "$branch" --commit-dirty=true
