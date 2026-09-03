#!/bin/bash
# Background wrapper for the first (big) Pages deploy.
set -euo pipefail
cd /home/jubooz/landscape_signatures/webapp
exec > deploy_pages.log 2>&1
bash _deploy_pages.sh
echo "PAGES_DEPLOY_DONE rc=0"
