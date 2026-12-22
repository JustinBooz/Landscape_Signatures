#!/usr/bin/env bash
# Explicitly invoked only after a destination has been chosen. No deletion flags.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: transfer.sh LOCAL_PREPARATION_DIR SSH_ALIAS:/absolute/cloud/biel' >&2
  exit 2
fi
prep=$1
remote=$2
[[ -f "$prep/payload/manifest.json" ]]
# -L is essential: large immutable data is staged by symlink to avoid local copies.
# Partial files survive interruption. SSH host authentication stays enabled.
rsync -aL --protect-args --partial --append-verify --info=progress2 \
  --exclude=verified_local.json --exclude=__pycache__/ \
  "$prep/payload/" "$remote/"
echo 'Transfer finished. Run tools/verify.py on the destination before training.'
