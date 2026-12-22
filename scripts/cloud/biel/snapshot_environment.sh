#!/usr/bin/env bash
# Archive actual installed bytes at their original prefix. conda-pack is not
# usable here: pip replaced conda-owned torch files. Do not modify the live env.
set -euo pipefail
prep=${1:?preparation directory required}
prefix=/home/jubooz/anaconda3/envs/baukultur_vpr
mkdir -p "$prep/runtime"
if [[ -e "$prep/runtime/environment.tar.gz" ]]; then
  echo 'Existing runtime snapshot preserved; choose a new output directory to rebuild.'
  exit 0
fi
tar --exclude='*/__pycache__' -czf "$prep/runtime/environment.tar.gz.tmp" -C "$prefix" .
mv "$prep/runtime/environment.tar.gz.tmp" "$prep/runtime/environment.tar.gz"
(cd "$prep/runtime" && sha256sum environment.tar.gz > environment.sha256)
cp "$(dirname "$0")/Dockerfile" "$prep/runtime/Dockerfile"
echo 'Same-prefix conda runtime archived. Container build and GPU certification remain pending.'
"$prefix/bin/python" "$(dirname "$0")/inventory_expansion.py" "$prep"
