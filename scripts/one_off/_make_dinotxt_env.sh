#!/usr/bin/bash
# Build an ISOLATED conda env for the dino.txt bridge pilot. The campaign env
# (baukultur_vpr) is the certified instrument and is never touched by pilot
# dependencies (user rule 2026-08-28). RAM-gated so the solve/build cannot
# squeeze running lanes.
set -u
CONDA=/home/jubooz/anaconda3/bin/conda
LOG=/home/jubooz/landscape_signatures/v2_data/logs/dinotxt_env.log
say() { echo "[dinotxt-env $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for 2x avail>=25G ==="
ok=0
while [ $ok -lt 2 ]; do
  a=$(free -g | awk '/^Mem:/{print $7}')
  if [ "$a" -ge 25 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 120
done
say "creating env dinotxt (python 3.11)"
$CONDA create -y -n dinotxt python=3.11 >> "$LOG" 2>&1 || { say "create FAILED"; exit 1; }
P=/home/jubooz/anaconda3/envs/dinotxt/bin/pip
say "installing torch cu128 + deps"
$P install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> "$LOG" 2>&1
$P install -q ftfy regex wcwidth pillow numpy pandas pyarrow huggingface_hub >> "$LOG" 2>&1
say "verify"
/home/jubooz/anaconda3/envs/dinotxt/bin/python - >> "$LOG" 2>&1 <<'PYEOF'
import torch, ftfy, regex, numpy, pandas
print("dinotxt env OK: torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "| numpy", numpy.__version__)
PYEOF
say "=== done rc=$? ==="
