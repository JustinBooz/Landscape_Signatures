#!/usr/bin/env bash
# Biel field: ONE verified sequential driver for a variant: fit -> evaluate -> export -> reproduce, on the certified RTX 4090 bound by UUID,
# through the memory gate, into an explicit output generation (existing generations are never overwritten: choose a new --out or --run).
#   _run_chain_4090_20261014.sh <out_dir> <variant> <run_name> [bounded|production] [extra fit args...]
# bounded   : --max-train-rows 6000 --val-limit 1500 --epochs 4 ; evaluation on 1,500 validation rows with a 3,000-row bank (engineering)
# production: all eligible rows, stop rule v2 (NOT launched by the 2026-10-14 handoff); evaluation on the full frozen validation split, 8,000-row bank
# A rerun with the same arguments resumes the fit exactly from latest.pt; a changed configuration is refused by the binding.
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=${1:?out_dir}; V=${2:?variant}; RUN=${3:?run_name}; MODE=${4:-bounded}; shift 4 2>/dev/null || shift $#
GPU_UUID=${GPU_UUID:-GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310}   # the certified RTX 4090; the 5090 stays with the inspector
export CUDA_VISIBLE_DEVICES=$GPU_UUID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
mkdir -p "$OUT/logs"; LOG=$OUT/logs/chain_${RUN}.log
say(){ echo "[chain $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
run(){ say "start: $*"; "$@" >> "$LOG" 2>&1; rc=$?; say "rc=$rc: $*"; return $rc; }
chain(){
  cd "$R"
  if [ "$MODE" = bounded ]; then FITB="--max-train-rows 6000 --val-limit 1500 --epochs 4"; EVB="--rows 1500 --train-rows 3000"; else FITB=""; EVB="--train-rows 8000"; fi
  # exclusive GPU ownership for the whole chain (a lock per card UUID, shared by every biel_field chain); plus the live busy check
  exec 8>"$R/v2_data/.biel_field_gpu_${GPU_UUID}.lock"; if ! flock -w 7200 8; then say "could not own card $GPU_UUID within 2 h"; return 2; fi
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | /usr/bin/grep -q "$GPU_UUID"; then say "card $GPU_UUID busy (another owner); refusing to share it"; return 2; fi
  run $PY -u scripts/biel_field/biel_field.py fit --out "$OUT" --variant "$V" --run "$RUN" --device cuda --workers 6 --depth 8 --checkpoint-seconds 120 $FITB "$@" || return 1
  run $PY -u scripts/biel_field/biel_field.py evaluate --out "$OUT" --run "$RUN" --device cuda --workers 6 --depth 8 $EVB || return 1
  run $PY -u scripts/biel_field/biel_field.py export --out "$OUT" --run "$RUN" || return 1
  run $PY -u scripts/biel_field/biel_field.py reproduce --out "$OUT" --run "$RUN" || return 1
  say "CHAIN DONE ($MODE, $V, $RUN)"
}
exec bash scripts/one_off/_gated_run.sh 24 biel-field-chain-$RUN bash -c "$(declare -f say run chain); R=$R; PY=$PY; OUT=$OUT; V=$V; RUN=$RUN; MODE=$MODE; LOG=$LOG; GPU_UUID=$GPU_UUID; chain $*"
