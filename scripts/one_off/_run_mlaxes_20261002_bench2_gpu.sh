#!/usr/bin/env bash
# GPU part of the "bench2" segment (17:00 rerun after model.py changed at 16:28; host threads 2, cores fenced by the caller); runs ONLY inside _gpu_slot.sh (which set CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES and
# MLAXES_CARD). Order: smoke generation on the card -> known-answer check on the card -> moments accumulation (GPU pair
# scatter) -> benchmark. Each stage
# enters the RAM gate, writes <out>/rc/<stage>.rc and must verify before the next starts.
set -u
R=/home/jubooz/landscape_signatures; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
GEN=${GEN:-mlaxes_20261002}
[ -n "${MLAXES_CARD:-}" ] && [ "${CUDA_VISIBLE_DEVICES:-}" = "$MLAXES_CARD" ] && [ "${CUDA_DEVICE_ORDER:-}" = PCI_BUS_ID ] || { echo "run only through _gpu_slot.sh"; exit 64; }
OUT=$(cd $R/graph_pipeline && CUDA_VISIBLE_DEVICES="" $PY -c "from explanatory_axes.multilevel import config as C; print(C.generation('$GEN').out)")
LOG=$R/v2_data/logs/${GEN}_bench.log; RC=$OUT/rc
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
say(){ echo "[bench-gpu $GEN card$MLAXES_CARD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
gpu_stage(){ # rcname gate_GB cli-args...
  local name=$1 need=$2; shift 2; local rcf=$RC/$name.rc
  if [ -f "$rcf" ] && [ "$(cat "$rcf")" = 0 ] && ( cd $R/graph_pipeline && $PY -m explanatory_axes.multilevel.cli verify "$name" --gen "$GEN" >> "$LOG" 2>&1 ); then
    say "$name: verified receipt present, skipped"; return 0; fi
  rm -f "$rcf"; say "$name: queued (gate ${need} GB) on card $MLAXES_CARD"
  ( cd $R/graph_pipeline && /usr/bin/time -f "$name peak RSS %M KB, %e s" -a -o "$LOG" bash $R/scripts/one_off/_gated_run.sh "$need" "mlaxes-$GEN-$name" \
      $PY -u -m explanatory_axes.multilevel.cli "$@" --gen "$GEN" --device cuda --card "$MLAXES_CARD" >> "$LOG" 2>&1 )
  local rc=$?; echo $rc > "$rcf"; say "$name rc=$rc"; [ $rc = 0 ] || return $rc
  if [ "$name" != check ]; then
    ( cd $R/graph_pipeline && $PY -m explanatory_axes.multilevel.cli verify "$name" --gen "$GEN" >> "$LOG" 2>&1 ) || { say "$name: verify FAILED"; echo 9 > "$rcf"; return 9; }
  fi
  say "$name: done"
}
smoke_card(){ # contract "Verification": the smoke generation on the target card as the first step of a GPU segment.
  # Own directory (mlaxes_smoke_card); CPU stages rebuilt there, then check / moments / benchmark on this card with a
  # checkpoint after every unit (exercises the checkpoint path); every receipt verified. A few minutes, < 4 GB RAM.
  local G=mlaxes_smoke_card
  say "on-card smoke ($G) starts"
  ( cd $R/graph_pipeline || exit 1
    c(){ $PY -u -m explanatory_axes.multilevel.cli "$@" --gen $G --threads 4; }
    cpu(){ CUDA_VISIBLE_DEVICES="" c "$@"; }
    cpu inventory --rebuild && cpu partitions --rebuild && cpu subsets --rebuild && \
    c check --device cuda --card "$MLAXES_CARD" && \
    MLAXES_CHECKPOINT_EVERY_S=0 c moments --part accumulate --device cuda --card "$MLAXES_CARD" --rebuild && \
    cpu moments --part spectra --rebuild && \
    c benchmark --device cuda --card "$MLAXES_CARD" --rebuild && \
    for s in inventory partitions subsets moments.accumulate moments.spectra benchmark; do cpu verify $s || exit 9; done
  ) >> "$LOG" 2>&1
  local rc=$?; echo $rc > "$RC/smoke_card.rc"; say "on-card smoke rc=$rc"; return $rc
}
nvidia-smi -i "$MLAXES_CARD" --query-gpu=name,memory.used,memory.total --format=csv,noheader | while read -r l; do say "card: $l"; done
smoke_card && \
gpu_stage check "${GATE_CHECK:-8}" check --rebuild && \
gpu_stage moments.accumulate "${GATE_ACCUMULATE:-24}" moments --part accumulate && \
gpu_stage benchmark "${GATE_BENCHMARK:-24}" benchmark --threads 2
rc=$?; say "GPU PART DONE rc=$rc"; exit $rc
