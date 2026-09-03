#!/bin/bash
# V-JEPA 2.1 third-backbone chain + cross-model geometry test (2026-06-05).
# GATE-AWARE (forks A+B): self-sequences on the other lanes instead of waiting for
# global idle. Detached (setsid) so a session teardown can't kill it.
#
#   SELF-GATE: wait for the pca1024 lane to fully finish (so GATE 1's corrected
#              s07e isn't clobbered by that lane's closing SCRAMBLED s07e).
#   GATE 1 [CPU, niced, BACKGROUND]  corrected s07e x2 (alignment ON) + full s07l
#          7b<->vith geometry. Runs CONCURRENT with the heavy chain (different
#          output files) — the authoritative cross-backbone results land fast,
#          NOT parked behind the synthetic battery. (fork A)
#   GATE 2 [GPU, foreground]         V-JEPA smoke -> delete 30GB original ->
#          extraction (drive-swap on webhook). Runs CONCURRENT with the heavy
#          chain (GPU lane vs its CPU lane, no contention). (fork B)
#   --- barrier: GATE 1 joined AND heavy-validation marker present ---
#   GATE 3 [GPU+CPU]   full native1664 pipeline (env-routed) — gated on the heavy
#          chain finishing so the validation steps don't contend on CPU.
#   GATE 4 [CPU]       geometry vjepa2<->{7b,vith}; s07e/s07f over 3 variants; verdict.
set -uo pipefail
REPO=/home/jubooz/landscape_signatures
PIPE=$REPO/graph_pipeline
cd "$PIPE" || exit 1
export PYTHONUNBUFFERED=1
source "$REPO/.env" 2>/dev/null                 # WEBHOOK_URL
CONDA=/home/jubooz/anaconda3/condabin/conda
MAIN=vjepa2_chain.log
ALIGN="$PIPE/outputs/cross_variant_alignment.parquet"

# --- extraction throughput config (benchmarked 2026-06-05, bench_report.json) ---
# COMPUTE-bound at 74.6 img/s compiled (eager 57; flat across batch 64-256 imgs).
# Decode = 436 img/s @12 workers -> 8 workers (~290) still feed the GPU 4x over
# while returning 4 cores to the concurrent heavy-validation chain.
export VJEPA_BATCH="${VJEPA_BATCH:-48}"          # pairs (96 imgs, 10.5GB, 74.3 img/s)
export VJEPA_WORKERS="${VJEPA_WORKERS:-8}"
export VJEPA_COMPILE="${VJEPA_COMPILE:-1}"
export VJEPA_COMPILE_MODE="${VJEPA_COMPILE_MODE:-reduce-overhead}"

mark(){ echo "[$(date '+%F %T')] $*" | tee -a "$MAIN"; }
post(){ [ -n "${WEBHOOK_URL:-}" ] || return 0; local p
  p=$(python3 -c 'import json,sys;print(json.dumps({"text":sys.argv[1]}))' "$1")
  curl -s -m 12 -X POST -H 'Content-type: application/json' -d "$p" "$WEBHOOK_URL" >/dev/null 2>&1; }
run(){ local name="$1" lf="$2"; shift 2; mark "START $name -> $lf"
  "$@" >"$lf" 2>&1; local rc=$?; mark "END $name rc=$rc"
  [ $rc -ne 0 ] && echo "$name rc=$rc ($lf)" >> vjepa2_chain_failures.txt
  return $rc; }
df_free_gb(){ df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
guard_disk(){ local need="$1" have; have=$(df_free_gb)
  if [ "$have" -lt "$need" ]; then mark "DISK GUARD: ${have}GB < ${need}GB — $2"; return 1; fi; }
gpu_busy(){ nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -qi python; }
gpu_wait(){ local w=0 max="${1:-21600}"
  while gpu_busy && [ "$w" -lt "$max" ]; do sleep 60; w=$((w+60)); done
  if gpu_busy; then mark "GPU still busy after ${max}s — proceeding (jobs may queue)"; fi; }
pca1024_done(){ grep -q "pca1024 ALL DONE" phase1_vith_pca.log 2>/dev/null || ! pgrep -f "_run_pca1024_vith\.sh" >/dev/null 2>&1; }
heavy_done(){ [ -f HEAVY_VALIDATION_DONE.marker ]; }

mark "================= V-JEPA2 GATE-AWARE CHAIN START (PID $$) ================="
post ":rocket: V-JEPA 2.1 chain started (forks A+B): corrected cross-backbone results land first; V-JEPA extraction runs on the free GPU alongside the heavy chain."
: > vjepa2_chain_failures.txt   # current-run failure ledger (run() appends)

# ── SELF-GATE: pca1024 lane must finish (its scrambled s07e writes last) ──────
w=0; until pca1024_done; do sleep 60; w=$((w+60)); [ $((w%600)) -eq 0 ] && mark "…waiting on pca1024 lane (${w}s)"; done
mark "pca1024 lane complete — safe to write corrected s07e + clean its artifacts"

# ── P1 ─ post-lane cleanup: vith pca1024 set (APPROVED) ──────────────────────
before=$(df_free_gb)
rm -f outputs_vith16plus/pca_1024.mmap outputs_vith16plus/pca_1024_shape.json \
      outputs_vith16plus/neighbors_k*_pca1024.npy outputs_vith16plus/distances_k*_pca1024.npy \
      outputs_vith16plus/graph_*_k*_pca1024.npz 2>/dev/null
mark "P1 cleanup: vith pca1024 set removed (freed ~$(( $(df_free_gb) - before ))GB; now $(df_free_gb)GB)"

# ── row map (built already by the manual run; rebuild only if missing) ───────
[ -f "$ALIGN" ] || run "rowmap" "vjepa2_rowmap.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python "$REPO/scripts/one_off/build_cross_variant_rowmap.py"

# ═══════════════ GATE 1 (fork A): corrected s07e + full s07l — BACKGROUND, niced ═══════════════
(
  g1(){ local n="$1" lf="$2"; shift 2; mark "[G1] START $n"; nice -n10 ionice -c2 -n6 "$@" >"$lf" 2>&1; mark "[G1] END $n rc=$?"; }
  # quiesce: never race ANOTHER s07e writer (e.g. an orphaned refresh from the
  # pca1024 lane, or a leftover corrected run) — last-writer-wins on the parquet.
  while pgrep -f "python -m s07e_cross_method_consensus" >/dev/null 2>&1; do
    mark "[G1] waiting for a running s07e to finish (no concurrent writers)"; sleep 60
  done
  # corrected cross-backbone consensus (alignment ON) — supersedes the lane's scrambled write.
  # Skip-guarded (2026-06-06): outputs are already corrected on disk — a chain
  # relaunch must not redo hours of s07e/s07l (s07e/s07l have no internal checkpoints).
  if [ -f outputs_vith16plus/cross_method_consensus.parquet ]; then mark "[G1] skip s07e_vith (exists)"; else
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=vith16plus REDUCTION_TAG=native1280 \
    g1 s07e_vith vjepa2_s07e_vith.log $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus
  fi
  if [ -f outputs/cross_method_consensus.parquet ]; then mark "[G1] skip s07e_7b (exists)"; else
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    g1 s07e_7b vjepa2_s07e_7b.log $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus
  fi
  # within-model DR ceilings + the FULL 7b<->vith geometry test (with kNN overlap)
  if [ -s outputs/geometry_concordance_native4096_vs_pca512.json ]; then mark "[G1] skip s07l_ceil_7b (exists)"; else
  LANDSCAPE_VARIANT=7b g1 s07l_ceil_7b vjepa2_s07l_ceiling_7b.log \
    $CONDA run --no-capture-output -n baukultur_vpr python s07l_geometry_concordance.py \
    --variant-a 7b --tag-a native4096 --variant-b 7b --tag-b pca512
  fi
  if [ -s outputs_vith16plus/geometry_concordance_native1280_vs_pca512.json ]; then mark "[G1] skip s07l_ceil_vith (exists)"; else
  LANDSCAPE_VARIANT=vith16plus g1 s07l_ceil_vith vjepa2_s07l_ceiling_vith.log \
    $CONDA run --no-capture-output -n baukultur_vpr python s07l_geometry_concordance.py \
    --variant-a vith16plus --tag-a native1280 --variant-b vith16plus --tag-b pca512
  fi
  if [ -s outputs/geometry_concordance_7b-native4096_vs_vith16plus-native1280.json ]; then mark "[G1] skip s07l_7b_vith (exists)"; else
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=7b g1 s07l_7b_vith vjepa2_s07l_7b_vs_vith.log \
    $CONDA run --no-capture-output -n baukultur_vpr python s07l_geometry_concordance.py \
    --variant-a 7b --tag-a native4096 --variant-b vith16plus --tag-b native1280 --alignment "$ALIGN"
  fi
  GJ=outputs/geometry_concordance_7b-native4096_vs_vith16plus-native1280.json
  [ -f "$GJ" ] && post ":triangular_ruler: $(python3 -c "import json;r=json.load(open('$GJ'));p=r.get('partition',{});print(f\"FULL geometry 7b<->vith: CKA(deb)={r['cka_linear_debiased']:.3f} kNN-J@100(twin-free)={r.get('knn_jaccard_mean_twinfree',float('nan')):.3f} | partition AMI corrected={p.get('ami_corrected',float('nan')):.3f} vs scrambled {p.get('ami_legacy_scrambled',float('nan')):.3f}\")" 2>/dev/null)"
  post ":bar_chart: GATE 1 done — corrected cross-backbone consensus + full geometry test written (authoritative)."
) > vjepa2_gate1.log 2>&1 &
G1=$!
mark "GATE 1 (corrected s07e + full s07l) launched in background (pid $G1)"

# ═══════════════ GATE 2 (fork B): V-JEPA smoke + extraction — GPU, foreground ═══════════════
EX="$CONDA run --no-capture-output -n baukultur_vpr python $REPO/scripts/archive_ingestion/extract_vjepa2_embeddings.py"
SMOKE="$REPO/training_data_vjepa2/smoke_report.json"
if [ -f "$SMOKE" ]; then mark "smoke skip (report exists)"
elif [ "$(ls "$REPO"/training_data_vjepa2/*.pt 2>/dev/null | wc -l)" -ge 4989 ]; then
  # Smoke pre-validates EXTRACTION; with all 4989 shards extracted (and already
  # consumed by s01/s02) a re-run only burns VRAM and pollutes the failure ledger.
  mark "smoke skip (extraction already complete — smoke is moot)"
else
gpu_wait
run "vjepa2_smoke" "vjepa2_smoke.log" $EX --smoke 2000
fi
if [ -f "$SMOKE" ]; then
  post ":microscope: V-JEPA smoke: $(python3 -c "import json;r=json.load(open('$SMOKE'));print(f\"native vs 18-frame cos={r['cosine_native_vs_18frame_mean']:.3f} kNN10-overlap={r['knn10_overlap_jaccard']:.3f} | native {r['img_per_s_native']:.0f} img/s\")")"
  [ -f "$REPO/models/weights/vjepa2_1_vitG_384_encoder.pt" ] && rm -f "$HOME/Downloads/vjepa2_1_vitG_384.pt" && \
    mark "P5: deleted 30GB Downloads original (slim verified + smoke passed); free now $(df_free_gb)GB"
else
  mark "smoke produced no report — NOT deleting original; inspect vjepa2_smoke.log"
  post ":warning: V-JEPA smoke failed — original kept. Attempting extraction anyway."
fi

guard_disk 80 "need ~74GB for native1664 .pt" || { post ":x: Low disk before V-JEPA extraction — pausing chain."; exit 1; }
done_count(){ ls "$REPO"/training_data_vjepa2/*.pt 2>/dev/null | wc -l; }
SWAPS=0
while :; do
  gpu_wait
  PREV=$(done_count)
  run "vjepa2_extract_pass" "vjepa2_extract.log" $EX
  NOW=$(done_count)
  STATUS=$($EX --list-missing 2>/dev/null | tail -1)
  if [ -z "$STATUS" ]; then
    mark "extraction status EMPTY — the extractor itself is failing (see vjepa2_extract.log)"
    post ":x: V-JEPA extractor is erroring (no status output) — chain paused; inspect vjepa2_extract.log."
    exit 1
  fi
  mark "extraction status: $STATUS (made $((NOW-PREV)) new .pt this pass)"
  NMISS=$(echo "$STATUS" | sed -n 's/.*missing=\([0-9]*\).*/\1/p')
  NMM=$(echo "$STATUS" | sed -n 's/.*of-missing-mounted=\([0-9]*\).*/\1/p')
  [ "${NMISS:-1}" = "0" ] && { mark "extraction COMPLETE (all stems)"; break; }
  if [ "${NMM:-0}" != "0" ]; then
    if [ "$NOW" -le "$PREV" ]; then
      mark "NO PROGRESS with $NMM mounted-missing — extraction failing, not drive-limited."
      post ":x: V-JEPA extraction made no progress on $NMM mounted shards — likely a GPU/model error. Pausing; inspect vjepa2_extract.log."
      exit 1
    fi
    mark "still $NMM mounted-missing — another pass"; continue
  fi
  SWAPS=$((SWAPS+1))
  post ":floppy_disk: V-JEPA extraction needs more drives — $STATUS. Plug the next drive; polling every 5 min (swap #$SWAPS)."
  WAIT=0
  while :; do sleep 300; WAIT=$((WAIT+300))
    NEW=$($EX --list-missing 2>/dev/null | tail -1)
    NMM=$(echo "$NEW" | sed -n 's/.*of-missing-mounted=\([0-9]*\).*/\1/p')
    [ "${NMM:-0}" != "0" ] && { mark "new drive detected ($NEW)"; break; }
    [ "$WAIT" -ge 43200 ] && { post ":hourglass: No new drive in 12h — pausing at extraction. Re-launch _run_vjepa2_chain.sh after mounting."; exit 0; }
  done
done
post ":white_check_mark: V-JEPA extraction complete — $(done_count) shards."

# ── barrier: join GATE 1, then wait for the heavy chain before the pipeline ──
wait "$G1" 2>/dev/null; mark "GATE 1 joined"
w=0; until heavy_done; do sleep 120; w=$((w+120)); [ $((w%1200)) -eq 0 ] && mark "…waiting on heavy validation marker (${w}s)"; done
mark "heavy validation complete — starting V-JEPA pipeline (no CPU contention)"

# ═══════════════ GATE 3: full-parity pipeline on native1664 ═══════════════
export LANDSCAPE_VARIANT=vjepa2 REDUCTION_TAG=native1664 HDBSCAN_KNN_K=100
BV(){ local lf="$1"; shift; run "$lf" "vjepa2_${lf}.log" $CONDA run --no-capture-output -n baukultur_vpr python "$@"; }
GV(){ local lf="$1"; shift; run "$lf" "vjepa2_${lf}.log" $CONDA run --no-capture-output -n rapids_umap python "$@"; }

# Disk guards + fail-fast on the load-bearing steps (2026-06-06): a disk-full or a
# broken s01-s06 must HALT the chain (no marker) instead of cascading rc!=0 noise
# through every dependent step. Size estimates from the measured vith native set
# (99G total; kNN/graph sizes are dim-independent, only the mmap scales to 24G).
guard_disk 110 "GATE 3 start (mmap 24G + kNN ~15G + graphs ~60G + parquets)" \
  || { post ":x: vjepa2 GATE 3 blocked: low disk. Free space and relaunch _run_vjepa2_chain.sh (all stages skip-guard)."; exit 1; }
BV s01 run_pipeline.py --only 1 || { post ":x: vjepa2 s01 manifest FAILED — chain halted (vjepa2_s01.log)"; exit 1; }
BV s02 run_pipeline.py --only 2 || { post ":x: vjepa2 s02 normalize FAILED — chain halted (vjepa2_s02.log)"; exit 1; }
run "sidecars" "vjepa2_sidecars.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python "$REPO/scripts/one_off/project_sidecars_vjepa2.py" \
  || { post ":x: vjepa2 sidecar projection FAILED — chain halted (s11b/s13/s14 need the repaired marker; vjepa2_sidecars.log)"; exit 1; }
run "rowmap_vjepa2" "vjepa2_rowmap_add.log" \
  $CONDA run --no-capture-output -n baukultur_vpr python "$REPO/scripts/one_off/build_cross_variant_rowmap.py" --add-vjepa2 \
  || post ":warning: rowmap --add-vjepa2 FAILED — GATE 4 vjepa2 cross-geometry will degrade/skip (per-variant pipeline unaffected; vjepa2_rowmap_add.log)"
guard_disk 85 "before s04 kNN (~15G)" || { post ":x: low disk before vjepa2 s04 — chain halted"; exit 1; }
BV s04 run_pipeline.py --only 4 || { post ":x: vjepa2 s04 kNN FAILED — chain halted (vjepa2_s04.log)"; exit 1; }
guard_disk 65 "before s05 graphs (~60G)" || { post ":x: low disk before vjepa2 s05 — chain halted"; exit 1; }
BV s05 run_pipeline.py --only 5 || { post ":x: vjepa2 s05 graphs FAILED — chain halted (vjepa2_s05.log)"; exit 1; }
gpu_wait; GV s06 run_pipeline.py --only 6 || { post ":x: vjepa2 s06 Leiden FAILED — chain halted (vjepa2_s06.log)"; exit 1; }
BV s07 run_pipeline.py --only 7
BV s07b run_pipeline.py --only 7.5
BV s08 run_pipeline.py --only 8
gpu_wait
guard_disk 15 "before s09 MSTs" || { post ":x: low disk before vjepa2 s09 MSTs — chain halted"; exit 1; }
for MS in 25 50 99 0; do
  GV "s09mst_ms${MS}" s09_gpu_mst.py --tag native1664 --k 100 --min-samples $MS \
     --out outputs_vjepa2/hdbscan_mst_native1664_k100_ms${MS}.npy
done
BV s09 run_pipeline.py --only 9
BV s09b run_pipeline.py --only 9.5
gpu_wait; BV s09c -m s09c_soft_mixture
BV s11 run_pipeline.py --only 11
BV s11b -m s11b_nuisance_control
BV s12 run_pipeline.py --only 12
BV s12b -m s12b_stl_enrichment
BV s07i s07i_persistent_homology.py
BV s07g s07g_clusterability.py --gap-nulls 3
BV s07j s07j_id_crosscheck.py
BV s07k s07k_sensitivity.py
gpu_wait; BV s07h -m s07h_cross_paradigm
BV s13 run_pipeline.py --only 13
BV s11c -m s11c_location_weighted
CROSS_VARIANT_ALIGNMENT="$ALIGN" BV s14 run_pipeline.py --only 14
post ":checkered_flag: V-JEPA native1664 full pipeline done — continuum verdict computed for the third backbone."

# ═══════════════ GATE 4: cross-representation finish ═══════════════
for cfg in "7b:native4096" "vith16plus:native1280"; do
  IFS=: read -r VB TB <<< "$cfg"
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=vjepa2 \
    run "s07l_vjepa2_vs_${VB}" "vjepa2_s07l_vs_${VB}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python s07l_geometry_concordance.py \
    --variant-a vjepa2 --tag-a native1664 --variant-b "$VB" --tag-b "$TB" --alignment "$ALIGN"
done
for cfg in "7b:native4096" "vith16plus:native1280" "vjepa2:native1664"; do
  IFS=: read -r VA TA <<< "$cfg"
  CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=$VA REDUCTION_TAG=$TA \
    run "s07e_3v_${VA}" "vjepa2_s07e_3v_${VA}.log" \
    $CONDA run --no-capture-output -n baukultur_vpr python -m s07e_cross_method_consensus
done
CROSS_VARIANT_ALIGNMENT="$ALIGN" LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
  run "s07f" "vjepa2_s07f.log" $CONDA run --no-capture-output -n baukultur_vpr python -m s07f_config_benchmark || true

# Honest completion (2026-06-06): the marker is ALWAYS touched (gating it would
# hold 7b/vith Tier-1 hostage to a vjepa2 failure — the ws12 launcher already
# skips incomplete variants), but success vs finished-with-failures is explicit.
KEY_OK=1
[ -f outputs_vjepa2/neighbors_k100_native1664.npy ] || KEY_OK=0
[ -f outputs_vjepa2/landscape_embedding_analysis_master.parquet ] || KEY_OK=0
if [ -s vjepa2_chain_failures.txt ] || [ "$KEY_OK" -eq 0 ]; then
  mark "=== V-JEPA2 CHAIN FINISHED WITH FAILURES (key_artifacts_ok=$KEY_OK): $(tr '\n' '; ' < vjepa2_chain_failures.txt 2>/dev/null) ==="
  post ":warning: V-JEPA chain finished WITH FAILURES (key_artifacts_ok=$KEY_OK) — see vjepa2_chain_failures.txt + step logs. Marker touched so Tier-1 still runs for healthy backbones."
else
  mark "================= V-JEPA2 CHAIN COMPLETE ================="
  post ":tada: V-JEPA 2.1 chain COMPLETE — 3x3 geometry concordance + per-backbone continuum verdicts. See outputs*/geometry_concordance_*.md and the s07g/s07i reports."
fi
touch VJEPA2_CHAIN_DONE.marker
