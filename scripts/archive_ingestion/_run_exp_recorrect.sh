#!/usr/bin/env bash
# _run_exp_recorrect.sh — re-apply lens undistortion to the RE-DOWNLOADED expansion frames.
#
# Verified before writing this (2026-08-05): re-correcting tar 000000 and comparing against the
# retained original gave **4,999/4,999 byte-identical JPEGs**, so the pipeline is deterministic
# and the re-download is faithful. This is the bulk run of that same operation.
#
# DESTINATION = Data_1 (user decision, 2026-08-05) with KEEP_RAW=1, so the ~619 GB of raws on
# DISK_1 are NOT destroyed a second time. Corrected output is ~1.755x the raw size
# (measured: 88 -> 155 KB/frame, purely the JPEG_Q=95 re-encode) => ~1,012 GiB, against
# Data_1's 1,851 GiB free.
#
# WHY A SYMLINK FARM: undistort_expansion.py walks ONE SRC dir sequentially (~1.6 min/tar =>
# ~35 h for 1,330 tars) while 22 cores sit idle. Each worker gets its own SRC dir of symlinks
# and its own DONE ledger, all writing to the SAME DST — safe because the writer is
# .tar.part -> fsync -> atomic rename, one distinct tar name per worker.
#
# The default DONE ledger is deliberately NOT reused: it already lists all 1,331 tars from the
# original pass, so an unmodified run reports "0 tars to correct" and exits 0 having done nothing.
set -uo pipefail
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
SRC="/media/jubooz/DISK_1/v2_redownload/mapillary_expansion/native"
BASE=/media/jubooz/Data_1/v2_expansion_corrected
DST="$BASE/native_corrected"
# The worker farm MUST live on ext4: Data_1 is exfat, which cannot store symlinks
# ("ln: Operation not permitted"). Only the corrected tars go to Data_1.
WORK=$R/v2_data/_exp_recorrect_workers
N=${N_WORKERS:-6}
THREADS=${WORKER_THREADS:-3}

mkdir -p "$DST" "$WORK" || { echo "[recorrect] cannot create $BASE"; exit 1; }

# Preflight: space. Need ~1.755x the raw bytes.
raw_gb=$(du -sBG --apparent-size "$SRC" 2>/dev/null | cut -f1 | tr -d 'G')
need=$(( raw_gb * 176 / 100 ))
free_gb=$(df -BG --output=avail "$BASE" | tail -1 | tr -d 'G ')
echo "[recorrect] raw=${raw_gb}G  projected corrected=${need}G  free on Data_1=${free_gb}G"
if [ "$free_gb" -lt "$need" ]; then
  echo "[recorrect] ABORT: insufficient space (${free_gb}G < ${need}G)"; exit 1
fi

# Build the symlink farm, round-robin so workers finish together.
i=0
for t in "$SRC"/*.tar; do
  w=$(( i % N )); mkdir -p "$WORK/w$w/src"
  ln -sfn "$t" "$WORK/w$w/src/$(basename "$t")"
  i=$((i+1))
done
echo "[recorrect] $i tars across $N workers @ $(date -Is)"

pids=()
for w in $(seq 0 $((N-1))); do
  ( cd "$R/scripts/archive_ingestion" && \
    KEEP_RAW=1 \
    EXP_SRC="$WORK/w$w/src" EXP_DST="$DST" EXP_DONE="$WORK/w$w/done.txt" \
    OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$P" undistort_expansion.py > "$WORK/w$w.log" 2>&1 ) &
  pids+=($!)
done
echo "[recorrect] launched: ${pids[*]}"

rc_all=0
for p in "${pids[@]}"; do wait "$p" || rc_all=1; done

made=$(ls "$DST"/*.tar 2>/dev/null | wc -l)
echo "[recorrect] workers done rc_all=$rc_all — $made/$i corrected tars @ $(date -Is)"
[ "$made" -eq "$i" ] && echo "[recorrect] COMPLETE" || echo "[recorrect] INCOMPLETE — rerun (idempotent; per-worker ledgers resume)"
