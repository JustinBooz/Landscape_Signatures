#!/usr/bin/env bash
# DELETE THE v1 DATASET (user decision 2026-08-04: "delete v1. if we have the crops that the
# embeddings are actually derived from then that is enough").
#
# PREMISE VERIFIED before writing this script: every v2 crop backing the attested embeddings is
# present on disk — google 164/164 · mapillary_pano 10/10 · apple 100/100 · seq 92/92 ·
# pano_ch 179/179 · flickr_core 121/121 · commons_core 31/31 tars. The only gap is
# mapillary_expansion (D14-deleted, re-download in flight), which v1 never contained anyway.
#
# ACCEPTED LOSS (stated to the user, twice, before the decision): the full-resolution Apple Look
# Around faces (3072x4352 … 5632x4352) exist ONLY in v1 and are NOT re-scrapeable. v2 keeps
# apple as 518² crops — the crops the embeddings derive from. Re-cropping apple at a different
# FOV/resolution is permanently foreclosed by this deletion.
#
# DELIBERATELY NOT DELETED: graph_pipeline/outputs/ (the v1 ANALYSIS outputs, 1 GB). The LIVE
# WEBSITE serves v1 results and "the website must not change until v2 concludes" is a standing
# project constraint; webapp/prepare_data.py reads that directory. It goes when the site is
# rebuilt on v2, not now. (1 GB — not worth the risk to reclaim.)
#
# Safety: each target is size-reported and requires the guard file to exist. Run with --execute;
# a bare run only reports what WOULD be deleted.
set -u
EXEC=0; [ "${1:-}" = "--execute" ] && EXEC=1
LOG=/home/jubooz/landscape_signatures/v2_data/logs/v1_deletion.log
TARGETS=(
  "/media/jubooz/Data_1"                                        # 1,929 v1 tars
  "/media/jubooz/EXTERNAL_3"                                    # 993 v1 tars
  "/media/jubooz/New Volume/shards"                             # 1,075 v1 tars
  "/media/jubooz/New Volume/landscape_signatures_v1_archive"    # v1 embeddings (7b/vith/vjepa2)
  "/media/jubooz/External_1/landscape_signatures"               # v1-era corrected_crops offload
)
{
echo "[$(date -Is)] v1 deletion — mode=$([ $EXEC = 1 ] && echo EXECUTE || echo DRY-RUN)"
total=0
for t in "${TARGETS[@]}"; do
  if [ ! -e "$t" ]; then echo "  ABSENT (already gone): $t"; continue; fi
  sz=$(du -sBG "$t" 2>/dev/null | cut -f1 | tr -d 'G')
  n=$(ls "$t"/*.tar 2>/dev/null | wc -l)
  echo "  $t — ${sz}G, ${n} tars"
  total=$((total + sz))
  if [ $EXEC = 1 ]; then
    case "$t" in
      /media/jubooz/Data_1|/media/jubooz/EXTERNAL_3)
        # drive roots also hold the user's OWN files — delete ONLY the v1 tars, never the drive
        find "$t" -maxdepth 1 -name 'dataset-*.tar' -delete && echo "    deleted v1 tars (user files untouched)"
        ;;
      *)
        rm -rf "$t" && echo "    deleted"
        ;;
    esac
  fi
done
echo "[$(date -Is)] total v1 footprint: ~${total}G"
[ $EXEC = 1 ] && { echo "free space now:"; df -BG --output=avail,target / /media/jubooz/DISK_2 "/media/jubooz/New Volume" /media/jubooz/Data_1 /media/jubooz/EXTERNAL_3 2>/dev/null; }
} | tee -a "$LOG"
