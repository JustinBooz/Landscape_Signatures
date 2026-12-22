#!/usr/bin/env bash
# Space cleanup 2026-09-27: deletes the adversarially verified "safe list" from the read-only disk audit
# (54-agent workflow wf_7a4ed11e-14a; every item confirmed by a live-consumer skeptic AND a record/provenance skeptic,
# conflicts with kept items removed).
#
#   bash scripts/one_off/space_cleanup_20260927.sh            # dry run: size, open-by-a-process check, per-drive totals
#   bash scripts/one_off/space_cleanup_20260927.sh --delete   # re-checks, deletes, logs every path
#
# Safety: any item a running process has open (fd or mmap) is SKIPPED, not deleted. DISK_1 (ntfs3) goes last and
# only as a handful of large files. Log: graph_pipeline/space_cleanup_20260927.log
set -u
MODE=dry; [[ ${1:-} == --delete ]] && MODE=delete
R=/home/jubooz/landscape_signatures
G=$R/graph_pipeline
LOG=$G/space_cleanup_20260927.log

ROOT_ITEMS=(
  "$G/outputs_v2_7b/content_regions_native_P_20260922/7B_NATIVE4096/selected_native.f32.npy"
  "$G/outputs_v2_vitl_direct_atom_token_v1_20260925/field_int8.npy"
  "$G/outputs_v2_7b/landscape_content_separation_20260923/caption_evidence/all_atom_context"
  "$G/outputs_v2_vitl_sparse_atom_gram_20260925/token_scores_r1024/poles"
  "$G/outputs_v2_vitl/regional_atoms/s39c_checkpoint"
  "$G/outputs_v2_7b/landscape_signal_index_20260923/scene_csr"
  "$G/outputs_v2_vitl/regional_atoms/pool_parts"
  "$G/outputs_v2_vitl_sparse_atom_gram_20260925/token_scores/poles"
  "$G/outputs_v2_vitl_maskaware_regionmean_v1_20260925/bin_mean.npy"
  "$G/outputs_v2_vitl_maskaware_regionmean_v1_20260925/region_mean_normed.mmap"
  "$G/outputs_v2_vitl_maskaware_regionmean_v1_20260925/variance.npy"
  "$G/outputs_v2_vitl/region_axes/gather/fit4_vitl.centered.npy"
  "$G/outputs_v2_vitl/attention_lane/pilots/vpr/feats"
  "$G/outputs_v2_vitl/attention_lane/pilots/vpr/images"
  "$G/outputs_v2_vitl_token_axes_summary_v1_20260925/mean.npy"
  "$G/outputs_v2_vitl_token_axes_summary_v1_20260925/variance.npy"
  "$G/outputs_v2_7b/global_atom_landscape_20260923/parts"
  "$G/outputs_v2_7b/manifest.parquet.pre_subset"
  /home/jubooz/.local/share/mamba/pkgs
  /home/jubooz/snap/code/264
  /home/jubooz/snap/opera/496
  /home/jubooz/.npm
  /home/jubooz/.cache/thumbnails
)
# field-model step checkpoints (the model of record phase6_structured/best_val_nll.pt and every final.pt are kept)
for ph in phase2_postF8 phase3_scaled phase4_field phase5_arch phase6_structured phase6b_structured; do
  for f in "$R"/bidirectional_model/checkpoints/$ph/step_*.pt; do ROOT_ITEMS+=("$f"); done
done
DISK2_ITEMS=(
  /media/jubooz/DISK_2/v2_direct_atom_sketch_knn_w2048_20260925/state
  /media/jubooz/DISK_2/v2_direct_atom_sketch_knn_w2048_20260925/scores_k.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_aim/neighbors_k50_native4096.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_aim/distances_k50_native4096.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_vjepa2/neighbors_k50_native1664.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_vjepa2/distances_k50_native1664.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_7b/neighbors_k50_native4096.npy
  /media/jubooz/DISK_2/v2_cold_artifacts/outputs_v2_7b/distances_k50_native4096.npy
  /media/jubooz/DISK_2/datasets/diode/val.tar.gz
  /media/jubooz/DISK_2/pip_cache
  /media/jubooz/DISK_2/conda_pkgs
)
# per-source x per-fold Gram matrices only; gram_<source>_f32 totals, gram_fold*_f64 and gram_total_f64 are kept
DISK3_ITEMS=()
for c in corrected-apple corrected-commonscore corrected-flickrcore corrected-google corrected-mapillary_pano_ch \
         corrected-mapillary_pano corrected-mapillary_sequence expansion-mapillary_expansion; do
  for k in 0 1 2 3; do DISK3_ITEMS+=("/media/jubooz/DISK_3/v2_sparse_atom_gram_20260925/gram_${c}_fold${k}_f32.npy"); done
done
EXT3_ITEMS=(
  /media/jubooz/EXTERNAL_3/v2_vitl_exterior_v1_primary/embeddings_normed.mmap
  /media/jubooz/EXTERNAL_3/v2_vitl_regionfirst_all_atoms_20260925/embeddings_normed.mmap
)
DISK1_ITEMS=(
  /media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925/ivf_full
  /media/jubooz/DISK_1/v2_vitl_exterior_atom_field_v1_20260925/bin_mean.npy
  /media/jubooz/DISK_1/v2_vitl_exterior_atom_field_v1_20260925/mean.npy
  /media/jubooz/DISK_1/v2_vitl_exterior_atom_field_v1_20260925/variance.npy
  /media/jubooz/DISK_1/RealityScan.Temp
)
ALL=("${ROOT_ITEMS[@]}" "${DISK2_ITEMS[@]}" "${DISK3_ITEMS[@]}" "${EXT3_ITEMS[@]}" "${DISK1_ITEMS[@]}")

# paths a running process has open (fd or mmap), one per line
open_hits() {
  printf '%s\n' "${ALL[@]}" | python3 -c '
import os,sys
paths=[os.path.realpath(l.strip()) for l in sys.stdin if l.strip()]
seen=set()
for pid in filter(str.isdigit, os.listdir("/proc")):
    files=set()
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try: files.add(os.readlink(f"/proc/{pid}/fd/{fd}"))
            except OSError: pass
        for l in open(f"/proc/{pid}/maps"):
            p=l.split(None,5)
            if len(p)==6: files.add(p[5].strip())
    except OSError: continue
    for f in files:
        for p in paths:
            if f==p or f.startswith(p+"/"): seen.add(p)
print("\n".join(sorted(seen)))'
}

allowed() {  # refuse anything outside the audited trees, and empty/short paths
  case "$1" in
    "$G"/outputs_v2_*|"$R"/bidirectional_model/checkpoints/phase*/step_*.pt|/home/jubooz/.local/share/mamba/pkgs|\
    /home/jubooz/snap/code/264|/home/jubooz/snap/opera/496|/home/jubooz/.npm|/home/jubooz/.cache/thumbnails|\
    /media/jubooz/DISK_1/v2_*|/media/jubooz/DISK_1/RealityScan.Temp|/media/jubooz/DISK_2/v2_*|/media/jubooz/DISK_2/datasets/diode/val.tar.gz|\
    /media/jubooz/DISK_2/pip_cache|/media/jubooz/DISK_2/conda_pkgs|/media/jubooz/DISK_3/v2_sparse_atom_gram_20260925/gram_*_fold?_f32.npy|\
    /media/jubooz/EXTERNAL_3/v2_*/embeddings_normed.mmap) return 0;;
  esac; return 1
}

echo "== open-file check $(date -Is)"
mapfile -t OPEN < <(open_hits)
((${#OPEN[@]})) && printf 'OPEN (will be skipped): %s\n' "${OPEN[@]}" || echo "no listed path is open by any process"

# extra guards
MAMBA_LINKED=0
if find /home/jubooz/.local/share/mamba/envs -maxdepth 6 -type l -lname '*mamba/pkgs*' -print -quit 2>/dev/null | /usr/bin/grep -q .; then MAMBA_LINKED=1; fi
for s in code opera; do cur=$(readlink /home/jubooz/snap/$s/current 2>/dev/null); echo "snap $s current revision: ${cur:-?}"; done
RS_FILES=$(find /media/jubooz/DISK_1/RealityScan.Temp -type f 2>/dev/null | wc -l)

declare -A TOT
total=0
[[ $MODE == delete ]] && echo "# $(date -Is) space cleanup run (user-approved safe list, audit wf_7a4ed11e-14a)" >> "$LOG"
for p in "${ALL[@]}"; do
  [[ -e $p ]] || { echo "absent   $p"; continue; }
  allowed "$p" || { echo "REFUSED  $p (outside audited trees)"; continue; }
  rp=$(realpath "$p")
  if printf '%s\n' "${OPEN[@]}" | /usr/bin/grep -qxF "$rp"; then echo "SKIP-OPEN $p"; continue; fi
  case "$p" in
    /home/jubooz/.local/share/mamba/pkgs) ((MAMBA_LINKED)) && { echo "SKIP     $p (an env symlinks into pkgs)"; continue; };;
    /home/jubooz/snap/code/264) [[ $(readlink /home/jubooz/snap/code/current) == 264 ]] && { echo "SKIP     $p (current revision)"; continue; };;
    /home/jubooz/snap/opera/496) [[ $(readlink /home/jubooz/snap/opera/current) == 496 ]] && { echo "SKIP     $p (current revision)"; continue; };;
    /media/jubooz/DISK_1/RealityScan.Temp) ((RS_FILES > 500)) && { echo "SKIP     $p ($RS_FILES files; too many unlinks for ntfs3 while DISK_1 is in use)"; continue; };;
  esac
  b=$(du -s -B1 "$p" 2>/dev/null | cut -f1); b=${b:-0}
  case "$p" in /media/jubooz/*) v=$(cut -d/ -f4 <<<"$p");; *) v=root;; esac
  TOT[$v]=$(( ${TOT[$v]:-0} + b )); total=$(( total + b ))
  if [[ $MODE == delete ]]; then
    [[ $v == DISK_1 ]] && echo "   (DISK_1, ntfs3) deleting $p"
    if rm -rf --one-file-system -- "$p"; then
      printf '%s\tDELETED\t%s\t%s\n' "$(date -Is)" "$b" "$p" >> "$LOG"; printf 'deleted  %7.2f GB  %s\n' "$(bc -l <<<"$b/1e9")" "$p"
    else
      printf '%s\tFAILED\t%s\t%s\n' "$(date -Is)" "$b" "$p" >> "$LOG"; echo "FAILED   $p"
    fi
  else
    printf 'would    %7.2f GB  %s\n' "$(bc -l <<<"$b/1e9")" "$p"
  fi
done
echo "== per drive ($MODE)"; for v in "${!TOT[@]}"; do printf '  %-11s %7.1f GB\n' "$v" "$(bc -l <<<"${TOT[$v]}/1e9")"; done
printf '  %-11s %7.1f GB\n' TOTAL "$(bc -l <<<"$total/1e9")"
df -h / /media/jubooz/{DISK_1,DISK_2,DISK_3,EXTERNAL_3,EXTERNAL_4}
[[ $MODE == delete ]] && echo "log: $LOG"
