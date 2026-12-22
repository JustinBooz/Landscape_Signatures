#!/usr/bin/env bash
# Space cleanup 2026-10-10 (user 2026-10-10: "Can you make space on any of the drives while the computations proceed?").
# Deletes only the audited list below (scratch, verified copies and superseded leftovers of finished work), each checked
# for repo readers, run status and, for copies, that every original still exists with its recorded size.
#
#   bash scripts/one_off/space_cleanup_20261010.sh                 # dry run: sizes and open-by-a-process check
#   bash scripts/one_off/space_cleanup_20261010.sh --delete A B C  # deletes the approved groups (A, B, C), logs each path
#
# Groups
#   A  EXTERNAL_1 replay scratch of 2026-10-03 (integrity replays; the record calls it scratch space; only reader is the
#      replay script itself)
#   B  DISK_4 map-input NVMe copy (514 verified byte copies for the finished 2026-10-09 map run; originals present) and the
#      view-score spool used once to compute the study capture means (the means are kept)
#   C  root: the superseded F3 anchor generation archived on 09-24 (pre_tunnel_generation) and partial kNN checkpoints of
#      the vitl_iso / vitl_rec runs stopped 09-24 (no final graph was written; a rerun would start over)
# Safety: any item a running process has open (fd or mmap) is SKIPPED. Log: graph_pipeline/space_cleanup_20261010.log
set -u
MODE=dry; [[ ${1:-} == --delete ]] && { MODE=delete; shift; }
WANT=" $* "
R=/home/jubooz/landscape_signatures
G=$R/graph_pipeline
LOG=$G/space_cleanup_20261010.log

A_ITEMS=(/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_replay)
B_ITEMS=(/media/jubooz/DISK_4/multilevel_map_input_cache_20261009
         /media/jubooz/DISK_4/human_study_options_20261009/model_cache/view_spool)
C_ITEMS=("$G/outputs_v2_vitl_iso/f3_landscape_anchor_20260924/pre_tunnel_generation"
         "$G/outputs_v2_vitl_iso/_sharded_ckpt_idx_native1024.npy" "$G/outputs_v2_vitl_iso/_sharded_ckpt_sim_native1024.npy"
         "$G/outputs_v2_vitl_iso/_sharded_ckpt_meta_native1024.json"
         "$G/outputs_v2_vitl_rec/_sharded_ckpt_idx_native1024.npy" "$G/outputs_v2_vitl_rec/_sharded_ckpt_sim_native1024.npy"
         "$G/outputs_v2_vitl_rec/_sharded_ckpt_meta_native1024.json")
declare -A GROUP
for p in "${A_ITEMS[@]}"; do GROUP[$p]=A; done
for p in "${B_ITEMS[@]}"; do GROUP[$p]=B; done
for p in "${C_ITEMS[@]}"; do GROUP[$p]=C; done
ALL=("${A_ITEMS[@]}" "${B_ITEMS[@]}" "${C_ITEMS[@]}")

open_hits() {  # listed paths a running process has open (fd or mmap)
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

copies_intact() {  # every original of the map-input copy still exists with its recorded size
  python3 -c '
import json,os,sys
r=json.load(open("/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/READY.json"))
bad=[s for s,v in r["files"].items() if not os.path.exists(v.get("source_resolved") or s)
     or os.path.getsize(v.get("source_resolved") or s)!=v["source_identity"]["size"]]
print(len(r["files"]),len(bad)); sys.exit(1 if bad else 0)'
}

echo "== open-file check $(date -Is)"
mapfile -t OPEN < <(open_hits | /usr/bin/grep -v "^$")
((${#OPEN[@]})) && printf 'OPEN (will be skipped): %s\n' "${OPEN[@]}" || echo "no listed path is open by any process"
if out=$(copies_intact); then echo "map-input copy: originals intact ($out: entries, problems)"; COPY_OK=1; else echo "map-input copy: ORIGINALS MISSING OR CHANGED ($out); its copy is kept"; COPY_OK=0; fi

declare -A TOT; total=0
[[ $MODE == delete ]] && echo "# $(date -Is) space cleanup 2026-10-10, approved groups:$WANT" >> "$LOG"
for p in "${ALL[@]}"; do
  g=${GROUP[$p]}
  [[ -e $p ]] || { echo "absent    [$g] $p"; continue; }
  rp=$(realpath "$p")
  if printf '%s\n' "${OPEN[@]}" | /usr/bin/grep -qxF "$rp"; then echo "SKIP-OPEN [$g] $p"; continue; fi
  [[ $p == /media/jubooz/DISK_4/multilevel_map_input_cache_20261009 && $COPY_OK == 0 ]] && { echo "SKIP      [$g] $p (originals not intact)"; continue; }
  b=$(du -s -B1 "$p" 2>/dev/null | cut -f1); b=${b:-0}
  case "$p" in /media/jubooz/*) v=$(cut -d/ -f4 <<<"$p");; *) v=root;; esac
  if [[ $MODE == delete ]]; then
    [[ $WANT == *" $g "* ]] || { printf 'kept      [%s] %7.2f GB  %s (group not approved)\n' "$g" "$(awk -v b=$b "BEGIN{print b/1e9}")" "$p"; continue; }
    if rm -rf --one-file-system -- "$p"; then
      printf '%s\tDELETED\t%s\t%s\t%s\n' "$(date -Is)" "$g" "$b" "$p" >> "$LOG"; printf 'deleted   [%s] %7.2f GB  %s\n' "$g" "$(awk -v b=$b "BEGIN{print b/1e9}")" "$p"
      TOT[$v]=$(( ${TOT[$v]:-0} + b )); total=$(( total + b ))
    else
      printf '%s\tFAILED\t%s\t%s\n' "$(date -Is)" "$g" "$p" >> "$LOG"; echo "FAILED    [$g] $p"
    fi
  else
    printf 'would del [%s] %7.2f GB  %s\n' "$g" "$(awk -v b=$b "BEGIN{print b/1e9}")" "$p"
    TOT[$v]=$(( ${TOT[$v]:-0} + b )); total=$(( total + b ))
  fi
done
for v in "${!TOT[@]}"; do printf '  %-11s %7.1f GB\n' "$v" "$(awk -v b=${TOT[$v]} "BEGIN{print b/1e9}")"; done
printf '  %-11s %7.1f GB (%s)\n' total "$(awk -v b=$total "BEGIN{print b/1e9}")" "$MODE"
df -h / /media/jubooz/{DISK_1,DISK_2,DISK_3,DISK_4,EXTERNAL_1,EXTERNAL_3,EXTERNAL_4,Data_1,Data_2} | awk '{print "  " $0}'
