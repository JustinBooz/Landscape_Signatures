#!/usr/bin/env bash
# One consolidated campaign watch (2026-09-21), run as a Monitor so each line it prints reaches the session.
# Replaces three separate watches that each expired every 30 minutes. It reports only what needs attention:
#   - new failure / transition lines in the campaign logs (heartbeat "waiting" lines excluded)
#   - a unit that was active going inactive or failed
#   - the extraction reading < 2 MB/s over 10 min (same-process deltas, so worker churn cannot fake a stall)
#   - the ViT-L arm log not advancing for 30 min while its unit is active
#   - available RAM falling below 10 GB (125 GB machine, no swap), once per crossing
set -u
R=/home/jubooz/landscape_signatures; L=$R/v2_data/logs
LOGS="fd_name_sheet caption_evidence_close_20260923 global_atom_review_20260923 evidence_synthesis_20260923 atom_screen_fixedness_20260923 local_perturbation_v2_20260923 targeted_captions targeted_captions_gemma4_fd targeted_captions_molmo2_gpu0 tier1_delete seq_gpu1 seq_gpu0 seq_matches sae_scene_conv_aim_v2 sae_scene_conv_vjepa2_v2 region_crops scene_backfill_conv native_seeds vitl_arm_conv s39_vitl_e20"
UNITS="seq-gpu0b seq-gpu1c molmo2-split fd-name-sheet global-atom-review-20260923 caption-evidence-close evidence-synthesis-prelim evidence-synthesis screen-fixedness local-perturbation-v2 evidence-index"
PAT='===|WARNING|ABORT|REFUS|FATAL|FAILED|Traceback|Segmentation|rc=[1-9]|rc!=0|CONVERGED|COOLED|extract: |identity|fs-guard|not healthy|consecutive connection|END rc|DONE| rc=0|wrote .*match'
# Offsets and unit states persist in a state file, so a re-armed watch resumes where the previous one stopped and a
# completion that lands between expiry and re-arm is still reported (2026-09-21 17:04: the extraction's DONE line landed
# 13 s after an expiry and would otherwise have been skipped).
STATE=$L/.campaign_watch_state
declare -A off st
for f in $LOGS; do [ -e $L/$f.log ] || touch $L/$f.log; off[$f]=$(stat -c %s $L/$f.log); done
for u in $UNITS; do st[$u]=$(systemctl --user is-active $u 2>/dev/null); done
if [ -f "$STATE" ]; then
  while read -r k v; do
    case $k in off:*) f=${k#off:}; [ -n "${off[$f]+x}" ] && [ "$v" -le "${off[$f]}" ] && off[$f]=$v;;
               st:*) u=${k#st:}; [ -n "${st[$u]+x}" ] && st[$u]=$v;; esac
  done < "$STATE"
fi
save(){ { for f in $LOGS; do echo "off:$f ${off[$f]}"; done; for u in $UNITS; do echo "st:$u ${st[$u]}"; done; } > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"; }
snap(){ for p in $(pgrep -f "python s30_extract_images.py"); do v=$(awk '/read_bytes/{print $2}' /proc/$p/io 2>/dev/null); [ -n "$v" ] && echo "$p $v"; done; }
prev=$(snap); low=0; tick=0
while true; do
  sleep 60; tick=$((tick+1))
  for f in $LOGS; do
    s=$(stat -c %s $L/$f.log 2>/dev/null || echo 0)
    if [ "$s" -gt "${off[$f]}" ]; then
      tail -c +$(( ${off[$f]} + 1 )) $L/$f.log | head -c $(( s - ${off[$f]} )) | /usr/bin/grep -E "$PAT" | /usr/bin/grep -v "waiting" | sed "s/^/[$f] /" | head -5
      off[$f]=$s
    fi
  done
  for u in $UNITS; do n=$(systemctl --user is-active $u 2>/dev/null); if [ "${st[$u]}" = "active" ] && [ "$n" != "active" ]; then echo "UNIT $u went $n"; fi; st[$u]=$n; done
  save
  a=$(free -g | awk '/^Mem:/{print $7}'); if [ "$a" -lt 10 ] && [ $low -eq 0 ]; then echo "LOW RAM: ${a} GB available (no swap)"; low=1; fi; [ "$a" -ge 15 ] && low=0
  if [ $((tick % 10)) -eq 0 ]; then
    cur=$(snap)
    if [ "${st[fd-extract]:-}" = "active" ] && [ -n "$cur" ]; then
      d=$(join <(echo "$prev" | sort) <(echo "$cur" | sort) | awk '{if($3>$2) s+=$3-$2} END{print int(s/1048576/600)}')
      [ "${d:-0}" -lt 2 ] && echo "STALL: extraction read ${d:-0} MB/s over 10 min"
    fi
    prev=$cur
    if [ "${st[vitl-arm-conv]:-}" = "active" ]; then age=$(( $(date +%s) - $(stat -c %Y $L/s39_vitl_e20.log) )); [ $age -gt 1800 ] && echo "STALL: ViT-L arm log silent for $((age/60)) min"; fi
  fi
done
