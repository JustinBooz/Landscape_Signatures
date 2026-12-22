#!/usr/bin/env bash
# Read-only space survey 2026-10-13 (user: "What I need more than anything is to reclaim some of that space").
# One du per volume (same filesystem only), every directory >= 5 GB up to depth 9; niced and idle I/O class so the
# running lanes are not slowed. Output: v2_data/logs/space_survey_20261013/<volume>.du (+ .done with the exit code).
OUT=/home/jubooz/landscape_signatures/v2_data/logs/space_survey_20261013; mkdir -p "$OUT"
for v in / /media/jubooz/{DISK_1,DISK_2,DISK_3,DISK_4,EXTERNAL_1,EXTERNAL_3,EXTERNAL_4,Data_1,Data_2}; do
  n=$(basename "$v"); [[ $v == / ]] && n=root
  ( nice -n 19 ionice -c3 timeout 3h du -x -d 9 -t 5G -B1 "$v" 2>"$OUT/$n.err" | sort -k1,1nr > "$OUT/$n.du"; echo "${PIPESTATUS[0]}" > "$OUT/$n.done" ) &
done
wait
