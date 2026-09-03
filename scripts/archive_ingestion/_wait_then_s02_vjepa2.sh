#!/usr/bin/env bash
# vjepa2 partner lane, strictly sequential: wait for its manifest, then build the
# normalized memmap. One driver, in order — never parallel self-healing lanes.
#
# Gates on the ARTIFACT (manifest.parquet + attestation marker), not on the
# manifest unit's lifetime: the unit can exit non-zero (it did once, on a RAM
# abort) and a lifetime gate would then happily proceed on a truncated manifest.
set -u
R=/home/jubooz/landscape_signatures
P=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
O=$R/graph_pipeline/outputs_v2_vjepa2
MAN=$O/manifest.parquet
MARK=$O/V2_ALIGNMENT_ATTESTED.marker

while :; do
  if [ -s "$MAN" ] && [ -f "$MARK" ] && ! systemctl --user is-active --quiet v2-man-vjepa2_v2; then
    break
  fi
  echo "[s02-vjepa2] waiting @ $(date -Is): manifest=$([ -s "$MAN" ] && echo yes || echo no) marker=$([ -f "$MARK" ] && echo yes || echo no) unit=$(systemctl --user is-active v2-man-vjepa2_v2 2>/dev/null)"
  sleep 300
done

rows=$("$P" -c "import pyarrow.parquet as pq;print(pq.ParquetFile('$MAN').metadata.num_rows)" 2>/dev/null || echo 0)
if [ "$rows" != "16576564" ]; then
  echo "[s02-vjepa2] REFUSING: manifest has $rows rows, expected 16,576,564 (frozen corpus)."
  exit 1
fi
echo "[s02-vjepa2] manifest verified $rows rows @ $(date -Is) — building memmap"
cd "$R/graph_pipeline"
exec env LANDSCAPE_VARIANT=vjepa2_v2 REDUCTION_TAG=native1664 \
  "$P" run_pipeline.py --only 2
