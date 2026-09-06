#!/usr/bin/bash
# F16 route (a), step 2: once the caption images are repaired (unit f16-repair done),
# re-run the DINO.txt bridge certify+annotate on the corpus pixels and compare the
# certification with the 2026-09-02 run. The bridge module is unchanged (pinned sha);
# only the DATA under images/ changed. Old outputs are kept under PRE_F16_2026-09-02/.
set -u
R=/home/jubooz/landscape_signatures
OUT=$R/graph_pipeline/outputs_v2_7b/dinotxt_bridge
LOG=$R/v2_data/logs/f16_repair.log
say() { echo "[f16-recertify $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
say "=== armed: waiting for f16-repair to finish ==="
while systemctl --user is-active --quiet f16-repair; do sleep 60; done
if ! /usr/bin/grep -q "^\[f16 .*DONE:" "$LOG"; then say "f16-repair ended WITHOUT a DONE line — not re-certifying"; exit 2; fi
if [ ! -d "$OUT/PRE_F16_2026-09-02" ]; then
  mkdir -p "$OUT/PRE_F16_2026-09-02"
  for f in DINOTXT_BRIDGE_CERTIFIED.marker certification.json axis_cross_channel.json axis_patch_terms.json axis_patch_index.parquet axis_term_scores.parquet; do
    [ -e "$OUT/$f" ] && mv "$OUT/$f" "$OUT/PRE_F16_2026-09-02/$f"
  done
  say "pre-F16 bridge outputs moved to PRE_F16_2026-09-02/"
fi
# CERTIFY ONLY first (~10 min, ~10 GB VRAM). Pick the card with >= 20 GB FREE (two OOMs at 12 GB free: the bridge's 528-px batch needs more than the margin left beside the screener) at launch time
# (21:13 attempt OOM'd on GPU 0: screener 18.5 GB + s35 null left 600 MB); poll every 60 s;
# retry the certify up to 3 times if it still fails. annotate is a separate, longer step later.
PY=/home/jubooz/anaconda3/envs/dinotxt/bin/python
GP=$R/graph_pipeline
pick_gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2>=20000{print $1; exit}'; }
run_bridge() {  # <subcommand...> ; returns rc
  local g=""; while [ -z "$g" ]; do g=$(pick_gpu); [ -z "$g" ] && sleep 60; done
  say "bridge $1 on GPU $g ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g) MiB free) through the gate"
  /usr/bin/bash $R/scripts/one_off/_gated_run.sh 30 f16-bridge-$1 /usr/bin/bash -c \
    "cd $GP && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 $PY dinotxt_bridge.py $* >> $R/v2_data/logs/dinotxt_axes.log 2>&1"
}
rc=1; for attempt in 1 2 3; do run_bridge certify --n-per-class 240; rc=$?; say "certify attempt $attempt rc=$rc"; [ $rc -eq 0 ] && break; sleep 120; done
[ $rc -ne 0 ] && { say "certify FAILED 3x — stopping (no comparison, no annotate)"; exit 3; }
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python - <<'PY' >> "$LOG" 2>&1
import json, os
O="/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/dinotxt_bridge"
old=json.load(open(f"{O}/PRE_F16_2026-09-02/certification.json")); new=json.load(open(f"{O}/certification.json"))
def stats(c):
    t=c["terms"]; a=sorted(v["auc_frame"] for v in t.values()); import statistics as st
    return dict(n_terms=len(a), median_auc=round(st.median(a),4), frac_gt_055=round(sum(x>0.55 for x in a)/len(a),3), verdict=c.get("verdict"))
cmp={"pre_F16_2026-09-02":stats(old),"post_F16":stats(new),
     "per_term_delta":{k: round(new["terms"][k]["auc_frame"]-old["terms"][k]["auc_frame"],4) for k in new["terms"] if k in old["terms"]}}
json.dump(cmp, open(f"{O}/f16_certification_comparison.json","w"), indent=1)
print("[f16-recertify] comparison:", json.dumps({k:v for k,v in cmp.items() if k!="per_term_delta"}))
PY
# annotate: wait until the patch session's 7B fit-sample units are gone, then run.
say "annotate: waiting for no active 7b-sample* / certify-* unit"
while systemctl --user list-units --no-legend --state=active '7b-sample*' 'certify-*' | /usr/bin/grep -q .; do sleep 300; done
run_bridge annotate --n-frames 500; say "annotate rc=$?"
say "=== done ==="
