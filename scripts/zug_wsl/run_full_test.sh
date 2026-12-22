#!/usr/bin/env bash
# FULL TEST (user 2026-11-03: "Just run a full test"): freeze the inventory of every photograph locally
# available now (existing Zug corpus + every downloaded new capture), finish every missing usable feature
# for that inventory (reusing every verified receipt; derived inputs for refused formats), run the
# corrected direct WSL-type test on all labelled supported cases with the agreed leakage controls,
# reconcile every count, and write RUNNING -> COMPLETE status with the final tables.
set -uo pipefail
cd /home/jubooz/landscape_signatures
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
WORK=/home/jubooz/landscape_signatures/v2_data/zug_wsl_20261102
STORE=$WORK/features
STATUS=/media/jubooz/Data_2/zug_wsl_20261102/work/handoff/20261103/FULL_TEST_STATUS.json
CUTOFF=${ZUG_CUTOFF:-$(date -u +%Y%m%dT%H%M%SZ)}
RUN=$WORK/full_run_$CUTOFF
SHARDS=${ZUG_SHARDS:-8}
export SETTLE_S=${ZUG_SETTLE_S:-60}
mkdir -p "$RUN/logs"
exec >> "$RUN/logs/driver.log" 2>&1
exec 8>"$WORK/.full_test.lock"
flock -n 8 || { echo "full test already running"; exit 2; }
stamp() { date -u +%FT%TZ; }
status() {   # status <state> [json fragment]
  local state=$1
  local fragment='{}'
  if [[ $# -ge 2 && -n "$2" ]]; then fragment=$2; fi
  "$PY" - "$STATUS" "$state" "$fragment" "$RUN" "$CUTOFF" <<'PY'
import json, sys, os, datetime
path, state, fragment, run, cutoff = sys.argv[1:6]
doc = json.load(open(path)) if os.path.exists(path) else {}
doc.update(json.loads(fragment))
doc["state"] = state
doc["cutoff_utc"] = cutoff
doc["run_dir"] = run
doc["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
tmp = path + ".tmp"
json.dump(doc, open(tmp, "w"), indent=1, ensure_ascii=False, default=str)
os.replace(tmp, path)
PY
}
phase() {   # phase <need_gb> <label> <command...>
  local need=$1 label=$2; shift 2
  echo "[$(stamp)] $label queued (need ${need}G)"
  status RUNNING "{\"phase\": \"$label\", \"phase_started_utc\": \"$(stamp)\"}"
  bash scripts/one_off/_gated_run.sh "$need" "zug-full-$label" "$@" > "$RUN/logs/${label}_$(date -u +%H%M%SZ).log" 2>&1
  local rc=$?
  printf '%s\t%s\t%s\n' "$(stamp)" "$label" "$rc" >> "$RUN/phase_receipts.tsv"
  echo "[$(stamp)] $label exit=$rc"
  return $rc
}
echo "[$(stamp)] FULL TEST cutoff $CUTOFF"
# 1. freeze the target inventory (every downloaded, unheld capture) and the existing-corpus identities;
#    a relaunch under the same cutoff keeps the frozen target untouched
if [[ -f "$RUN/target.parquet" && -f "$RUN/INVENTORY.json" ]]; then
  echo "[$(stamp)] frozen inventory already present; reusing $RUN/target.parquet"
else
"$PY" - "$WORK" "$RUN" "$CUTOFF" > "$RUN/logs/freeze.log" 2>&1 <<'PY'
import sys, json, io, hashlib, pandas as pd
from pathlib import Path
work, run, cutoff = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cb = (work / "candidates.parquet").read_bytes(); ab = (work / "assets.parquet").read_bytes()
c = pd.read_parquet(io.BytesIO(cb)); a = pd.read_parquet(io.BytesIO(ab))
c["provider"] = c.provider.astype(str); c["provider_id"] = c.provider_id.astype(str)
t = c[(c.status == "downloaded") & (c.held == 0)].copy()
t["capture_key"] = t.provider + ":" + t.provider_id
t = t[["provider", "provider_id", "capture_key", "e", "n", "captured_at", "sequence_id", "is_pano"]].sort_values("capture_key").reset_index(drop=True)
t.to_parquet(run / "target.parquet", index=False)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
inv = dict(cutoff_utc=cutoff, new_target=dict(captures=int(len(t)), by_provider=t.provider.value_counts().to_dict(),
           stored_parts=int(len(a)), candidates_sha256=hashlib.sha256(cb).hexdigest(), assets_sha256=hashlib.sha256(ab).hexdigest(),
           target_sha256=sha(run / "target.parquet"), failed_downloads=int(((c.status == "failed") & (c.held == 0)).sum()),
           not_downloaded_candidates=int(((c.status == "candidate") & (c.held == 0)).sum())),
           existing=dict(inventory_sha256=sha(work / "corpus_inventory.parquet"), captures_sha256=sha(work / "alignment/captures.parquet"),
                         views_sha256=sha(work / "alignment/views.parquet"), raw_matched_sha256=sha(work / "alignment/raw_dino_matched_captures.parquet"),
                         counts=json.loads((work / "corpus_inventory.json").read_text())["counts"],
                         prepared=json.loads((work / "alignment/PREPARED.json").read_text())["capture_count"],
                         poly_known=json.loads((work / "alignment/PREPARED.json").read_text())["poly_known_captures"]))
(run / "INVENTORY.json").write_text(json.dumps(inv, indent=1, default=str))
print(json.dumps(inv["new_target"]))
PY
fi
status RUNNING "{\"inventory\": $(cat "$RUN/INVENTORY.json"), \"services\": {\"collector\": \"zug-wsl-acquisition-20261102.service (untouched)\", \"full_test\": \"zug-wsl-full-test-$CUTOFF.service\"}, \"commands\": [\"scripts/zug_wsl/run_full_test.sh\", \"features.py prepare|derive|national-cpu --shard k/$SHARDS|native7b-batch|ledger\", \"direct_alignment.py --target full_run_$CUTOFF/target.parquet\", \"report.py\"]}"
# 2. register every eligible downloaded capture; derive inputs for refused formats
phase 8 prepare "$PY" scripts/zug_wsl/features.py prepare || { status FAILED "{\"phase\": \"prepare\", \"error\": \"registry extension failed; see $RUN/logs\"}"; echo "[$(stamp)] FULL TEST FAILED at prepare"; exit 1; }
phase 4 derive "$PY" scripts/zug_wsl/features.py derive || { status FAILED "{\"phase\": \"derive\", \"error\": \"derivation failed; see $RUN/logs\"}"; echo "[$(stamp)] FULL TEST FAILED at derive"; exit 1; }
# 3. finish every missing feature: CPU shards and the GPU batch in parallel (receipts are reused)
pids=()
for k in $(seq 0 $((SHARDS-1))); do
  ( bash scripts/one_off/_gated_run.sh 6 "zug-full-national-$k" env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
      "$PY" scripts/zug_wsl/features.py national-cpu --shard "$k/$SHARDS" > "$RUN/logs/national_${k}of${SHARDS}.log" 2>&1
    printf '%s\tnational-%s\t%s\n' "$(stamp)" "$k" "$?" >> "$RUN/phase_receipts.tsv" ) &
  pids+=($!)
done
( bash scripts/one_off/_gated_run.sh 40 zug-full-native7b "$PY" scripts/zug_wsl/features.py native7b-batch --card 5090 --threads 4 > "$RUN/logs/native7b.log" 2>&1
  printf '%s\tnative7b\t%s\n' "$(stamp)" "$?" >> "$RUN/phase_receipts.tsv" ) &
pids+=($!)
status RUNNING "{\"phase\": \"features\", \"phase_started_utc\": \"$(stamp)\"}"
while :; do
  sleep 300
  "$PY" - "$STORE" "$STATUS" <<'PY' >/dev/null 2>&1
import json, sys, os, pandas as pd
from pathlib import Path
store, status = Path(sys.argv[1]), sys.argv[2]
v = pd.read_parquet(store / "views.parquet")
nat = sum(1 for r in v.itertuples() if (Path(r.national_dir) / "result.json").exists())
fail = sum(1 for r in v.itertuples() if (Path(r.national_dir) / "failure.log").exists() and not (Path(r.national_dir) / "result.json").exists())
raw = sum(1 for r in v.itertuples() if (Path(r.native_dir) / "native7b.json").exists())
doc = json.load(open(status)); doc["feature_progress"] = dict(registry_views=int(len(v)), registry_captures=int(v.capture_key.nunique()), national_done=nat, national_failed=fail, national_pending=int(len(v) - nat - fail), native_done=raw, native_pending=int(len(v) - raw))
import datetime; doc["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(doc, open(status + ".tmp", "w"), indent=1, default=str); os.replace(status + ".tmp", status)
PY
  alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [[ $alive -eq 1 ]] || break
done
wait "${pids[@]}"
# 4. ledger, 5. direct test on the frozen target, 6. report
phase 8 ledger "$PY" scripts/zug_wsl/features.py ledger --card 5090 || { status FAILED "{\"phase\": \"ledger\", \"error\": \"ledger failed; see $RUN/logs\"}"; echo "[$(stamp)] FULL TEST FAILED at ledger"; exit 1; }
phase 16 direct "$PY" scripts/zug_wsl/direct_alignment.py --store "$STORE" --target "$RUN/target.parquet" --snapshot "full_run_$CUTOFF" --boot 500 --threads 4
rc=$?
"$PY" scripts/zug_wsl/report.py > "$RUN/logs/report.log" 2>&1
if [[ $rc -eq 0 ]]; then
  "$PY" - "$WORK" "$STATUS" "$RUN" <<'PY'
import json, sys, os, datetime, pandas as pd
work, status, run = sys.argv[1:4]
d = json.load(open(f"{work}/direct_alignment/DIRECT_ALIGNMENT.json"))
doc = json.load(open(status))
co = d["class_order"]
def table(prefix):
    fm = pd.read_parquet(f"{work}/direct_alignment/{prefix}_fold_mean.parquet")
    pr = pd.read_parquet(f"{work}/direct_alignment/{prefix}_paired_foldmean.parquet")
    ap = fm.pivot(index="code", columns="model", values="average_precision")
    sup = fm[fm.model == "raw_dino7b_centroid"].set_index("code")[["folds", "test_positive"]]
    rows = []
    for code in co:
        r = dict(type=code, name=d["class_names"][code], folds=int(sup.folds.get(code, 0)), positives=int(sup.test_positive.get(code, 0)))
        for m, k in (("national2112_centroid", "ap_national"), ("raw_dino7b_centroid", "ap_raw"), ("coordinate_knn16", "ap_location"), ("prevalence", "ap_chance"), ("provider_family_frequency", "ap_provider")):
            r[k] = round(float(ap.loc[code, m]), 3) if code in ap.index and pd.notna(ap.loc[code, m]) else None
        for m, k in (("national2112_centroid", "national_minus_location"), ("raw_dino7b_centroid", "raw_minus_location")):
            p = pr[(pr.class_index == co.index(code)) & (pr.better == m) & (pr.than == "coordinate_knn16")]
            r[k] = [round(float(p.difference.iloc[0]), 3), round(float(p.ci_low.iloc[0]), 3), round(float(p.ci_high.iloc[0]), 3)] if len(p) and pd.notna(p.ci_low.iloc[0]) else None
        rows.append(r)
    return rows
doc["final_tables"] = dict(existing_per_type=table("existing"), new_per_type=table("new") if os.path.exists(f"{work}/direct_alignment/new_fold_mean.parquet") else None,
                          existing_macro=d["existing"]["macro"], verdicts_existing=d["verdicts"], verdicts_new=d.get("new_verdicts"),
                          new_cohort={k: d["new"][k] for k in ("query_captures", "evaluated", "unlabelled", "unsupported_profiles", "outside_fold_grid", "blocks_1km", "min_new_query_to_training_camera_m", "shared_groups_after_purge", "providers")} if d.get("new") else None,
                          target=d.get("target"), accounting=d.get("accounting"), existing_view_reconciliation=d.get("existing_view_reconciliation"),
                          fold_mean_reproduction=d["existing"].get("fold_mean_reproduction"), uncertainty=d.get("uncertainty"), receipt=f"{work}/direct_alignment/DIRECT_ALIGNMENT.json", report=f"{work}/report.html")
doc["state"] = "COMPLETE"; doc["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
json.dump(doc, open(status + ".tmp", "w"), indent=1, ensure_ascii=False, default=str); os.replace(status + ".tmp", status)
print("COMPLETE")
PY
  echo "[$(stamp)] FULL TEST COMPLETE"
else
  status FAILED "{\"phase\": \"direct\", \"error\": \"direct_alignment exit $rc; see $RUN/logs\"}"
  echo "[$(stamp)] FULL TEST FAILED at direct test (rc=$rc)"
fi
