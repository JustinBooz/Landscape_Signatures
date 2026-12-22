#!/usr/bin/env python3
"""Write the COMPLETE state and final tables of a full run into FULL_TEST_STATUS.json.

Same logic as the finalize block of run_full_test.sh; kept as a file so a repaired
run (direct test rerun after a bounded repair pass) can be finalized identically.
Usage: full_test_finalize.py <work_dir> <status_json> <run_dir>
"""
import datetime
import json
import os
import sys

import pandas as pd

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


doc["final_tables"] = dict(
    existing_per_type=table("existing"),
    new_per_type=table("new") if os.path.exists(f"{work}/direct_alignment/new_fold_mean.parquet") else None,
    existing_macro=d["existing"]["macro"], verdicts_existing=d["verdicts"], verdicts_new=d.get("new_verdicts"),
    new_cohort={k: d["new"][k] for k in ("query_captures", "evaluated", "unlabelled", "unsupported_profiles", "outside_fold_grid", "blocks_1km",
                                          "min_new_query_to_training_camera_m", "shared_groups_after_purge", "providers")} if d.get("new") else None,
    target=d.get("target"), accounting=d.get("accounting"), existing_view_reconciliation=d.get("existing_view_reconciliation"),
    fold_mean_reproduction=d["existing"].get("fold_mean_reproduction"), uncertainty=d.get("uncertainty"),
    receipt=f"{work}/direct_alignment/DIRECT_ALIGNMENT.json", report=f"{work}/report.html")
doc["state"] = "COMPLETE"
doc["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
doc.pop("error", None)
json.dump(doc, open(status + ".tmp", "w"), indent=1, ensure_ascii=False, default=str)
os.replace(status + ".tmp", status)
print("COMPLETE")
