#!/usr/bin/env python
"""Census of apple lens-resolve status across everything the live lane has written so far.
Read-only stream over the finalized tars + the growing .part. Answers: what fraction of
corrected apple is on FIXED fallback constants (the O13/O14 coherent-residual suspicion)?"""
import os, glob, json, tarfile
import pandas as pd
CROPS = "/home/jubooz/landscape_signatures/v2_data/corrected_crops/apple/fov_capped"
OUT = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/qc/geom_check"
rows = []
for p in sorted(glob.glob(f"{CROPS}/*.tar")) + sorted(glob.glob(f"{CROPS}/*.tar.part")):
    try:
        with tarfile.open(p, "r|") as tf:
            for m in tf:
                if m.name.endswith(".meta.json"):
                    d = json.load(tf.extractfile(m))
                    fov = d.get("fov_deg")
                    rows.append({"sample_key": d.get("sample_key"),
                                 "resolve": d.get("resolve", "?"),
                                 "fov_img1": float(fov["img1"]) if isinstance(fov, dict) else None,
                                 "tar": os.path.basename(p)})
    except (tarfile.ReadError, EOFError):
        pass   # .part truncation = expected
df = pd.DataFrame(rows)
df.to_parquet(f"{OUT}/apple_resolve_census.parquet", index=False)
print(f"apple corrected samples written so far: {len(df):,}")
print(df.resolve.value_counts().to_string())
print((df.resolve.value_counts(normalize=True) * 100).round(2).to_string())
print("\nfov_deg by resolve:")
print(df.groupby("resolve").fov_img1.describe()[["count", "mean", "std", "min", "max"]].to_string())
