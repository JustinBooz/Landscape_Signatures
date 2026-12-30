"""Independent aggregation check of Biel report tables from verified context scores.

This checks reporting aggregation only. The separate Sol verifier independently
recomputes every feature-distance score. No production aggregation is imported.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time

import pandas as pd


def run(score_dir: Path, output: Path) -> None:
    start = time.monotonic()
    records = pd.read_parquet(score_dir / "scores.parquet").to_dict("records")
    with (score_dir / "summary.csv").open() as stream:
        summaries = list(csv.DictReader(stream))
    with (score_dir / "blocks.csv").open() as stream:
        block_records = list(csv.DictReader(stream))
    saved_blocks = {
        (r["subgroup"], r["policy"], int(r["scale_m"]), int(r["k"]),
         int(r["block_width_m"]), r["block"]): r for r in block_records
    }
    maximum_error = 0.0
    checks = 0

    def compare(a, b):
        nonlocal maximum_error, checks
        error = abs(float(a) - float(b))
        if error > 1e-11:
            raise AssertionError((a, b, error))
        maximum_error = max(maximum_error, error)
        checks += 1

    checked_block_keys = set()
    for summary in summaries:
        subgroup, policy = summary["subgroup"], summary["policy"]
        scale, k = int(summary["scale_m"]), int(summary["k"])
        rows = [r for r in records if r["policy"] == policy and r["scale_m"] == scale
                and r["k"] == k and (subgroup != "discordant" or r["discordant"])]
        compare(len(rows), summary["targets"])
        compare(len({r["target_campaign"] for r in rows}), summary["campaigns"])
        for field, source in (("target_distance_delta", "delta_target_distance"),
                              ("internal_spread_delta", "delta_internal_spread"),
                              ("mean_rounding_bound", "delta_storage_rounding_bound")):
            compare(fmean(r[source] for r in rows), summary[field])
        for width in (500, 1000):
            buckets = defaultdict(list)
            for row in rows:
                buckets[row[f"block_{width}m"]].append(row)
            deltas, controls = [], []
            for block, block_rows in buckets.items():
                delta = fmean(r["delta_energy_score"] for r in block_rows)
                control = fmean(r["control_energy_score"] for r in block_rows)
                key = (subgroup, policy, scale, k, width, block)
                saved = saved_blocks[key]
                compare(delta, saved["delta"])
                compare(control, saved["control"])
                compare(len(block_rows), saved["targets"])
                checked_block_keys.add(key)
                deltas.append(delta)
                controls.append(control)
            compare(len(buckets), summary[f"blocks_{width}m"])
            compare(fmean(deltas), summary[f"equal_block_delta_{width}m"])
            compare(100 * fmean(deltas) / fmean(controls),
                    summary[f"equal_block_gain_percent_{width}m"])
            compare(sum(d > 0 for d in deltas), summary[f"positive_blocks_{width}m"])
    if checked_block_keys != set(saved_blocks):
        raise AssertionError("Unverified or duplicate block rows")
    receipt = {
        "status": "verified", "scope": "report aggregation from independently verified context scores",
        "summary_rows": len(summaries), "block_rows": len(saved_blocks), "numeric_checks": checks,
        "maximum_absolute_difference": maximum_error, "seconds": time.monotonic() - start,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {name: hashlib.sha256((score_dir / name).read_bytes()).hexdigest()
                   for name in ("scores.parquet", "summary.csv", "blocks.csv")},
        "feature_values_read": False, "production_aggregation_imported": False,
    }
    with output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
