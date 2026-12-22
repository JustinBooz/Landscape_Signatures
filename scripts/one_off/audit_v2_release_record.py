#!/usr/bin/env python
"""Read-only inventory of v2 release generations, not scientific certification.

Run with conda's baukultur_vpr environment. Reads small metadata/parquet indexes,
never embeddings, caption JSONL streams or corpus archives; starts no jobs.
An optional --out writes only the audit report. A successful audit can report
unresolved dependencies: exit 0 means the inventory ran, not release approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text())


def fingerprint(path):
    """Only called on small metadata and index files, never bulk arrays."""
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def audit():
    o7 = ROOT / "graph_pipeline/outputs_v2_7b"
    ov = ROOT / "graph_pipeline/outputs_v2_vitl"
    source = ROOT / "graph_pipeline/s44_content_regions.py"
    source_sha = hashlib.sha1(source.read_bytes()).hexdigest()[:12]
    report = {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "metadata inventory; no host-process check or scientific re-certification",
        "s44_code": fingerprint(source),
        "s44_short_sha1": source_sha,
        "regions": {},
        "dictionaries": [],
        "unresolved": [],
    }
    issues = report["unresolved"]
    for label, root, frames in [
        ("adopted_1km", o7 / "content_regions", ["FD"]),
        ("adaptive_comparison", o7 / "content_regions_P", ["F3", "FD", "RAW"]),
    ]:
        for frame in frames:
            fields = root / frame / "fields_meta.json"
            meta = read_json(fields)
            lp = root / "persistence" / frame / "lineages.parquet"
            lineages = pd.read_parquet(lp)
            matches = meta["code_sha"] == source_sha
            key = f"{label}/{frame}"
            report["regions"][key] = {
                "fields": fingerprint(fields),
                "capture_key_code_sha": meta["code_sha"],
                "matches_current_s44": matches,
                "sequence_keys": meta["sequence_keys"],
                "lineages": fingerprint(lp),
                "lineage_count": len(lineages),
            }
            if not matches:
                issues.append(f"{key}: field code differs from current s44; review/rebuild before adoption")

    lp = o7 / "content_regions/persistence/FD/lineages.parquet"
    ip = o7 / "content_regions/profiles/FD_persistent/index.parquet"
    lineages, profiles = pd.read_parquet(lp), pd.read_parquet(ip)
    # The tuple catches changed region identity even when a lineage id is reused.
    keys = [c for c in ("lineage", "K", "region") if c in lineages and c in profiles]
    expected = set(lineages[keys].itertuples(index=False, name=None))
    actual = set(profiles[keys].itertuples(index=False, name=None))
    same = expected == actual and len(profiles) == len(lineages)
    report["profiles"] = {
        "index": fingerprint(ip), "rows": len(profiles), "map_rows": len(lineages),
        "compared_columns": keys, "matches_adopted_map": same,
        "missing_keys": sorted(expected - actual), "stale_keys": sorted(actual - expected),
    }
    if not same:
        issues.append("FD profiles do not match the adopted lineage map")

    configs = [("7b_scene", o7 / "interrogation", "sae_native4096conv_m32768_k64", False),
               ("vitl_scene", ov / "interrogation", "sae_native1024conv_m32768_k64", False),
               ("vitl_region", ov / "region_sae", "lattice8_vitl_m32768_k64", True)]
    for name, base, stem, region in configs:
        for seed in range(3):
            if region:
                basepath = base / f"{stem}_s{seed}_conv"
                marker, summary = basepath / "COOLED", basepath / "summary.json"
            else:
                suffix = "" if seed == 0 else f"_seed{seed}"
                marker = base / f"{stem}{suffix}_COOLED"
                summary = base / f"{stem}{suffix}_summary.json"
            data = read_json(summary)
            epoch = int(marker.read_text().strip())
            agrees = epoch == data["epochs_done"]
            report["dictionaries"].append({
                "name": name, "seed": seed, "cooled": fingerprint(marker),
                "summary": fingerprint(summary), "epochs": epoch,
                "marker_matches_summary": agrees,
                "heldout_fvu": data["eval_fvu_spatial_holdout"],
            })
            if not agrees:
                issues.append(f"{name} seed {seed}: cooled marker and summary disagree")

    store = ROOT / "v2_data/caption_campaign/targeted/fd_atoms"
    selection = store / "conv_selection.marker"
    completion = {}
    for name in ("TARGETED_CAPTIONS_DONE.marker", "captions/arm-empty_gemma4.DONE.json",
                 "captions/arm-empty_molmo2.DONE.json", "caption_terms_cache.parquet"):
        path = store / name
        completion[name] = {
            "exists": path.exists(),
            "newer_than_selection": path.exists() and path.stat().st_mtime > selection.stat().st_mtime,
        }
    report["caption_backfill"] = {"selection": fingerprint(selection), "completion": completion}
    if not all(v["newer_than_selection"] for v in completion.values()):
        issues.append("Caption completion/cache does not yet certify the current selection")

    registration = ROOT / "config/element_atlas_registration.yaml"
    reg = yaml.safe_load(registration.read_text())
    report["atlas_registration"] = {
        **fingerprint(registration), "status": reg["status"],
        "dictionary": reg["dictionary"], "lattice": reg["lattice"],
        "primary_frame": reg["signature_frame"]["primary_frame"],
    }
    if reg["status"] == "DRAFT":
        issues.append("Atlas registration is DRAFT; current-consumer adaptation/certification remains open")
    report["release_clearance"] = "NOT_ASSESSED: this inventory cannot grant release or scientific approval"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write inventory JSON to this path")
    args = parser.parse_args()
    result = audit()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"unresolved": result["unresolved"], "report": str(args.out) if args.out else None}, indent=2)
          if args.out else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
