#!/usr/bin/env python3
"""Expose all 256 existing biogeographic axis-profile entries for report pairs.

This is the descriptive ``q1_axis_profiles`` calculation in
``scripts/one_off/external_evidence_tests.py`` without its top-eight display
limit. It fits no model, chooses no axes and performs no new significance test.
The output records file hashes, membership rules, formulas and denominators.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925"
DEFAULT_OUTPUT = BASE / "campaign_findings_20260927/biogeographic_pairs/category_profiles.json"


def file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def export(output):
    fields = BASE / "spatial_regions/fields"
    layer = BASE / "external_evidence/biogeo_12"
    counts_path = fields / "count.npy"
    sums_path = fields / "sums.npy"
    membership_path = layer / "membership.npz"
    legend_path = BASE / "concept_atlas/legend_names.json"
    tests_path = ROOT / "scripts/one_off/external_evidence_tests.py"

    counts = np.load(counts_path)
    cell_ids = np.flatnonzero(counts >= 20)
    sums = np.load(sums_path, mmap_mode="r")
    # Preserve the original float64 division, then float32 means and reductions.
    means = (np.asarray(sums[cell_ids], np.float64)
             / counts[cell_ids, None]).astype(np.float32)
    if means.shape[1] != 256:
        raise ValueError(f"Expected the existing 256-direction field, got {means.shape}")
    with np.load(membership_path, allow_pickle=True) as membership:
        categories = membership["categories"].tolist()
        bits = membership["cell_bits"][cell_ids]
    covered = ((bits >> np.uint64(63)) & np.uint64(1)).astype(bool)
    keep = covered & np.isfinite(means).all(axis=1)
    means, bits = means[keep], bits[keep]
    selected_counts = counts[cell_ids][keep]
    national_mean = means.mean(axis=0)
    national_sd = means.std(axis=0) + 1e-9

    profiles, support = {}, {}
    for index, category in enumerate(categories):
        member = ((bits >> np.uint64(index)) & np.uint64(1)).astype(bool)
        profiles[category] = ((means[member].mean(axis=0) - national_mean)
                              / national_sd).tolist()
        support[category] = {"cells": int(member.sum()),
                             "images": int(selected_counts[member].sum())}

    # Existing per-direction scalar diagnostics accompany the descriptive means.
    direction_scalars, scalar_files = {}, []
    for direction in range(1, 257):
        path = BASE / f"direction_atlas/per_direction/d{direction:03}.json"
        direction_scalars[str(direction)] = json.loads(path.read_text())["scalars"]
        scalar_files.append(file_record(path))
    legends = json.loads(legend_path.read_text())["biogeo_12"]
    payload = {
        "schema_version": 1,
        "description": "All entries of the existing biogeo_12 q1_axis_profiles calculation; no new inferential test.",
        "layer": "biogeo_12",
        "categories": categories,
        "category_names": legends["names"],
        "direction_indexing": "profiles[category][d-1] is direction d, for d=1..256",
        "formula": "cm_i = float32(float64(sums_i) / count_i); mu = mean_i(cm_i); sd = std_i(cm_i, ddof=0) + 1e-9; z_category,d = (mean_{i in category}(cm_i,d) - mu_d) / sd_d",
        "selection": "Existing 1-km lattice cells with count >= 20, coverage bit 63 set in biogeo_12 membership, and finite values in all 256 cell means. Category membership is the existing rasterized cell-centre bit; no new spatial join.",
        "weighting": "Each observed covered cell has equal weight. No eigenvalue weighting, image-count weighting, source reweighting or seasonal adjustment enters these univariate z-profiles.",
        "units": "Standard deviations of the covered observed-cell mean scores; these are not image scores, effect-size significance tests or variance-explained percentages.",
        "covered_cells": int(len(means)),
        "images_in_covered_cells": int(selected_counts.sum()),
        "category_support": support,
        "covered_cell_mean": national_mean.tolist(),
        "covered_cell_sd_with_epsilon": national_sd.tolist(),
        "profiles": profiles,
        "direction_scalars": direction_scalars,
        "inputs": [file_record(path) for path in
                   (counts_path, sums_path, membership_path, legend_path, tests_path)],
        "direction_scalar_inputs": scalar_files,
        "extractor": file_record(Path(__file__).resolve()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(output.resolve()), "categories": len(categories),
                      "directions": means.shape[1], "covered_cells": len(means)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    export(parser.parse_args().output)
