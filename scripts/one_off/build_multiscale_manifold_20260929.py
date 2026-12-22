#!/usr/bin/env python3
"""Publish a scale-adaptive view of the accepted v2 place profiles.

The browser payload is a linear sketch of all 1,024 retained sparse-atom
directions. The sketch is used only for display; this builder measures its
distance fidelity against the complete place profiles before publishing it.
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925"
OUT = BASE / "campaign_findings_20260927/manifold"
ATLAS = BASE / "direction_atlas_r1024/cell_means.npz"
CELLS = ROOT / "v2/partition/cells.parquet"
CITIES = BASE / "spatial_regions_adaptive/major_city_catalog.json"
SEED = 20260929


def pair_rho(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, count: int = 30000) -> float:
    i = rng.integers(len(a), size=count)
    j = rng.integers(len(a), size=count)
    return float(spearmanr(np.linalg.norm(a[i] - a[j], axis=1),
                           np.linalg.norm(b[i] - b[j], axis=1)).statistic)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(ATLAS)
    x = z["cell_means"].T.astype(np.float32)
    ids = z["cell_id"]
    support = z["cell_n"].astype(np.uint32)
    assert x.shape == (len(ids), 1024)
    assert np.isfinite(x).all()
    cells = pd.read_parquet(CELLS, columns=["cell_id", "cx", "cy", "size_m"])
    geo = cells.set_index("cell_id").reindex(ids)
    assert geo.notna().all().all() and geo.index.is_unique

    # Orthonormal direction scores keep the native Euclidean distance inside
    # the measured 1,024-direction subspace. Do not weight by eigenvalues again.
    pca = PCA(n_components=128, svd_solver="randomized", random_state=SEED,
              n_oversamples=32, iterated_power=3)
    sketch = pca.fit_transform(x).astype(np.float32)
    rng = np.random.default_rng(SEED)
    city = json.loads(CITIES.read_text())["cities"]
    zh = next(c for c in city if c["name"] == "Zürich")
    dx = np.abs(geo.cx.to_numpy() - zh["center_e_km"] * 1000)
    dy = np.abs(geo.cy.to_numpy() - zh["center_n_km"] * 1000)
    validation = {
        "input": str(ATLAS.relative_to(ROOT)),
        "geometry": str(CELLS.relative_to(ROOT)),
        "metric": "Euclidean distance of the complete 1,024 orthonormal sparse-atom direction scores; no second eigenvalue weighting",
        "sketch": "128-component PCA of all available adaptive place profiles, for browser delivery only",
        "seed": SEED,
        "cells": len(ids),
        "sketch_variance_fraction": float(pca.explained_variance_ratio_.sum()),
        "distances": {},
    }
    for label, mask in (("national", np.ones(len(x), bool)),
                        *((f"zurich_{km}km", (dx < km * 500) & (dy < km * 500))
                          for km in (15, 10, 5))):
        a, b = x[mask], sketch[mask]
        local = PCA(n_components=3, random_state=SEED).fit_transform(b)
        validation["distances"][label] = {
            "cells": len(a),
            "sketch_vs_full_spearman": pair_rho(a, b, rng),
            "local_three_colour_coordinates_vs_full_spearman": pair_rho(a, local, rng),
        }
    city_checks = []
    for place in city:
        half = 2500
        mask = (np.abs(geo.cx.to_numpy() - place["center_e_km"] * 1000) < half) & \
               (np.abs(geo.cy.to_numpy() - place["center_n_km"] * 1000) < half)
        a, b = x[mask], sketch[mask]
        local = PCA(n_components=3, random_state=SEED).fit_transform(b)
        city_checks.append({"name": place["name"], "cells": len(a),
                            "three_colour_coordinates_vs_full_spearman": pair_rho(a, local, rng, 6000)})
    rho = np.array([r["three_colour_coordinates_vs_full_spearman"] for r in city_checks])
    validation["city_5km_sweep"] = {
        "note": "Every city in the existing 55-city roster; full 1,024-score place distance versus local three-coordinate PCA distance before perceptual colour mapping. Small views can have few observed cells.",
        "min": float(rho.min()), "median": float(np.median(rho)), "max": float(rho.max()),
        "cities": city_checks,
    }
    # Array layout is explicit and little-endian for DataView in the browser.
    # Eight direction readouts make a clicked colour inspectable without
    # exporting every original 1,024-score profile to the public page.
    national_mean = x.mean(axis=0)
    standout = np.abs(x - national_mean)
    top = np.argpartition(standout, -8, axis=1)[:, -8:]
    top = np.take_along_axis(top, np.argsort(
        -np.take_along_axis(standout, top, axis=1), axis=1), axis=1)
    top_value = np.take_along_axis(x, top, axis=1).astype(np.float32)
    payload = OUT / "places.bin"
    with payload.open("wb") as f:
        f.write(b"MV2B")
        f.write(struct.pack("<III", len(ids), sketch.shape[1], 8))
        for col in (geo.cx, geo.cy, geo.size_m):
            f.write(col.to_numpy(np.float32).astype("<f4", copy=False).tobytes())
        f.write(support.astype("<u4", copy=False).tobytes())
        f.write(sketch.astype("<f4", copy=False).tobytes())
        f.write(top.astype("<u2", copy=False).tobytes())
        f.write(top_value.astype("<f4", copy=False).tobytes())
    assert payload.stat().st_size < 25 * 1024 * 1024
    (OUT / "cities.json").write_text(json.dumps([
        {"name": c["name"], "e": c["center_e_km"] * 1000,
         "n": c["center_n_km"] * 1000} for c in city
    ], ensure_ascii=False))
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    for name, dest in (("manifold_v2.html", "index.html"),
                       ("manifold_map_v2.html", "map.html"),
                       ("manifold_v2.js", "app.js")):
        shutil.copy2(Path(__file__).with_name(name), OUT / dest)
    # Optional measured geographic-predictability height. Keep its six
    # neighbour extents inspectable; do not choose one as a scientific cutoff.
    loc_dir = BASE / "localizability_v2_pilot_20260929"
    loc = np.load(loc_dir / "scores.npz")
    assert np.array_equal(loc["cell_id"], ids), "Localizability/place-cell identity mismatch"
    assert np.array_equal(loc["k"], [32, 64, 128, 256, 512, 1024])
    advantages = np.ascontiguousarray(loc["advantage"][:, :, 0], dtype="<f4")
    effective = np.ascontiguousarray(loc["effective_support"], dtype="<f4")
    assert advantages.shape == effective.shape == (len(ids), 6) and np.isfinite(advantages).all()
    with (OUT / "localizability.bin").open("wb") as f:
        f.write(b"LV2A")
        f.write(struct.pack("<II", len(ids), 6))
        f.write(advantages.tobytes())
        f.write(effective.tobytes())
    (OUT / "localizability-pilot.json").write_text(json.dumps({
        "status": "exploratory; not certified as a geographic identity or source-invariant label",
        "summary": json.loads((loc_dir / "summary.json").read_text()),
        "validation": json.loads((loc_dir / "validation.json").read_text()),
    }, indent=2))
    shutil.copy2(loc_dir / "overview.png", OUT / "localizability-overview.png")
    recurrence_dir = BASE / "visual_recurrence_v2_pilot_20260929"
    rec = np.load(recurrence_dir / "scores.npz")
    assert np.array_equal(rec["cell_id"], ids), "Visual recurrence/place-cell identity mismatch"
    assert np.array_equal(rec["radii_m"], [20000, 50000, 100000, 150000])
    assert np.array_equal(rec["ranks"], [1, 5, 20])
    with (OUT / "visual_recurrence.bin").open("wb") as f:
        f.write(b"VR2A")
        f.write(struct.pack("<III", len(ids), 4, 3))
        for key, dtype in (("visual_distance", "<f4"),
                           ("different_source_visual_distance", "<f4"),
                           ("analogue_index", "<i4")):
            f.write(np.ascontiguousarray(rec[key], dtype=dtype).tobytes())
        f.write(np.ascontiguousarray(np.load(recurrence_dir / "distinctiveness_percentile.npy"), dtype="<f4").tobytes())
    (OUT / "visual_recurrence-pilot.json").write_text(json.dumps({
        "status": "exploratory visual recurrence, not a validated semantic-match or homogenization threshold",
        "summary": json.loads((recurrence_dir / "summary.json").read_text()),
    }, indent=2))
    print(json.dumps(validation, indent=2))
    print(f"Wrote {payload}: {payload.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
