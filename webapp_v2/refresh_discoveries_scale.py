"""Measure the spread of the same frozen directions at three geographic scales.

This is a presentation receipt for Discoveries. It does not fit axes, change
photograph scores, change the geographic estimator, or select new cutoffs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from findings_current_assets import MODEL


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"
DEST = STAGE / "discoveries/assets"
SOURCE = Path("/media/jubooz/DISK_4/multilevel_maps_500m_20261009")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    figures_path = DEST / "FIGURES.json"
    figures = json.loads(figures_path.read_text())
    assert figures["model"] == MODEL
    cells = pd.read_parquet(SOURCE / "cells.parquet", columns=["e", "n"])
    scores = np.load(SOURCE / "observed.npy", mmap_mode="r")
    assert scores.shape == (len(cells), 2112)
    scopes = {}
    for row in figures["rankings"]:
        if row["id"] not in ("national", "zurich15", "zurich5"):
            continue
        if row["centre"] is None:
            index = np.arange(len(cells))
        else:
            east, north = row["centre"]
            radius = row["width_m"] / 2
            index = np.flatnonzero((np.abs(cells.e-east) < radius) &
                                   (np.abs(cells.n-north) < radius))
        assert len(index) == row["areas"]
        directions = {}
        for axis in (3, 4):
            values = np.asarray(scores[index, axis-1], dtype=np.float64)
            variance = float(values.var())
            share = variance / row["total_variance"]
            recorded = next((item["share"] for item in row["axes"] if item["axis"] == axis), None)
            if recorded is not None:
                assert np.isclose(share, recorded, rtol=1e-5)
            directions[str(axis)] = {"mean": float(values.mean()),
                                     "std": float(np.sqrt(variance)),
                                     "variance": variance,
                                     "share_of_all_2112_directions": share}
        scopes[row["id"]] = {"label": row["name"], "occupied_500m_areas": len(index),
                             "centre_lv95": row["centre"], "width_m": row["width_m"],
                             "directions": directions}
    assert list(scopes) == ["national", "zurich15", "zurich5"]
    receipt = {"schema": "discoveries-scale-spread-v1", "model": MODEL,
               "source_figures_sha256": sha(figures_path),
               "source_identity_sha256": sha(SOURCE / "identity.json"),
               "statistic": "Population standard deviation of frozen observed direction scores, with one equal-weight observation per occupied 500 m area. Variance share divides its square by the total variance of all 2,112 directions in that same extent.",
               "display": "Each chart bar spans plus/minus one standard deviation around its own mean. Every bar in all three panels uses one common numerical score scale. Bar colours distinguish direction identity only. The underlying scores do not change with the map extent.",
               "scopes": scopes}
    (DEST / "SCALE_SPREAD.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({name: {axis: {"std": round(item["std"], 4),
                                    "share": round(item["share_of_all_2112_directions"], 4)}
                             for axis, item in scope["directions"].items()}
                      for name, scope in scopes.items()}, indent=2))


if __name__ == "__main__":
    main()
