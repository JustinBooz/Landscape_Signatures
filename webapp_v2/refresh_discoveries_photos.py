"""Choose high-support exterior panoramas for the Discoveries illustrations.

This only changes the illustrated photographs. Direction fits, scores, word
associations, and the full direction-profile page remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from direction_profiles import MODEL, WORK


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"
PROFILES = STAGE / "atlas/direction-profiles/profiles.json"
OUTPUT = STAGE / "discoveries/photo_examples.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    profiles = json.loads(PROFILES.read_text())
    assert profiles["meta"]["model"] == MODEL
    frames_path = WORK / "frames.parquet"
    sample_path = WORK / "sample.npz"
    frames = pd.read_parquet(frames_path, columns=["capture_id", "n_usable"])
    support = frames.groupby("capture_id").n_usable.agg(["min", "mean", "count"])
    available = np.array(sorted(int(x) for x in profiles["panoramas"]), dtype=np.int64)
    quality = support.loc[available]
    # At least 50 of 64 admitted patches in every original view, and at
    # least 55 on average. This screens obvious partial interiors while
    # preserving the exact frozen-model score and the original panorama.
    eligible = available[(quality["count"].to_numpy() == 4) &
                         (quality["min"].to_numpy() >= 50) &
                         (quality["mean"].to_numpy() >= 55)]
    sample = np.load(sample_path)
    ids, scores = sample["capture_id"], sample["scores"]
    lookup = {int(c): i for i, c in enumerate(ids)}
    assert all(int(c) in lookup for c in available)
    result = {"schema": "discoveries-photo-examples-v1", "model": MODEL,
              "source": {"profiles_sha256": sha(PROFILES),
                         "frames_sha256": sha(frames_path),
                         "sample_sha256": sha(sample_path)},
              "selection": "Among the published exact-capture, complete four-view panoramas, require at least 50 of 64 retained exterior patches in every view and at least 55 on average. Then take the three lowest and three highest unchanged capture-mean scores for each featured direction, breaking ties by capture ID. This is a display-quality screen, not an axis-validity test.",
              "candidate_panoramas": len(available), "eligible_panoramas": len(eligible),
              "directions": {}}
    for axis in (3, 4):
        values = np.array([float(scores[lookup[int(c)], axis - 1]) for c in eligible])
        order = np.lexsort((eligible, values))
        sorted_all = np.sort(scores[:, axis - 1])
        poles = {}
        for pole, indices in (("low", order[:3]), ("high", order[-3:][::-1])):
            records = []
            for index in indices:
                capture = int(eligible[index]); value = float(values[index])
                lo = np.searchsorted(sorted_all, value, side="left")
                hi = np.searchsorted(sorted_all, value, side="right")
                pano = profiles["panoramas"][str(capture)]
                path = STAGE / "atlas/direction-profiles" / pano["file"]
                assert path.exists() and sha(path) == pano["image_sha256"]
                records.append({"capture_id": capture, "score": value,
                                "sample_percentile": float(100 * (lo + hi) / (2 * len(sorted_all))),
                                "minimum_retained_patches": int(quality.loc[capture, "min"]),
                                "mean_retained_patches": float(quality.loc[capture, "mean"]),
                                "image_sha256": pano["image_sha256"]})
            poles[pole] = records
        result["directions"][str(axis)] = poles
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"eligible": len(eligible), "selections": {
        a: {p: [r["capture_id"] for r in records] for p, records in poles.items()}
        for a, poles in result["directions"].items()}}, indent=2))


if __name__ == "__main__":
    main()
