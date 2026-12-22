#!/usr/bin/env python3
"""Compare photographed F3-L directions across the t08 and t05 fits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
OLD = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(base):
    receipt = json.loads((base / "complete.json").read_text())
    assert receipt["complete"]
    for name, digest in receipt["products"].items():
        assert sha(base / name) == digest
    panel = base / "common_panel"
    scored = json.loads((panel / "complete.json").read_text())
    assert scored["complete"]
    for name, digest in scored["products"].items():
        assert sha(panel / name) == digest
    report = json.loads((base / "discovery_report.json").read_text())
    with np.load(base / "iso_axes.npz") as object_:
        basis = object_["basis"][:, :report["K"]]
    pool = pd.read_parquet(panel / "pool.parquet")
    scores = np.load(panel / "iso.npy", mmap_mode="r")[:, :report["K"]]
    return report, basis, pool, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", choices=["full", "prefix5"], default="full")
    args = parser.parse_args()
    new_base = GP / "outputs_v2_vitl_iso" / ("f3_landscape_content_t05_n05_20260924" if args.new == "full" else "f3_landscape_content_t05_prefix5_20260924") / "iso"
    output = new_base / "threshold_comparison.json"
    old, a, p, x = load(OLD)
    new, b, q, y = load(new_base)
    assert p.image_uid.equals(q.image_uid)
    assert p.fold.equals(q.fold)
    keep = (p.fold.isin([2, 3]) & q.landscape_fit_eligible &
            ~p.in_discovery_population & ~q.in_discovery_population).to_numpy()
    assert keep.sum() > 1000
    norm_a = np.linalg.norm(a, axis=0)
    norm_b = np.linalg.norm(b, axis=0)
    cosine = (a.T @ b) / norm_a[:, None] / norm_b[None, :]
    old_idx, new_idx = linear_sum_assignment(-np.abs(cosine))
    matches = []
    for i, j in zip(old_idx, new_idx):
        u, v = np.asarray(x[keep, i]), np.asarray(y[keep, j])
        valid = np.isfinite(u) & np.isfinite(v)
        matches.append(dict(t08_axis=int(i), t05_axis=int(j),
            basis_cosine=float(cosine[i, j]),
            score_pearson=float(np.corrcoef(u[valid], v[valid])[0, 1]),
            test_rows=int(valid.sum())))
    candidates = []
    for axis in (2, 3, 4):
        assigned = next((item for item in matches if item["t08_axis"] == axis), None)
        nearest = int(np.abs(cosine[axis]).argmax())
        u, v = np.asarray(x[keep, axis]), np.asarray(y[keep, nearest])
        valid = np.isfinite(u) & np.isfinite(v)
        candidates.append(dict(t08_axis=axis, nearest_t05_axis=nearest,
            nearest_basis_cosine=float(cosine[axis, nearest]),
            nearest_score_pearson=float(np.corrcoef(u[valid], v[valid])[0, 1]),
            assigned_t05_axis=assigned["t05_axis"] if assigned else None,
            test_rows=int(valid.sum())))
    result = dict(complete=True, t08_k=old["K"], t05_k=new["K"],
        test_pool_rows=int(keep.sum()), assignments=sorted(matches, key=lambda d: d["t08_axis"]),
        candidates=candidates,
        inputs={str(path): sha(path) for path in (OLD / "complete.json", new_base / "complete.json",
            OLD / "common_panel/complete.json", new_base / "common_panel/complete.json")},
        script_sha256=sha(__file__),
        scope="Numerical basis/held-out score correspondence, not a photographic or landscape certificate.")
    if output.exists():
        assert json.loads(output.read_text()) == result
    else:
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("t08_k", "t05_k", "test_pool_rows", "candidates")}, indent=2))


if __name__ == "__main__":
    main()
