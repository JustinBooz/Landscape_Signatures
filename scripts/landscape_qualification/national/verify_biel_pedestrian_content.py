"""Independent small-K audit of frozen Biel Q64 content scores and matching.

This deliberately does not import the production scorer or graph engine. It reads
only the saved compact content array and selected metadata; it never replays the
network search or opens teacher archives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["target_parent", "policy", "scale_m", "k"]
ARMS = {("network", 0), ("plain_euclidean", 0)} | {("matched_control", d) for d in range(20)}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def direct_energy(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """Ordered-pair expectation by explicit broadcast, including zero diagonal."""
    target = float(np.sqrt(np.sum((x - y[None, :]) ** 2, axis=-1)).mean())
    pair = x[:, None, :] - x[None, :, :]
    spread = float(np.sqrt(np.sum(pair ** 2, axis=-1)).mean())
    return target, spread, target - 0.5 * spread


def close(actual: float, expected: float, label: str, tol: float = 2e-10) -> None:
    if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual - expected) > tol:
        raise AssertionError(f"{label}: {actual} != {expected}")


def month_index(key: str) -> int:
    date = key.split(":", 1)[1]
    return int(date[:4]) * 12 + int(date[5:7])


def audit(selection_dir: Path, content_dir: Path, score_dir: Path | None,
          protocol: Path, output: Path, metadata_only: bool = False) -> dict:
    frozen = json.loads(protocol.read_text())
    assert frozen.get("status") == "frozen_before_features"
    selection_receipt = json.loads((selection_dir / "receipt.json").read_text())
    assert sha(selection_dir / "receipt.json") == frozen["bindings"]["selection_receipt_sha256"]

    inputs = selection_receipt["inputs"]
    candidate = pd.read_parquet(inputs["four_view"]["path"],
                                columns=["parent_key", "provider", "original_splits_json"])
    candidate = candidate[candidate.provider.eq("google")]
    split = {r.parent_key: tuple(json.loads(r.original_splits_json)) for r in candidate.itertuples()}
    campaigns = pd.read_parquet(inputs["campaign_parents"]["path"],
                                columns=["source", "pano_id", "campaign_key", "original_split"])
    campaign = {r.source + ":" + r.pano_id: (r.campaign_key, r.original_split)
                for r in campaigns.itertuples()}

    targets = pd.read_parquet(selection_dir / "targets.parquet")
    target = targets.set_index("parent_key", verify_integrity=True)
    support = pd.read_parquet(selection_dir / "support.parquet")
    assert not support.duplicated(KEY).any()
    expected = support[support.status.eq("matched_20") & support.scale_m.gt(10)]
    expected_keys = set(map(tuple, expected[KEY].itertuples(index=False, name=None)))
    assert expected_keys
    selected = pd.read_parquet(selection_dir / "selections.parquet")
    support_keys = set(map(tuple, support[KEY].itertuples(index=False, name=None)))
    assert set(map(tuple, selected[KEY].itertuples(index=False, name=None))) <= support_keys
    assert selected["euclidean_m"].gt(10).all(), "guard <=10 m survived"
    assert selected.target_parent.isin(target.index).all()
    assert selected.contributor_parent.isin(split).all()
    assert selected.target_parent.isin(split).all()
    assert selected.contributor_original_split.notna().all()
    target_campaign = selected.target_parent.map({p: campaign[p][0] for p in target.index})
    contributor_campaign = selected.contributor_parent.map({p: v[0] for p, v in campaign.items()})
    contributor_split = selected.contributor_parent.map({p: v[1] for p, v in campaign.items()})
    assert selected.contributor_campaign.eq(contributor_campaign).all()
    assert selected.contributor_original_split.eq(contributor_split).all()
    assert selected.contributor_campaign.ne(target_campaign).all(), "same campaign survived"
    assert target.campaign_key.eq(pd.Series({p: campaign[p][0] for p in target.index})).all()
    assert all(v in split[p] for p, v in zip(target.index, target.original_split))
    assert all(v in split[p] for p, v in zip(selected.contributor_parent,
                                            selected.contributor_original_split))
    target_x = selected.target_parent.map(target.x)
    target_y = selected.target_parent.map(target.y)
    calculated = np.hypot(selected.x.to_numpy(np.float64) - target_x.to_numpy(np.float64),
                          selected.y.to_numpy(np.float64) - target_y.to_numpy(np.float64))
    assert np.allclose(selected.euclidean_m, calculated, atol=1e-6, rtol=0)
    months = {c: month_index(c) for c in set(target_campaign) | set(contributor_campaign)}
    adjacent = (selected.contributor_campaign.map(months).to_numpy(np.int64)
                - target_campaign.map(months).to_numpy(np.int64))
    adjacent = np.abs(adjacent) <= 1
    assert np.array_equal(selected.month_adjacent.to_numpy(bool), adjacent)
    assert not adjacent[selected.policy.eq("exclude_adjacent_month").to_numpy()].any()
    for _, q in selected.groupby(KEY + ["arm", "draw"], sort=False):
        assert q.contributor_site.nunique() == len(q), "noninjective metadata draw"
        assert q.slot.nunique() == len(q), "duplicate metadata slot"

    if metadata_only:
        result = {"status": "metadata_verified", "selected_slot_rows": len(selected),
                  "supported_score_keys": len(expected_keys),
                  "target_rows": len(targets), "feature_values_read": False,
                  "checks": ["exact identities", "recorded split and campaign", "guard >10m",
                             "adjacent-month policy", "Euclidean distances", "draw injectivity"]}
        output.mkdir(parents=True, exist_ok=True)
        (output / "metadata_verification.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    assert score_dir is not None and (score_dir / "receipt.json").exists()
    score_receipt = json.loads((score_dir / "receipt.json").read_text())
    assert score_receipt["protocol_sha256"] == sha(protocol)
    assert score_receipt["selection_receipt_sha256"] == sha(selection_dir / "receipt.json")
    scores = pd.read_parquet(score_dir / "scores.parquet")
    draw_scores = pd.read_parquet(score_dir / "draw_scores.parquet")
    scored_keys = set(map(tuple, scores[KEY].itertuples(index=False, name=None)))
    assert not scores.duplicated(KEY).any()
    assert scored_keys == expected_keys, ("score coverage", len(scored_keys), len(expected_keys))

    selected = selected.merge(expected[KEY], on=KEY, validate="many_to_one")
    idx = pd.read_parquet(content_dir / "index.parquet")
    assert not idx.parent_key.duplicated().any()
    content = np.load(content_dir / "content.npy", mmap_mode="r")
    assert content.shape == (len(idx), 1024) and content.dtype == np.float64
    lookup = dict(zip(idx.parent_key, range(len(idx))))
    assert selected.contributor_parent.isin(lookup).all()
    assert selected.target_parent.isin(lookup).all()
    group_cols = KEY + ["arm", "draw"]
    independent = []
    for k in (4, 8):
        q = selected[selected.k.eq(k)].sort_values(group_cols + ["slot"], kind="stable")
        groups = q[group_cols].drop_duplicates().reset_index(drop=True)
        assert len(q) == len(groups) * k
        assert np.array_equal(q.slot.to_numpy().reshape(-1, k),
                              np.broadcast_to(np.arange(k), (len(groups), k)))
        x_idx = q.contributor_parent.map(lookup).to_numpy(np.int64).reshape(-1, k)
        y_idx = groups.target_parent.map(lookup).to_numpy(np.int64)
        target_vals = np.empty(len(groups), np.float64)
        spread_vals = np.empty(len(groups), np.float64)
        # Explicit ordered-pair broadcast, including diagonal zeros; bounded
        # batches avoid an all-draw feature tensor or any N x N site matrix.
        batch = 64 if k == 8 else 128
        for start in range(0, len(groups), batch):
            end = min(start + batch, len(groups))
            x = np.asarray(content[x_idx[start:end]], np.float64)
            y = np.asarray(content[y_idx[start:end]], np.float64)
            target_vals[start:end] = np.sqrt(np.sum((x - y[:, None, :]) ** 2, axis=-1)).mean(axis=1)
            pair = x[:, :, None, :] - x[:, None, :, :]
            spread_vals[start:end] = np.sqrt(np.sum(pair ** 2, axis=-1)).mean(axis=(1, 2))
            if start and start % (batch * 500) == 0:
                print(f"independent direct score k={k}: {start}/{len(groups)} draws", flush=True)
        groups["target_distance_check"] = target_vals
        groups["internal_spread_check"] = spread_vals
        groups["energy_score_check"] = target_vals - 0.5 * spread_vals
        independent.append(groups)
    calc = pd.concat(independent, ignore_index=True)
    assert len(calc) == len(expected_keys) * 22
    merged = calc.merge(draw_scores, on=group_cols, how="outer", validate="one_to_one", indicator=True)
    assert merged._merge.eq("both").all(), "missing or extra saved draw score"
    max_difference = 0.0
    for metric in ("target_distance", "internal_spread", "energy_score"):
        diff = np.abs(merged[metric] - merged[metric + "_check"])
        max_difference = max(max_difference, float(diff.max()))
        assert diff.le(2e-10).all(), (metric, float(diff.max()))
    network = selected[selected.arm.eq("network")][KEY + ["slot", "contributor_campaign", "euclidean_m"]]
    controls = selected[selected.arm.eq("matched_control")]
    slot = controls.merge(network.rename(columns={"contributor_campaign": "network_campaign",
                                                   "euclidean_m": "network_euclidean_m"}),
                          on=KEY + ["slot"], validate="many_to_one")
    assert slot.contributor_campaign.eq(slot.network_campaign).all()
    limits = np.maximum(2.0, 0.05 * slot.network_euclidean_m.to_numpy(np.float64))
    assert np.all(np.abs(slot.euclidean_m.to_numpy(np.float64)
                         - slot.network_euclidean_m.to_numpy(np.float64)) <= limits + 1e-8)
    control_sizes = controls.groupby(KEY + ["draw"]).size()
    assert np.array_equal(control_sizes.to_numpy(),
                          control_sizes.index.get_level_values("k").to_numpy())
    saved_scores = scores.set_index(KEY, verify_integrity=True)
    network_calc = calc[calc.arm.eq("network")].set_index(KEY)
    plain_calc = calc[calc.arm.eq("plain_euclidean")].set_index(KEY)
    control_calc = calc[calc.arm.eq("matched_control")].groupby(KEY)[
        ["target_distance_check", "internal_spread_check", "energy_score_check"]].mean()
    for metric in ("target_distance", "internal_spread", "energy_score"):
        expected_parts = {
            "network_" + metric: network_calc[metric + "_check"],
            "plain_" + metric: plain_calc[metric + "_check"],
            "control_" + metric: control_calc[metric + "_check"],
            "delta_" + metric: control_calc[metric + "_check"] - network_calc[metric + "_check"],
        }
        for name, expected_value in expected_parts.items():
            difference = np.abs(saved_scores[name] - expected_value.reindex(saved_scores.index))
            max_difference = max(max_difference, float(difference.max()))
            assert difference.le(2e-10).all(), (name, float(difference.max()))
    independent_draws = len(calc)
    summary = pd.read_csv(score_dir / "summary.csv")
    for rec in summary.itertuples(index=False):
        q = scores[(scores.policy == rec.policy) & (scores.scale_m == rec.scale_m)
                   & (scores.k == rec.k)]
        if rec.subgroup == "discordant": q = q[q.discordant]
        assert len(q) == rec.targets
        close(float(rec.delta_mean), float(q.delta_energy_score.mean()), "summary delta mean")
        close(float(rec.delta_median), float(q.delta_energy_score.median()), "summary median")
        close(float(rec.control_mean), float(q.control_energy_score.mean()), "summary control")
        close(float(rec.network_mean), float(q.network_energy_score.mean()), "summary network")
    result = {"status": "verified", "scored_rows": len(scores),
              "matched_metadata_rows": len(expected), "independent_draws": independent_draws,
              "selected_slot_rows_checked": len(selected), "all_scored_equal_supported": True,
              "failed_and_diagnostic_rows_unscored": True,
              "max_numeric_tolerance": 2e-10, "maximum_observed_absolute_difference": max_difference,
              "note": "Q64 four-view content control only; no network replay or teacher archive read"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("selection_dir", "content_dir", "score_dir", "protocol", "output"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path,
                        required=name not in ("score_dir", "content_dir"))
    ap.add_argument("--metadata-only", action="store_true")
    print(json.dumps(audit(**vars(ap.parse_args())), indent=2))
