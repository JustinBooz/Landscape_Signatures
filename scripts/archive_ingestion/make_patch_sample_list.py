#!/usr/bin/env python
"""Generate the Layer-B stratified uid list (PATCH_FULL_SAMPLE) for full-grid
patch-token persistence.

Runs AFTER build_corrected_manifest (needs the v2 manifest for strata). Draws a
seeded, stratified sample of image uids — stratified jointly over source x
5 km spatial block (proportional, min 1 per occupied stratum) so the sample
covers all providers and the whole country rather than the road-density mode.

Output: a text file of `sample_key::image_type` uids (the PTL uid convention),
consumed by the extractors via env PATCH_FULL_SAMPLE=<path>. Layer B rows are
captured live for shards extracted after the list exists; earlier shards get
them via the backfill pass (_run_patch_backfill.sh re-extraction).

Usage:
  python make_patch_sample_list.py --variant 7b_v2 --n 200000 \
      --out training_data_v2_7b/patch_full_sample_uids.txt [--seed 0]
"""
import os, sys, argparse
os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import patch_token_layers as PTL

GP = "/home/jubooz/landscape_signatures/graph_pipeline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-m", type=float, default=5000.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    sub = {"7b_v2": "outputs_v2_7b", "aim_v2": "outputs_v2_aim",
           "vjepa2_v2": "outputs_v2_vjepa2"}[a.variant]
    ms = os.environ.get("V2_MILESTONE", "").strip()
    if ms and ms not in ("", "M1"):
        sub = f"{sub}_{ms}"
    man_path = os.path.join(GP, sub, "manifest.parquet")
    if not os.path.exists(man_path):
        raise SystemExit(f"v2 manifest not found: {man_path} — run build_corrected_manifest first "
                         f"(Layer B waits for the manifest; Layer A flows regardless).")
    marker = os.path.join(GP, sub, "V2_ALIGNMENT_ATTESTED.marker")
    if not os.path.exists(marker):
        raise SystemExit(f"manifest not attested ({marker} missing) — refuse to sample from it.")
    man = pd.read_parquet(man_path, columns=["sample_key", "image_type", "source",
                                             "lv95_easting", "lv95_northing"])
    df_sample = stratified(man, a.n, a.seed, a.block_m)
    uids = [PTL.uid_for(k, t) for k, t in zip(df_sample["sample_key"], df_sample["image_type"])]
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(uids) + "\n")
    os.replace(tmp, a.out)
    print(f"wrote {len(uids):,} uids -> {a.out}")
    print(df_sample["source"].value_counts().to_string())
    print(f"strata: {df_sample['_stratum'].nunique():,} occupied (source x {a.block_m/1000:.0f}km block)")


def stratified(man, n, seed, block_m):
    rng = np.random.RandomState(seed)
    bx = (man["lv95_easting"].to_numpy() // block_m).astype(np.int64)
    by = (man["lv95_northing"].to_numpy() // block_m).astype(np.int64)
    man = man.assign(_stratum=man["source"].astype(str) + "|" + bx.astype(str) + "|" + by.astype(str))
    sizes = man.groupby("_stratum").size()
    # proportional allocation with a floor of 1 per occupied stratum
    alloc = np.maximum(1, np.floor(sizes / sizes.sum() * n).astype(int))
    picks = []
    for stratum, k in alloc.items():
        idx = man.index[man["_stratum"] == stratum]
        take = min(int(k), len(idx))
        picks.append(rng.choice(idx, take, replace=False))
    out = man.loc[np.concatenate(picks)]
    if len(out) > n:                      # trim overflow deterministically
        out = out.sample(n, random_state=seed)
    elif len(out) < n:                    # floor rounding under-allocates: top up
        rest = man.index.difference(out.index)
        extra = rng.choice(rest, min(n - len(out), len(rest)), replace=False)
        out = pd.concat([out, man.loc[extra]])
    return out


def selftest():
    rng = np.random.RandomState(0)
    n = 5000
    man = pd.DataFrame({
        "sample_key": [f"k{i}" for i in range(n)],
        "image_type": rng.choice(["img1", "img2"], n),
        "source": rng.choice(["google", "apple", "mapillary_sequence"], n, p=[0.5, 0.3, 0.2]),
        "lv95_easting": rng.uniform(2.48e6, 2.83e6, n),
        "lv95_northing": rng.uniform(1.07e6, 1.30e6, n),
    })
    s = stratified(man, 500, 0, 50_000.0)
    assert len(s) == 500, len(s)
    # every source present, proportions roughly preserved (±10 pts)
    props = s["source"].value_counts(normalize=True)
    for src, p in [("google", .5), ("apple", .3), ("mapillary_sequence", .2)]:
        assert abs(props.get(src, 0) - p) < 0.10, (src, props.get(src, 0))
    # determinism
    s2 = stratified(man, 500, 0, 50_000.0)
    assert list(s.index) == list(s2.index)
    u = PTL.uid_for("k1", "img1")
    assert "::" in u
    print("[selftest] PASS (stratified proportions, determinism, uid format)")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
