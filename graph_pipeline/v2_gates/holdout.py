#!/usr/bin/env python
"""v2_gates.holdout — dev/holdout/buffer masks from the committed confirmatory holdout.

Consumes the COMMITTED artifact `confirmatory_holdout_r6.json` (generated 2026-07-15 by
scripts/one_off/make_confirmatory_holdout.py, seed 0, before any v2 embedding existed —
PREREGISTRATION.md §5) and reproduces its membership rule EXACTLY:

    holdout = row's H3 r6 cell in holdout_cells_r6
    buffer  = not holdout AND row's H3 r7 cell in (buffer_cells_r7 UNION r7-children of
              the holdout r6 cells)     # children included: H3 children do NOT tile
                                        # their parent (the ~0.7% leak the generator
                                        # itself sealed — amendment #2d)
    dev     = everything else

Discipline: during v2 development every gate statistic is computed on the DEV partition
only (`--holdout exclude`); one confirmatory full-data pass runs after the logged freeze.

h3 key pitfall (CLAUDE.md / WSF WP5): H3 cell ids circulate BOTH as 15-hex-char strings
(the committed artifact, python-h3 v4) and as uint64 ints (webapp unit keys). Everything
here normalizes to the canonical lowercase-hex STRING form via normalize_cell().

Preferred fast path: the WP1 v2 manifests carry a per-row `spatial_split` column
(∈ {dev, holdout, buffer}) computed from the same artifact at manifest-build time —
split_labels_for_manifest() uses it when present and only falls back to computing cells
from lat/lon (v1 manifests) otherwise.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import GRAPH_DIR

DEFAULT_HOLDOUT_JSON = os.path.join(
    GRAPH_DIR, "outputs", "crop_audit", "confirmatory_holdout_r6.json")
SPLIT_VALUES = ("dev", "holdout", "buffer")


# ---------------------------------------------------------------------------
# Cell-id normalization (uint64 <-> str)
# ---------------------------------------------------------------------------
def normalize_cell(c) -> str:
    """Canonical lowercase-hex string form of an H3 cell id (str or uint64/int)."""
    if isinstance(c, str):
        s = c.strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        try:
            v = int(s, 16)
        except ValueError as e:
            raise ValueError(f"not an H3 cell id: {c!r}") from e
        return format(v, "x")
    if isinstance(c, (int, np.integer)):
        v = int(c)
        if v <= 0:
            raise ValueError(f"not an H3 cell id: {c!r}")
        return format(v, "x")
    raise TypeError(f"unsupported H3 cell id type {type(c).__name__}: {c!r}")


def normalize_cells(cells) -> frozenset:
    return frozenset(normalize_cell(c) for c in cells)


def _h3():
    try:
        import h3
    except ImportError as e:  # loud, never a silent skip — masks would be wrong
        raise RuntimeError(
            "the h3 package is required to compute holdout masks from coordinates "
            "(conda env baukultur_vpr has it); refusing to guess the split") from e
    return h3


def _h3_api():
    """(to_cell, children) callables across h3 v3/v4 APIs (mirrors the generator)."""
    h3 = _h3()
    if hasattr(h3, "latlng_to_cell"):      # v4
        return h3.latlng_to_cell, h3.cell_to_children
    return h3.geo_to_h3, h3.h3_to_children  # v3


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------
def load_holdout(path: str = DEFAULT_HOLDOUT_JSON) -> dict:
    """Load + normalize the committed artifact. Returns a dict with:
    holdout_r6 / buffer_r7 / buffer_or_child_r7 (frozensets of canonical hex strings),
    res / buf_res / seed, and the raw metadata."""
    with open(path) as f:
        art = json.load(f)
    for key in ("holdout_cells_r6", "buffer_cells_r7", "holdout_resolution",
                "buffer_resolution", "seed"):
        if key not in art:
            raise ValueError(f"{path} is not a confirmatory-holdout artifact: missing {key!r}")
    holdout_r6 = normalize_cells(art["holdout_cells_r6"])
    buffer_r7 = normalize_cells(art["buffer_cells_r7"])
    # r7 children of the holdout r6 cells (part of the buffer by the sealed geometry).
    _, children = _h3_api()
    buf_res = int(art["buffer_resolution"])
    child = set()
    for c in holdout_r6:
        child.update(normalize_cell(x) for x in children(c, buf_res))
    return {
        "path": path,
        "res": int(art["holdout_resolution"]),
        "buf_res": buf_res,
        "seed": int(art["seed"]),
        "holdout_r6": holdout_r6,
        "buffer_r7": buffer_r7,
        "buffer_or_child_r7": frozenset(buffer_r7 | child),
        "meta": {k: v for k, v in art.items()
                 if k not in ("holdout_cells_r6", "buffer_cells_r7")},
    }


# ---------------------------------------------------------------------------
# Split computation
# ---------------------------------------------------------------------------
def split_from_latlon(lat: np.ndarray, lon: np.ndarray, art: dict,
                      nan_policy: str = "raise") -> np.ndarray:
    """Per-row split labels ('dev'/'holdout'/'buffer') replicating the generator exactly.

    nan_policy: 'raise' (default — a v2 manifest must have coords on every row) or
    'dev' (rows without coordinates cannot be in the spatial holdout; counted + labeled
    dev, matching the generator, which never assigned them a cell)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if lat.shape != lon.shape or lat.ndim != 1:
        raise ValueError(f"lat/lon shape mismatch: {lat.shape} vs {lon.shape}")
    bad = ~(np.isfinite(lat) & np.isfinite(lon))
    if bad.any():
        if nan_policy != "dev":
            raise ValueError(
                f"{int(bad.sum())} rows have non-finite lat/lon — cannot assign holdout "
                f"cells (pass nan_policy='dev' to knowingly label them dev)")
    to_cell, _ = _h3_api()
    res, buf_res = art["res"], art["buf_res"]
    hold_set = art["holdout_r6"]
    buf_set = art["buffer_or_child_r7"]
    out = np.full(len(lat), "dev", dtype=object)
    ok = np.flatnonzero(~bad)
    # cache per unique coarse coordinate? h3 calls are scalar; loop is O(N) python but
    # only runs for v1 manifests (v2 manifests carry spatial_split). ~7.2M rows => minutes.
    for i in ok:
        c6 = normalize_cell(to_cell(lat[i], lon[i], res))
        if c6 in hold_set:
            out[i] = "holdout"
            continue
        c7 = normalize_cell(to_cell(lat[i], lon[i], buf_res))
        if c7 in buf_set:
            out[i] = "buffer"
    return out.astype("U7")


def split_labels_for_manifest(manifest, holdout_json: str = DEFAULT_HOLDOUT_JSON,
                              nan_policy: str = "raise") -> np.ndarray:
    """Split labels for a manifest DataFrame — prefers the WP1 `spatial_split` column.

    manifest: pandas DataFrame with either a `spatial_split` column (v2 manifests) or
    `lat`/`lon` columns (v1 manifests; computed via h3 from the committed artifact)."""
    if "spatial_split" in manifest.columns:
        vals = manifest["spatial_split"].to_numpy()
        uniq = set(np.unique(vals.astype(str)).tolist())
        if not uniq <= set(SPLIT_VALUES):
            raise ValueError(
                f"manifest spatial_split carries unexpected values {sorted(uniq - set(SPLIT_VALUES))} "
                f"(expected subset of {SPLIT_VALUES}) — stale/foreign column; refusing")
        return vals.astype("U7")
    if not {"lat", "lon"} <= set(manifest.columns):
        raise ValueError(
            "manifest has neither a spatial_split column nor lat/lon — cannot derive the "
            "holdout split (load the manifest with columns=['lat','lon',...])")
    art = load_holdout(holdout_json)
    return split_from_latlon(manifest["lat"].to_numpy(), manifest["lon"].to_numpy(),
                             art, nan_policy=nan_policy)


def masks(split_labels: np.ndarray) -> dict:
    """{'dev': bool[N], 'holdout': ..., 'buffer': ...} from split labels."""
    return {v: (split_labels == v) for v in SPLIT_VALUES}


def scoring_mask(split_labels: np.ndarray, mode: str) -> np.ndarray:
    """The row mask gate statistics are computed on.

    mode='exclude'      -> dev rows only (the development discipline, §5)
    mode='confirmatory' -> ALL rows (the single post-freeze full-data pass)"""
    if mode == "exclude":
        return split_labels == "dev"
    if mode == "confirmatory":
        return np.ones(len(split_labels), dtype=bool)
    raise ValueError(f"holdout mode must be 'exclude' or 'confirmatory', got {mode!r}")


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import pandas as pd
    print("[selftest] holdout.py")
    art = load_holdout()
    assert len(art["holdout_r6"]) == art["meta"]["n_holdout_cells_r6"]
    assert len(art["buffer_r7"]) == art["meta"]["n_buffer_cells_r7"]
    assert art["buffer_or_child_r7"] >= art["buffer_r7"]
    # uint64 <-> str normalization roundtrip on real committed cells
    h3 = _h3()
    some = sorted(art["holdout_r6"])[:5]
    for s in some:
        as_int = int(s, 16)
        assert normalize_cell(np.uint64(as_int)) == s, (s, as_int)
        if hasattr(h3, "str_to_int"):
            assert h3.str_to_int(s) == as_int
    # membership: a point inside a holdout cell -> 'holdout'; a point inside a buffer r7
    # cell -> 'buffer'; a far dev point -> 'dev'
    if hasattr(h3, "cell_to_latlng"):
        c2ll = h3.cell_to_latlng
        parent = lambda c, r: normalize_cell(h3.cell_to_parent(c, r))
    else:
        c2ll = h3.h3_to_geo
        parent = lambda c, r: normalize_cell(h3.h3_to_parent(c, r))
    hold_cell = sorted(art["holdout_r6"])[0]
    # a buffer r7 cell whose r6 parent is NOT a holdout cell -> must label 'buffer'
    buf_only = next(c for c in sorted(art["buffer_r7"])
                    if parent(c, art["res"]) not in art["holdout_r6"])
    la_h, lo_h = c2ll(hold_cell)
    la_b, lo_b = c2ll(buf_only)
    lat = np.array([la_h, la_b, 46.5, np.nan])
    lon = np.array([lo_h, lo_b, 7.0, np.nan])
    lab = split_from_latlon(lat, lon, art, nan_policy="dev")
    assert lab[0] == "holdout", lab
    assert lab[1] == "buffer", lab
    assert lab[3] == "dev", lab
    # nan_policy=raise must raise
    try:
        split_from_latlon(lat, lon, art, nan_policy="raise")
        raise AssertionError("nan_policy='raise' did not raise")
    except ValueError:
        pass
    # manifest paths: spatial_split column wins; bad values refuse
    df = pd.DataFrame({"spatial_split": ["dev", "holdout", "buffer"]})
    assert list(split_labels_for_manifest(df)) == ["dev", "holdout", "buffer"]
    try:
        split_labels_for_manifest(pd.DataFrame({"spatial_split": ["dev", "WAT"]}))
        raise AssertionError("bad spatial_split value did not raise")
    except ValueError:
        pass
    m = masks(lab)
    assert (m["dev"] | m["holdout"] | m["buffer"]).all()
    assert int(scoring_mask(lab, "exclude").sum()) == int(m["dev"].sum())
    assert scoring_mask(lab, "confirmatory").all()
    print("[selftest] holdout.py OK "
          f"(artifact: {len(art['holdout_r6'])} r6 holdout cells, "
          f"{len(art['buffer_or_child_r7'])} buffer-or-child r7 cells)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--holdout-json", default=DEFAULT_HOLDOUT_JSON)
    ap.add_argument("--summary", action="store_true",
                    help="print the committed artifact's parameters and cell counts")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    art = load_holdout(args.holdout_json)
    print(json.dumps({k: (len(v) if isinstance(v, frozenset) else v)
                      for k, v in art.items() if k != "meta"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
