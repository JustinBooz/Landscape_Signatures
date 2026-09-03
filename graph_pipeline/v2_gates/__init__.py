"""v2_gates — the G1–G5 gate scorer + decision layer (WSF_READINESS M4/B9; D15).

Shared constants and small helpers for the package. The heavy lifting lives in:

  holdout.py        — dev/holdout/buffer masks from the COMMITTED confirmatory holdout
                      artifact (PREREGISTRATION.md §5; h3 uint64-vs-str safe).
  transfer_axes.py  — the G2 transfer route: per-axis ridge refit on v1 reproducing the
                      registered axis scores at corr >= 0.999 (HARD GATE), persisted
                      scorers, streamed application to the v2 mmap.
  score_gates.py    — G1/G2/G3-M1/G4/G5 scoring at the realized M1 marginal, holdout-
                      aware, with --validate-v1 reproducing the committed o2 numbers.
  decision_table.py — the D15 pass/fail/partial -> ACTION emitter with the machine-
                      enforced HALT row (writes WSF_HALT.json + nonzero exit).

Everything here is generation-scoped: gate outputs are written ONLY under a v2 outputs
dir (`outputs_v2_*/gates/`); registered v1 artifacts under graph_pipeline/outputs* are
READ-ONLY inputs. All thresholds below are transcribed from v2/PREREGISTRATION.md §0–§4
(registered 2026-07-14, amended 2026-07-15 pre-launch) — do NOT edit them here without a
dated PREREG_AMENDMENTS.md entry.
"""
from __future__ import annotations

import os

import numpy as np

REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")
GRAPH_DIR = os.path.join(REPO, "graph_pipeline")

# Variant -> outputs dir / native dim (mirrors graph_pipeline/config.py::_VARIANT_CONFIG;
# config wins when importable — see load_config()). AIM NOTE: aim_v2's tag string
# "native4096" COLLIDES with 7b's — disambiguate by VARIANT everywhere, never by tag.
VARIANT_OUT = {
    "7b": "outputs",
    "vith16plus": "outputs_vith16plus",
    "vjepa2": "outputs_vjepa2",
    "7b_v2": "outputs_v2_7b",
    "aim_v2": "outputs_v2_aim",
    "vjepa2_v2": "outputs_v2_vjepa2",
}
NATIVE_DIM = {
    "7b": 4096, "vith16plus": 1280, "vjepa2": 1664,
    "7b_v2": 4096, "aim_v2": 4096, "vjepa2_v2": 1664,
}
# v1 canonical output dirs hold REGISTERED artifacts — never write gate outputs there.
V1_OUTPUT_DIRS = tuple(
    os.path.join(GRAPH_DIR, VARIANT_OUT[v]) for v in ("7b", "vith16plus", "vjepa2"))


def out_dir(variant: str) -> str:
    if variant not in VARIANT_OUT:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANT_OUT)}")
    return os.path.join(GRAPH_DIR, VARIANT_OUT[variant])


def native_dim(variant: str) -> int:
    if variant not in NATIVE_DIM:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(NATIVE_DIM)}")
    return NATIVE_DIM[variant]


def load_config(variant: str):
    """graph_pipeline/config.py loaded by explicit file path FOR `variant`, or None.

    config.py is an env-keyed singleton; loading it under a private module name with
    LANDSCAPE_VARIANT temporarily set gives a variant-scoped view without polluting
    sys.modules['config'] (the io.py C16 shadowing lesson)."""
    import importlib.util
    cfg_path = os.path.join(GRAPH_DIR, "config.py")
    if not os.path.isfile(cfg_path):
        return None
    prev = os.environ.get("LANDSCAPE_VARIANT")
    os.environ["LANDSCAPE_VARIANT"] = variant
    try:
        spec = importlib.util.spec_from_file_location(f"_v2gates_config_{variant}", cfg_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev is None:
            os.environ.pop("LANDSCAPE_VARIANT", None)
        else:
            os.environ["LANDSCAPE_VARIANT"] = prev


def gates_out_dir(variant: str, override: str | None = None) -> str:
    """Directory gate outputs are written to — REFUSES the registered v1 dirs.

    Default: <variant outputs dir>/gates. Any override must also not resolve into a
    v1 canonical outputs dir (fail loudly, never warn)."""
    d = override or os.path.join(out_dir(variant), "gates")
    rd = os.path.realpath(d)
    for v1d in V1_OUTPUT_DIRS:
        v1r = os.path.realpath(v1d)
        if rd == v1r or rd.startswith(v1r + os.sep):
            raise RuntimeError(
                f"refusing to write gate outputs into the registered v1 outputs dir: {d} "
                f"(under {v1d}). Gate outputs belong in outputs_v2_*/gates/ — pass an "
                f"--out-dir outside graph_pipeline/outputs*.")
    os.makedirs(rd, exist_ok=True)
    return rd


# ---------------------------------------------------------------------------
# Registered constants (v2/PREREGISTRATION.md — transcribed, do not edit here)
# ---------------------------------------------------------------------------
DOM_LOCK = 0.60           # "provider-locked" iff dom_frac >= 0.60 at M1 composition (§0)
CHANCE_BAND_TVD = 0.15    # a v1 pole is "chance-band"/source-blind iff TVD < 0.15 (G3)
PROVIDERS_V1 = ("google", "apple", "bing", "mapillary_sequence", "mapillary_pano")
PROVIDERS_M1 = ("google", "apple", "mapillary_sequence", "mapillary_pano")  # bing struck (D3)

# Named structures (G2/G4 sub-clauses; §2). Bing-named are STRUCK (D3); seq-named move to
# the §3 seq-residual clause (reported with attribution, never pass/fail).
G2_NAMED_UNLOCK = {
    "mcca": ("axis01+", "axis02-", ),
    "ica": ("ica22+", "ica23+", "ica03+"),
}
# full per-provider registration for reporting:
G2_NAMED_GOOGLE = ("axis01+", "axis02-", "ica22+", "ica23+")
G2_NAMED_APPLE = ("axis02+", "ica03+")
NAMED_STRUCK_BING = ("axis16-", "aa34", "aa42")
NAMED_SEQ_CLAUSE = ("axis11+", "ica24+", "ica23-", "aa05", "aa06", "aa36")
G4_NAMED_UNLOCK = ()  # "named google/apple archetypes must unlock" — none singled out
                      # beyond the struck/seq lists in the registered text; the family
                      # count rule carries G4.

# Gate thresholds (§2). Values are the REGISTERED pass bars.
G1 = {
    "mean_tvd_max": 0.17,            # both families
    "mean_tvd_chance_band": 0.13,
    "mean_dom_frac_max": 0.50,       # spatial-chance mean 0.471
    "locked_poles_max": 8,           # per family, of 64
    "locked_poles_chance_band": 4,
}
G2 = {
    "unlock_dom_max": 0.60,          # named pole unlocks iff dom_frac < 0.60 AND tvd < 0.20
    "unlock_tvd_max": 0.20,
    "fraction_unlock_min": 2.0 / 3.0,  # of all non-bing non-seq v1-locked poles per family
}
G3 = {
    "locked_max_mcca": 23,           # recomputed v1 counts are the actual bar at scoring
    "locked_max_ica": 29,            # time (M1 footprint); these are the registered v1 refs
    "chance_band_tvd": CHANCE_BAND_TVD,
}
G4 = {
    "locked_max": 6,                 # of 48
    "locked_chance_band": 2,
}
G5 = {
    "locked_frac_max": 0.40,
    "locked_frac_strong": 0.20,
    "ami_source_max": 0.18,
    "ami_source_strong": 0.08,
    "nonseq_locked_max": 11,         # 33 post-bing-strike -> <= 11 (>= 2/3 drop)
    "spatial_floor_ami": 0.0237,     # o2b spatial-null AMI (calibration, reported)
}
# v1 baselines as registered (§1) — the recomputed-at-M1-footprint values are the
# operative baselines at scoring time; these registered numbers anchor the report.
V1_BASELINES = {
    "mcca": {"mean_dom_frac": 0.556, "mean_tvd": 0.341, "locked": 23},
    "ica": {"mean_dom_frac": 0.615, "mean_tvd": 0.317, "locked": 29},
    "archetype": {"mean_dom_frac": 0.601, "mean_tvd": 0.407, "locked": 20},
    "leiden": {"mean_dom_frac": 0.858, "mean_tvd": 0.633, "locked": 98, "n": 116,
               "ami_source": 0.3407, "locked_nonseq_postbing": 33, "seq_dominated": 61},
}


# ---------------------------------------------------------------------------
# Composition machinery (the exact o2/o2b conventions)
# ---------------------------------------------------------------------------
def composition_stats(counts: np.ndarray, marginal: np.ndarray):
    """Per-structure source-composition statistics, o2/o2b convention.

    counts: (n_struct, P) provider counts (NaN-source rows already dropped).
    marginal: (P,) the reference marginal (must sum to ~1).
    Returns dict of arrays: n, dom_frac, dom_idx, dom_lift, tvd, kl, norm_entropy.
    """
    counts = np.asarray(counts, dtype=np.float64)
    marginal = np.asarray(marginal, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != len(marginal):
        raise ValueError(f"counts {counts.shape} vs marginal {marginal.shape} mismatch")
    if not np.isclose(marginal.sum(), 1.0, atol=1e-6):
        raise ValueError(f"marginal does not sum to 1: {marginal.sum()}")
    tot = counts.sum(1, keepdims=True)
    safe_tot = np.where(tot == 0, 1.0, tot)
    frac = counts / safe_tot
    dom_idx = frac.argmax(1)
    dom = frac.max(1)
    lift = dom / marginal[dom_idx]
    tvd = 0.5 * np.abs(frac - marginal[None, :]).sum(1)
    P = len(marginal)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(frac > 0, frac * np.log(frac), 0.0)).sum(1) / np.log(P)
        kl = np.where(frac > 0, frac * np.log(frac / marginal[None, :]), 0.0).sum(1)
    return {
        "n": tot[:, 0].astype(np.int64), "frac": frac, "dom_idx": dom_idx,
        "dom_frac": dom, "dom_lift": lift, "tvd": tvd, "kl": kl, "norm_entropy": ent,
    }


def counts_for_members(member_rows: np.ndarray, src_idx: np.ndarray, P: int) -> np.ndarray:
    """Provider counts for one structure given member row indices into src_idx space.

    src_idx: (N,) int provider index per row, -1 = missing source (dropped)."""
    s = src_idx[member_rows]
    s = s[s >= 0]
    return np.bincount(s, minlength=P)


def counts_for_partition(labels: np.ndarray, src_idx: np.ndarray, P: int):
    """(struct_ids, counts (n_struct, P)) for a full partition labeling (labels >= 0 kept)."""
    keep = (labels >= 0) & (src_idx >= 0)
    lab = labels[keep]
    s = src_idx[keep]
    ids = np.unique(lab)
    remap = np.searchsorted(ids, lab)
    cnt = np.zeros((len(ids), P), dtype=np.int64)
    np.add.at(cnt, (remap, s), 1)
    return ids, cnt


def source_index(source: np.ndarray, providers=PROVIDERS_V1, drop=()) -> np.ndarray:
    """(N,) provider index per row in the FIXED provider order; -1 for NaN.

    drop: provider values deliberately EXCLUDED from the composition (-> -1), e.g.
    ('bing',) for the M1 footprint (D3). Any other non-NaN value outside the provider
    set is a schema violation — fail loudly."""
    import pandas as pd
    s = pd.Series(source)
    cat = pd.Categorical(s, categories=list(providers))
    idx = np.asarray(cat.codes, dtype=np.int32).copy()
    unknown = s.notna().to_numpy() & (idx < 0)
    if unknown.any():
        bad = sorted(set(s[unknown].tolist()))
        extra = [b for b in bad if b not in drop]
        if extra:
            raise ValueError(
                f"unknown source values not in provider set {providers} "
                f"(and not in drop={drop}): {extra}")
    return idx


def marginal_from_src_idx(src_idx: np.ndarray, P: int) -> np.ndarray:
    """Provider marginal over rows with a source (re-derived at scoring time — D2/§0)."""
    ok = src_idx >= 0
    if not ok.any():
        raise ValueError("no rows with a source — cannot derive a marginal")
    cnt = np.bincount(src_idx[ok], minlength=P).astype(np.float64)
    return cnt / cnt.sum()
