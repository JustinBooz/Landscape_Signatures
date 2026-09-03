"""
Step 22 — spatial block-bootstrap confidence intervals for the headline scalars.
================================================================================
Every headline number in the report is a point estimate (cross-backbone AMI
0.68 vs seed ceiling 0.889; CKA 0.899; pair-Spearman 0.909; STL AMI ...).
Image-level resampling would be dishonest under street-sequence spatial
autocorrelation, so this step resamples 10 km LV95 CELLS with replacement
(rigor.block_bootstrap_cells) and reports percentile CIs.

Modes
  --within            (per variant) ref-Leiden vs STL AMI; seed-ceiling AMI
                      (REF config seed0 vs seed1) when a second seed exists.
  --pair A B          cross-backbone metrics over CONFIDENT aligned rows only
                      (translated through cross_variant_alignment.parquet —
                      the F8 rule): cross AMI + per-variant seed ceilings on
                      the SAME cell draw (=> a PAIRED ceiling-minus-cross
                      difference CI: the "same algorithm, different
                      representation" gap is real iff that CI excludes 0),
                      and geometry metrics (debiased/RBF CKA, SVCCA,
                      Procrustes m2, pair-distance Spearman) on per-boot row
                      samples.

Pre-registration: config/stats_extension_preregistration.yaml
(block_bootstrap). NOT in run_pipeline.STEPS; checkpoint-driven; CPU-only.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

logger = config.setup_logging("s22_bootstrap_ci")

PREREG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "stats_extension_preregistration.yaml")
_BASE = os.path.dirname(os.path.abspath(__file__))
_V1_ALIGNMENT = os.path.join(_BASE, "outputs", "cross_variant_alignment.parquet")


def _is_v2(variant):
    return str(variant).endswith("_v2")


def _native_tag(variant, override=None):
    """Per-variant raw native tag, derived from config (WSF_READINESS B15 —
    never a hardcoded v1 trio). NOTE aim_v2 and 7b_v2 share the STRING
    'native4096' (unrelated spaces); disambiguate by VARIANT in every report."""
    if override:
        return str(override)
    vc = config._VARIANT_CONFIG.get(variant)
    if vc is None:
        raise SystemExit(f"unknown variant {variant!r}; expected one of "
                         f"{list(config._VARIANT_CONFIG)}")
    return f"native{vc['embedding_dim']}"


def _hub_out(*variants):
    """Generation-scoped hub output dir for cross-variant artifacts: v1 pairs
    -> outputs (7b hub); v2 pairs -> the 7b_v2 dir (outputs_v2_7b, milestone-
    suffixed under V2_MILESTONE — resolved through config so the B3 isolation
    mechanism is honored)."""
    v2 = any(_is_v2(v) for v in variants) or _is_v2(config.VARIANT)
    if not v2:
        return os.path.join(_BASE, "outputs")
    d = config.all_variant_output_dirs().get("7b_v2")
    if d:
        return d
    sfx = f"_{config.V2_MILESTONE}" if getattr(config, "V2_MILESTONE", "") else ""
    return os.path.join(_BASE, f"outputs_v2_7b{sfx}")


def _alignment_path(va, vb):
    """Resolve the cross-variant row map. Env CROSS_VARIANT_ALIGNMENT wins;
    default = <generation hub>/cross_variant_alignment.parquet. HARD RULE
    (F8 / WSF_READINESS B15): the v1 rowmap (hub=vith16plus, built over the v1
    corpora) must NEVER touch *_v2 rows — refuse it outright."""
    env = os.environ.get("CROSS_VARIANT_ALIGNMENT")
    path = env if env else os.path.join(_hub_out(va, vb),
                                        "cross_variant_alignment.parquet")
    if _is_v2(va) or _is_v2(vb):
        if os.path.realpath(path) == os.path.realpath(_V1_ALIGNMENT):
            raise SystemExit(
                f"[s22] refusing the v1 rowmap {path} for a v2 pair ({va}, {vb}) "
                f"— the v1 alignment maps v1 corpora only (F8 rule). Build the v2 "
                f"map (scripts/one_off/build_cross_variant_rowmap_v2.py) and point "
                f"CROSS_VARIANT_ALIGNMENT at it.")
    return path


def _load_prereg():
    import yaml
    with open(PREREG_PATH) as f:
        full = yaml.safe_load(f)
    return full["block_bootstrap"], full.get("seed", 42)


def _variant_dir(variant):
    from s07l_geometry_concordance import _variant_dir as vd
    return vd(variant)


def _leiden_labels(variant, seed, tag=None):
    tag = tag or _native_tag(variant)
    name = (f"leiden_{tag}_k{config.REF_K}_{config.REF_GRAPH}_"
            f"res{int(round(config.REF_RES * 100))}_seed{seed}.npy")
    path = os.path.join(_variant_dir(variant), name)
    if not os.path.exists(path):
        return None
    return np.load(path, mmap_mode="r")


def _aligned_rows(va, vb, alignment_path):
    """(idx_a, idx_b) confidently-aligned positional row indices.

    v2 maps (build_cross_variant_rowmap_v2.py) carry `global_index_<variant>`
    columns — exact row indices, confident-by-construction — so we use them
    DIRECTLY (never a lookup through image_id, which collides across providers
    in v2). v1 maps lack those columns and fall back to the s07l id-based
    reader, byte-identical to the old behavior."""
    import pandas as pd
    import pyarrow.parquet as pq
    if not os.path.exists(alignment_path):
        raise SystemExit(f"cross-variant pair needs the row map; missing: "
                         f"{alignment_path}")
    names = set(pq.ParquetFile(alignment_path).schema.names)
    ca, cb = f"global_index_{va}", f"global_index_{vb}"
    if ca in names and cb in names:
        amap = pd.read_parquet(alignment_path, columns=[ca, cb, "confident"])
        sub = amap.loc[amap["confident"], [ca, cb]]
        ia = sub[ca].to_numpy(np.int64)
        ib = sub[cb].to_numpy(np.int64)
        logger.info(f"aligned rows (v2 map, global_index columns): {len(ia):,}")
        return ia, ib
    if _is_v2(va) or _is_v2(vb):
        raise SystemExit(
            f"[s22] alignment map {alignment_path} lacks global_index_{{{va},{vb}}} "
            f"columns — not a v2 rowmap; a v2 pair must use the image_uid-keyed v2 "
            f"map (F8/B15 rule), never an id-based v1 map.")
    from s07l_geometry_concordance import aligned_row_indices
    ia, ib, _ = aligned_row_indices(va, vb, alignment_path)
    return ia, ib


def _cells_10km(variant, rows, cell_km):
    import pandas as pd
    man = pd.read_parquet(os.path.join(_variant_dir(variant), "manifest.parquet"),
                          columns=["lv95_easting", "lv95_northing"])
    e = man["lv95_easting"].to_numpy()[rows]
    n = man["lv95_northing"].to_numpy()[rows]
    m = cell_km * 1000.0
    return ((e // m).astype(np.int64) * 100_000 + (n // m).astype(np.int64))


def _ami(a, b):
    from sklearn.metrics import adjusted_mutual_info_score
    mask = (a >= 0) & (b >= 0)
    if mask.sum() < 100:
        return float("nan")
    return float(adjusted_mutual_info_score(a[mask], b[mask]))


def _boot_label_cis(label_pairs, cells, n_boot, alpha, rng, paired_diff=None):
    """label_pairs: {name: (arr_a, arr_b)} all aligned to the same positions.
    paired_diff: optional (name_x, name_y) -> CI of metric(x) - metric(y)
    computed on the SAME cell draw per replicate (a paired bootstrap)."""
    samples = {k: [] for k in label_pairs}
    diffs = []
    for idx in rigor.block_bootstrap_cells(cells, n_boot, rng=rng):
        per = {}
        for k, (a, b) in label_pairs.items():
            per[k] = _ami(a[idx], b[idx])
            samples[k].append(per[k])
        if paired_diff is not None:
            x, y = paired_diff
            diffs.append(per[x] - per[y])
    out = {k: {"plugin": _ami(*label_pairs[k]),
               "ci": rigor.percentile_ci(v, alpha)} for k, v in samples.items()}
    if paired_diff is not None:
        out[f"diff_{paired_diff[0]}_minus_{paired_diff[1]}"] = {
            "ci": rigor.percentile_ci(diffs, alpha),
            "excludes_zero": bool(rigor.percentile_ci(diffs, alpha)["lo"] is not None
                                  and (rigor.percentile_ci(diffs, alpha)["lo"] > 0
                                       or rigor.percentile_ci(diffs, alpha)["hi"] < 0))}
    return out


def _spearman_pairs(Xa, Xb, n_pairs, rng):
    from scipy.stats import spearmanr
    n = len(Xa)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    da = 1.0 - np.einsum("nd,nd->n", Xa[i], Xa[j])
    db = 1.0 - np.einsum("nd,nd->n", Xb[i], Xb[j])
    return float(spearmanr(da, db).statistic)


def _boot_geometry_cis(va, vb, taga, tagb, ia, ib, cells, pre, alpha, rng):
    from s07l_geometry_concordance import (_load_rows, linear_cka_debiased,
                                           rbf_cka, svcca, procrustes_m2)
    rows_n = int(pre["rows_geometry"])
    metrics = {"cka_debiased": [], "cka_rbf": [], "svcca": [],
               "procrustes_m2": [], "pair_spearman": []}
    n_boot = int(pre["n_boot_geometry"])
    for bi, pool in enumerate(rigor.block_bootstrap_cells(cells, n_boot, rng=rng)):
        p = rng.choice(pool, size=min(rows_n, len(pool)), replace=False)
        Xa = _load_rows(va, taga, ia[p])
        Xb = _load_rows(vb, tagb, ib[p])
        metrics["cka_debiased"].append(float(linear_cka_debiased(Xa, Xb)))
        metrics["cka_rbf"].append(float(rbf_cka(Xa, Xb, max_n=int(pre["rbf_max_n"]),
                                                seed=int(rng.integers(2**31)))))
        sv = svcca(Xa, Xb, r=int(pre["svcca_rank"]))
        metrics["svcca"].append(float(sv["svcca_mean_top32"]))
        metrics["procrustes_m2"].append(
            float(procrustes_m2(Xa, Xb, r=int(pre["procrustes_rank"]))))
        metrics["pair_spearman"].append(
            _spearman_pairs(Xa, Xb, int(pre["spearman_pairs"]), rng))
        if (bi + 1) % 10 == 0:
            logger.info(f"  geometry boot {bi + 1}/{n_boot}")
    return {k: {"ci": rigor.percentile_ci(v, alpha),
                "samples_n": len(v)} for k, v in metrics.items()}


def run_within(args):
    variant = config.VARIANT
    tag = _native_tag(variant, args.tag)
    pre, seed = _load_prereg()
    rng = np.random.default_rng(seed)
    out_dir = os.path.join(config.OUTPUT_DIR, "stats_ext")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"bootstrap_ci_within_{tag}.json")
    if os.path.exists(out_json) and not args.force:
        logger.info(f"checkpoint present, skipping: {out_json}")
        return 0

    l0 = _leiden_labels(variant, 0, tag)
    if l0 is None:
        raise SystemExit(f"missing REF leiden labels (seed0) for {variant}/{tag}")
    l0 = np.asarray(l0)
    n = len(l0)
    rows = np.arange(n, dtype=np.int64)
    cells = _cells_10km(variant, rows, float(pre["cell_km"]))

    pairs = {}
    import pyarrow.parquet as pq
    stl_path = os.path.join(config.OUTPUT_DIR, "stl_point_validation.parquet")
    if os.path.exists(stl_path) and "TYP_NR" in pq.read_schema(stl_path).names:
        typ = pq.read_table(stl_path, columns=["TYP_NR"]).column(0)\
                .to_numpy(zero_copy_only=False).astype(np.int64)
        if len(typ) == n:
            pairs["stl_ami"] = (l0, typ)
        else:
            logger.warning(f"STL sidecar rows {len(typ)} != manifest {n}; skipping STL CI")
    l1 = _leiden_labels(variant, 1, tag)
    if l1 is not None:
        pairs["seed_ceiling_ami"] = (l0, np.asarray(l1))
    if not pairs:
        raise SystemExit("nothing to bootstrap (no STL sidecar, no seed1 labels)")

    logger.info(f"within {variant}/{tag}: metrics={list(pairs)} n={n:,} "
                f"cells={np.unique(cells).size:,} boots={pre['n_boot_labels']}")
    res = _boot_label_cis(pairs, cells, int(pre["n_boot_labels"]),
                          float(pre["alpha"]), rng)
    report = {"step": "s22_bootstrap_ci", "mode": "within", "variant": variant,
              "tag": tag, "n": int(n), "prereg": pre,
              "metrics": res}
    if _is_v2(variant) and variant.startswith("aim"):
        report["aim_caveat"] = (
            "aim_v2 is a deliberately-weaker ONE-DIRECTIONAL robustness control "
            "(PREREG_AMENDMENTS #4): its readings falsify, they do not confirm.")
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    _write_md(out_json, report)
    logger.info(f"wrote {out_json}")
    return 0


def run_pair(args):
    va, vb = args.pair
    if _is_v2(va) != _is_v2(vb):
        raise SystemExit(
            f"[s22] generation mixing refused: ({va}, {vb}) — v1 and v2 corpora "
            f"have different row spaces and must never enter one cross-backbone "
            f"analysis (config.py single-generation rule).")
    taga = _native_tag(va, args.tag_a)
    tagb = _native_tag(vb, args.tag_b)
    pre, seed = _load_prereg()
    rng = np.random.default_rng(seed)
    out_dir = os.path.join(_hub_out(va, vb), "stats_ext")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"bootstrap_ci_pair_{va}_{vb}.json")
    if os.path.exists(out_json) and not args.force:
        logger.info(f"checkpoint present, skipping: {out_json}")
        return 0

    alignment_path = _alignment_path(va, vb)
    ia, ib = _aligned_rows(va, vb, alignment_path)
    la_full, lb_full = _leiden_labels(va, 0, taga), _leiden_labels(vb, 0, tagb)
    if la_full is None or lb_full is None:
        raise SystemExit(f"missing REF leiden labels for {va}/{taga} or {vb}/{tagb}")
    if len(ia) == 0:
        raise SystemExit(f"[s22] zero aligned rows for ({va}, {vb}) — wrong map?")
    if ia.max() >= len(la_full) or ib.max() >= len(lb_full):
        raise SystemExit(
            f"[s22] alignment indices out of range (max {ia.max()}/{ib.max()} vs "
            f"label lengths {len(la_full):,}/{len(lb_full):,}) — the map does not "
            f"describe these manifests; rebuild the rowmap.")
    la = np.asarray(la_full)[ia]
    lb = np.asarray(lb_full)[ib]
    cells = _cells_10km(vb, ib, float(pre["cell_km"]))

    pairs = {"cross_ami": (la, lb)}
    paired_diff = None
    la1, lb1 = _leiden_labels(va, 1, taga), _leiden_labels(vb, 1, tagb)
    if la1 is not None:
        pairs[f"ceiling_ami_{va}"] = (la, np.asarray(la1)[ia])
    if lb1 is not None:
        pairs[f"ceiling_ami_{vb}"] = (lb, np.asarray(lb1)[ib])
        paired_diff = (f"ceiling_ami_{vb}", "cross_ami")

    logger.info(f"pair {va}/{taga} x {vb}/{tagb}: aligned={len(ia):,} "
                f"cells={np.unique(cells).size:,} "
                f"label boots={pre['n_boot_labels']} geom boots={pre['n_boot_geometry']}")
    label_res = _boot_label_cis(pairs, cells, int(pre["n_boot_labels"]),
                                float(pre["alpha"]), rng, paired_diff=paired_diff)
    geom_res = _boot_geometry_cis(va, vb, taga, tagb, ia, ib, cells, pre,
                                  float(pre["alpha"]), rng)
    report = {"step": "s22_bootstrap_ci", "mode": "pair", "pair": [va, vb],
              "tags": {va: taga, vb: tagb},
              "alignment": alignment_path,
              "n_aligned": int(len(ia)), "prereg": pre,
              "labels": label_res, "geometry": geom_res,
              "note": ("confident aligned rows only (F8 rule). The paired "
                       "ceiling-minus-cross AMI difference CI is the formal "
                       "test that the representation gap exceeds seed noise.")}
    if any(v.startswith("aim") for v in (va, vb)):
        report["aim_caveat"] = (
            "This pair involves aim_v2 — a deliberately-weaker ONE-DIRECTIONAL "
            "robustness control (PREREG_AMENDMENTS #4): low agreement with AIM "
            "does not demote structure, and AIM agreement is falsifier-grade "
            "support only. The headline cross-paradigm comparison is "
            "7b_v2 <-> vjepa2_v2.")
    with open(out_json + ".tmp", "w") as f:
        json.dump(report, f, indent=2)
    os.replace(out_json + ".tmp", out_json)
    _write_md(out_json, report)
    logger.info(f"wrote {out_json}")
    return 0


def _write_md(out_json, report):
    lines = [f"# s22 block-bootstrap CIs — {report.get('variant') or 'x'.join(report.get('pair', []))}",
             "", "| metric | point | 95% CI |", "|---|---|---|"]
    for section in ("metrics", "labels", "geometry"):
        for k, v in (report.get(section) or {}).items():
            ci = v.get("ci", {})
            pt = v.get("plugin")
            pt_s = f"{pt:.4f}" if isinstance(pt, float) else "—"
            if ci.get("lo") is not None:
                lines.append(f"| {k} | {pt_s} | [{ci['lo']:.4f}, {ci['hi']:.4f}] |")
    with open(out_json.replace(".json", ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def selftest():
    """In-memory: CI machinery covers plug-ins; paired diff detects a real gap."""
    rng = np.random.default_rng(0)
    n = 6000
    cells = rng.integers(0, 80, size=n)
    base = rng.integers(0, 12, size=n)
    noisy = base.copy()
    flip = rng.random(n) < 0.25
    noisy[flip] = rng.integers(0, 12, size=int(flip.sum()))   # degraded copy
    near = base.copy()
    flip2 = rng.random(n) < 0.05
    near[flip2] = rng.integers(0, 12, size=int(flip2.sum()))  # ceiling-like copy
    res = _boot_label_cis({"cross_ami": (base, noisy),
                           "ceiling_ami": (base, near)},
                          cells, n_boot=60, alpha=0.05, rng=rng,
                          paired_diff=("ceiling_ami", "cross_ami"))
    for k in ("cross_ami", "ceiling_ami"):
        ci = res[k]["ci"]; pt = res[k]["plugin"]
        assert ci["lo"] - 0.05 <= pt <= ci["hi"] + 0.05, (k, res[k])
    d = res["diff_ceiling_ami_minus_cross_ami"]
    assert d["ci"]["lo"] > 0 and d["excludes_zero"], d
    # geometry math path: rotated+noisy twin has high spearman
    d_ = 32
    Xa = rng.standard_normal((2000, d_)).astype(np.float32)
    Xa /= np.linalg.norm(Xa, axis=1, keepdims=True)
    Q = np.linalg.qr(rng.standard_normal((d_, d_)))[0].astype(np.float32)
    Xb = (Xa @ Q + 0.05 * rng.standard_normal((2000, d_)).astype(np.float32))
    Xb /= np.linalg.norm(Xb, axis=1, keepdims=True)
    rho = _spearman_pairs(Xa, Xb, 200_000, rng)
    assert rho > 0.9, rho
    print(f"s22 SELFTEST PASS  (diff CI=[{d['ci']['lo']:.3f},{d['ci']['hi']:.3f}] "
          f"excludes 0; twin spearman={rho:.3f})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--within", action="store_true")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    ap.add_argument("--tag", default=None,
                    help="reduction-tag override for --within (default: the "
                         "variant's native tag from config)")
    ap.add_argument("--tag-a", default=None, help="tag override for pair A")
    ap.add_argument("--tag-b", default=None, help="tag override for pair B")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    sys.exit(run_pair(a) if a.pair else run_within(a))
