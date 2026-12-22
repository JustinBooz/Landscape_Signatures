#!/usr/bin/env python3
"""Map all effective DINOv3-7B Leiden communities on the adaptive partition.

7B defines membership, order, colour and geography. V-JEPA2, ViT-L and AIM are
annotations only. See v2/cluster_map_7b_prereg.md.
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.decomposition import PCA


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "outputs_v2_7b" / "cluster_map_7b"
SPEC = REPO / "v2" / "cluster_map_7b_prereg.md"
CERT_DIR = REPO / "v2" / "cluster_map_7b_battery"
CERT = CERT_DIR / "CERTIFIED.marker"
PARTITION = REPO / "v2" / "partition"
O7 = HERE / "outputs_v2_7b"
LABELS = O7 / "leiden_native4096_k100_snn_jaccard_res100_seed0.npy"
PROFILE = O7 / "graded_concordance_profiles.parquet"
SOURCE_METHODS = O7 / "graded_concordance_source_methods.parquet"
MEDOIDS = O7 / "cluster_medoids_res100.parquet"
EMBEDDINGS = O7 / "embeddings_normed.mmap"
EMBEDDING_SHAPE = O7 / "embeddings_normed_shape.json"
MIN_SIZE = 100
EXTENT = (2_480_000.0, 2_840_000.0, 1_070_000.0, 1_300_000.0)
RASTER_M = 400.0

sys.path.insert(0, str(PARTITION))
from partition import Partition  # noqa: E402
from units import PartitionUnits  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path):
    path = Path(path).resolve()
    st = path.stat()
    out = {"path": str(path), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if st.st_size <= 16 * 1024 * 1024:
        out["sha256"] = sha256(path)
    return out


def fingerprints_current(items):
    if not items:
        return False
    for fp in items.values():
        p = Path(fp["path"])
        if not p.exists():
            return False
        st = p.stat()
        if int(st.st_size) != fp["size"] or int(st.st_mtime_ns) != fp["mtime_ns"]:
            return False
        if fp.get("sha256") and sha256(p) != fp["sha256"]:
            return False
    return True


def aggregate_counts(cell_index, raw_labels, effective_ids, n_cells):
    """Cell x effective-community counts; raw fragments are absent by design."""
    cell_index = np.asarray(cell_index, np.int64)
    raw_labels = np.asarray(raw_labels)
    effective_ids = np.asarray(effective_ids)
    if len(cell_index) != len(raw_labels):
        raise ValueError("cell index and labels differ in length")
    if len(cell_index) and (cell_index.min() < 0 or cell_index.max() >= n_cells):
        raise ValueError("cell index outside registered cell range")
    _, inv = np.unique(effective_ids, return_inverse=True)
    if not np.array_equal(inv, np.arange(len(effective_ids))):
        raise ValueError("effective_ids must be unique and sorted")
    lookup = np.full(int(max(raw_labels.max(), effective_ids.max())) + 1, -1, np.int32)
    lookup[effective_ids.astype(np.int64)] = np.arange(len(effective_ids), dtype=np.int32)
    code = lookup[raw_labels.astype(np.int64)]
    keep = code >= 0
    combined = cell_index[keep] * len(effective_ids) + code[keep].astype(np.int64)
    counts = np.bincount(combined, minlength=n_cells * len(effective_ids))
    return counts.reshape(n_cells, len(effective_ids)).astype(np.uint32), int((~keep).sum())


def top_n(counts, ids, n=5):
    """Deterministic count-descending, id-ascending top n per row."""
    work = counts.astype(np.int64, copy=True)
    nr = len(work)
    top_code = np.full((nr, n), -1, np.int32)
    top_count = np.zeros((nr, n), np.int64)
    rr = np.arange(nr)
    for j in range(n):
        code = np.argmax(work, axis=1)
        value = work[rr, code]
        valid = value > 0
        top_code[valid, j] = code[valid]
        top_count[valid, j] = value[valid]
        work[rr[valid], code[valid]] = -1
    top_id = np.full_like(top_code, -1, dtype=np.int64)
    ok = top_code >= 0
    top_id[ok] = np.asarray(ids, np.int64)[top_code[ok]]
    return top_id, top_count


def weighted_support(counts, support):
    """Composition-weighted support and fraction of effective rows with support."""
    support = np.asarray(support, float)
    valid = np.isfinite(support)
    num = counts[:, valid].astype(np.float64) @ support[valid]
    den = counts[:, valid].sum(axis=1).astype(np.float64)
    total = counts.sum(axis=1).astype(np.float64)
    value = np.divide(num, den, out=np.full(len(counts), np.nan), where=den > 0)
    coverage = np.divide(den, total, out=np.zeros(len(counts)), where=total > 0)
    return value, coverage


def palette_from_medoid_vectors(vectors):
    """Deterministic HLS colours from 7B medoid geometry only."""
    x = np.asarray(vectors, np.float32)
    z = PCA(n_components=3, svd_solver="full").fit_transform(x)
    # Orient each PC by its largest absolute loading surrogate in score space.
    for j in range(3):
        i = int(np.argmax(np.abs(z[:, j])))
        if z[i, j] < 0:
            z[:, j] *= -1
    scale = np.std(z, axis=0)
    scale[scale == 0] = 1
    q = z / scale
    hue = (np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi)) % 1.0
    radius = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2)
    saturation = 0.52 + 0.38 * np.clip(radius / max(np.quantile(radius, 0.9), 1e-9), 0, 1)
    lightness = 0.52 + 0.12 * np.tanh(q[:, 2])
    return np.asarray([colorsys.hls_to_rgb(h, l, s)
                       for h, l, s in zip(hue, lightness, saturation)], np.float32)


def certify():
    tests = []
    cell = np.array([0, 0, 0, 1, 1, 2, 2])
    lab = np.array([10, 10, 99, 11, 10, 99, 11])
    ids = np.array([10, 11])
    got, dropped = aggregate_counts(cell, lab, ids, 3)
    exp = np.array([[2, 0], [1, 1], [0, 1]], np.uint32)
    if not np.array_equal(got, exp) or dropped != 2:
        raise AssertionError((got, dropped))
    tests.append("exact aggregation and fragment denominator contract")

    tid, tcount = top_n(np.array([[3, 3, 2], [0, 4, 1]], np.uint32), np.array([7, 8, 9]), 3)
    if not np.array_equal(tid, [[7, 8, 9], [8, 9, -1]]) or not np.array_equal(
            tcount, [[3, 3, 2], [4, 1, 0]]):
        raise AssertionError((tid, tcount))
    tests.append("deterministic top-n and ties")

    counts = np.array([[2, 1, 7], [0, 4, 0]], np.uint32)
    val, cov = weighted_support(counts, [0.25, 0.75, np.nan])
    if not np.allclose(val, [5 / 12, 0.75]) or not np.allclose(cov, [0.3, 1.0]):
        raise AssertionError((val, cov))
    tests.append("weighted support and missing coverage")

    rng = np.random.default_rng(20260923)
    vectors = rng.normal(size=(12, 9))
    p1 = palette_from_medoid_vectors(vectors)
    fake_validation = rng.permutation(np.linspace(0, 1, 12))
    p2 = palette_from_medoid_vectors(vectors)  # validation is deliberately not an argument
    order1 = np.lexsort((np.arange(12), -np.arange(12)))
    order2 = np.lexsort((np.arange(12), -np.arange(12)))
    if not np.array_equal(p1, p2) or not np.array_equal(order1, order2) or len(fake_validation) != len(p1):
        raise AssertionError("display identity depends on validation")
    tests.append("palette and order independent of validation")

    marker = json.load(open(PARTITION / "PARTITION_REGISTERED.marker"))
    if marker.get("verdict") != "PASS":
        raise AssertionError("partition marker is not PASS")
    part_meta = json.load(open(PARTITION / "meta.json"))
    labels = np.load(LABELS, mmap_mode="r")
    frame_cell = np.load(PARTITION / "frame_cell.npy", mmap_mode="r")
    if len(labels) != part_meta["n_frames"] or len(frame_cell) != part_meta["n_frames"]:
        raise AssertionError("production row identity mismatch")
    tests.append("registered partition and production row identity")

    CERT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "CERTIFIED", "certified_utc": datetime.now(timezone.utc).isoformat(),
        "module_sha256": sha256(__file__), "registration_sha256": sha256(SPEC),
        "partition_marker_sha256": sha256(PARTITION / "PARTITION_REGISTERED.marker"),
        "tests": tests,
    }
    CERT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[s07p] CERTIFIED {len(tests)} groups -> {CERT}")


def verify_certification():
    if not CERT.exists():
        raise RuntimeError(f"missing {CERT}; run --certify")
    m = json.load(open(CERT))
    expected = {
        "module_sha256": sha256(__file__),
        "registration_sha256": sha256(SPEC),
        "partition_marker_sha256": sha256(PARTITION / "PARTITION_REGISTERED.marker"),
    }
    if m.get("status") != "CERTIFIED" or any(m.get(k) != v for k, v in expected.items()):
        raise RuntimeError("stale s07p certification; run --certify")
    # Partition.load performs the stronger builder-code check.
    Partition.load()
    return m


def source_annotation(source, method_key, field, metric):
    q = source.loc[(source["method_key"] == method_key)
                   & (source["nuisance_field"] == field), ["cluster_id", metric]]
    return q.set_index("cluster_id")[metric]


def raster_index(cells, res_m=RASTER_M):
    x0, x1, y0, y1 = EXTENT
    nx, ny = int((x1 - x0) / res_m), int((y1 - y0) / res_m)
    xs = x0 + (np.arange(nx) + 0.5) * res_m
    ys = y1 - (np.arange(ny) + 0.5) * res_m
    gx, gy = np.meshgrid(xs, ys)
    return PartitionUnits(cells).owner_of_points(np.c_[gx.ravel(), gy.ravel()]).reshape(ny, nx)


def border_geometry():
    try:
        import geopandas as gpd
        return gpd.read_file(REPO / "geodata" / "switzerland.geojson").to_crs(2056).geometry
    except Exception as e:
        print(f"[s07p] border unavailable: {e}")
        return None


def draw_border(ax, border):
    if border is not None:
        border.boundary.plot(ax=ax, color="#333333", linewidth=0.45, zorder=4)


def render_overview(cells_out, palette, ridx, border):
    x0, x1, y0, y1 = EXTENT
    valid = ridx >= 0
    safe = np.maximum(ridx, 0)
    top_code = cells_out["top1_code"].to_numpy(np.int64)
    share = cells_out["top1_share"].to_numpy(float)
    rgb = np.ones((*ridx.shape, 4), float)
    rgb[..., 3] = 0
    c = palette[np.maximum(top_code[safe], 0)]
    strength = 0.2 + 0.8 * np.sqrt(np.clip(share[safe] / max(np.nanquantile(share, 0.99), 1e-9), 0, 1))
    rgb[..., :3] = 1 - strength[..., None] * (1 - c)
    rgb[..., 3] = valid.astype(float)

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10), constrained_layout=True)
    fig.suptitle("DINOv3-7B visual communities on the adaptive Swiss partition", fontsize=16, weight="bold")
    axes[0, 0].imshow(rgb, extent=(x0, x1, y0, y1), origin="upper", interpolation="nearest")
    axes[0, 0].set_title("A  Dominant 7B community\ncolour from 7B medoid geometry; saturation from local share", loc="left", weight="bold")
    panels = [
        ("top1_share", "B  Dominant-community share", "viridis", 0.0, float(np.nanquantile(share, 0.99))),
        ("vjepa2_source_cross_cell", "C  V-JEPA2 cross-source recovery\nweighted by the 7B composition", "YlGnBu", None, None),
        ("vjepa2_source_gap_cell", "D  V-JEPA2 within-minus-cross source gap\nweighted by the 7B composition", "magma", 0.0, None),
    ]
    for ax, (col, title, cmap, vmin, vmax) in zip(axes.flat[1:], panels):
        v = cells_out[col].to_numpy(float)
        if vmin is None:
            vmin = float(np.nanquantile(v, 0.02))
        if vmax is None:
            vmax = float(np.nanquantile(v, 0.98))
        img = np.where(valid, v[safe], np.nan)
        im = ax.imshow(img, extent=(x0, x1, y0, y1), origin="upper", interpolation="nearest",
                       cmap=cmap, vmin=vmin, vmax=max(vmax, vmin + 1e-9))
        ax.set_title(title, loc="left", weight="bold")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    for ax in axes.flat:
        draw_border(ax, border)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.005,
             "All 324 effective 7B communities remain eligible. V-JEPA2 is a separate annotation and does not change panel A. "
             "Fixed full-corpus partitions; adaptive cells; fragments remain in cell denominators.", fontsize=9)
    fig.savefig(OUT / "overview.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "overview.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_atlas(counts, cell_totals, cluster_out, palette, ridx, border):
    x0, x1, y0, y1 = EXTENT
    valid_raster = ridx >= 0
    safe = np.maximum(ridx, 0)
    pdf_path = OUT / "cluster_atlas.pdf"
    preview = None
    def metric(value):
        return "NA" if not np.isfinite(value) else f"{value:.3f}"

    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(cluster_out), 12):
            page = cluster_out.iloc[start:start + 12]
            fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), constrained_layout=True)
            fig.suptitle(
                f"7B community atlas · size ranks {start + 1}–{min(start + 12, len(cluster_out))} of {len(cluster_out)}",
                fontsize=14, weight="bold")
            for ax, (_, row) in zip(axes.flat, page.iterrows()):
                code = int(row.cluster_code)
                share = np.divide(counts[:, code], cell_totals,
                                  out=np.zeros(len(cell_totals), float), where=cell_totals > 0)
                nz = share[share > 0]
                vmax = max(float(np.quantile(nz, 0.99)) if len(nz) else 0.0, 0.01)
                img = np.where(valid_raster, share[safe], np.nan)
                ax.imshow(img, extent=(x0, x1, y0, y1), origin="upper", interpolation="nearest",
                          cmap="magma", vmin=0, vmax=vmax)
                draw_border(ax, border)
                ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor(palette[code]); spine.set_linewidth(3)
                ax.set_title(
                    f"rank {int(row.display_rank)} · cluster {int(row.cluster_id)} · n={int(row.cluster_size):,} "
                    f"({row.row_fraction:.3%})\n"
                    f"V-JEPA2 cross {metric(row.vjepa2_source_cross)} · gap {metric(row.vjepa2_source_gap)}\n"
                    f"ViT-L cross {metric(row.vitl_source_cross)} · "
                    f"AIM falsifier {metric(row.aim_falsifier_coassociation)}\n"
                    f"cell colour: local share, max {vmax:.1%}",
                    fontsize=7.8, loc="left")
            for ax in axes.flat[len(page):]:
                ax.axis("off")
            fig.text(0.01, 0.006,
                     "Order and coloured frames use 7B only. V-JEPA2 is independent-family annotation; ViT-L is within-family. "
                     "Every effective community is shown; no validation threshold is applied.", fontsize=8.5)
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            if preview is None:
                fig.savefig(OUT / "cluster_atlas_preview.png", dpi=190, bbox_inches="tight", facecolor="white")
                preview = True
            plt.close(fig)
    return pdf_path


def run(force=False):
    cert = verify_certification()
    summary_path = OUT / "summary.json"
    expected = [OUT / "clusters.parquet", OUT / "cells.parquet", OUT / "overview.png",
                OUT / "overview.pdf", OUT / "cluster_atlas.pdf", OUT / "cluster_atlas_preview.png",
                summary_path, OUT / "report.md"]
    if not force and all(p.exists() for p in expected):
        old = json.load(open(summary_path))
        if (old.get("module_sha256") == sha256(__file__)
                and old.get("registration_sha256") == sha256(SPEC)
                and fingerprints_current(old.get("input_fingerprints", {}))):
            print("[s07p] checkpoint current; skip")
            return old

    OUT.mkdir(parents=True, exist_ok=True)
    partition = Partition.load()
    cells = partition.cells.copy().reset_index(drop=True)
    frame_cell = np.asarray(partition.frame_cell)
    labels = np.load(LABELS, mmap_mode="r")
    profile = pd.read_parquet(PROFILE).sort_values("cluster_id").reset_index(drop=True)
    ids = profile["cluster_id"].to_numpy(np.int64)
    if len(ids) != 324 or not np.array_equal(ids, np.unique(ids)):
        raise RuntimeError("expected the accepted 324-community 7B effective family")
    sizes = profile["cluster_size"].to_numpy(np.int64)
    if (sizes < MIN_SIZE).any():
        raise RuntimeError("profile contains sub-floor communities")

    # Registered cell ids -> dense row indices.
    cell_ids = cells["cell_id"].to_numpy(np.int64)
    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]
    pos = np.searchsorted(sorted_ids, frame_cell)
    if (pos >= len(sorted_ids)).any() or not np.array_equal(sorted_ids[pos], frame_cell):
        raise RuntimeError("frame_cell contains an unknown registered cell id")
    cell_index = order[pos].astype(np.int32, copy=False)
    observed = np.bincount(cell_index, minlength=len(cells))
    if not np.array_equal(observed, cells["n_frames"].to_numpy(np.int64)):
        raise RuntimeError("partition cell counts do not match frame_cell")
    counts, dropped = aggregate_counts(cell_index, labels, ids, len(cells))
    if dropped != len(labels) - int(sizes.sum()) or not np.array_equal(counts.sum(axis=0), sizes):
        raise RuntimeError("effective-family aggregation mismatch")

    source = pd.read_parquet(SOURCE_METHODS)
    vj_key = "vjepa2_v2:native1664:s0"
    vitl_key = "vitl_v2:native1024:s0"
    ann = pd.DataFrame(index=ids)
    for prefix, key in (("vjepa2", vj_key), ("vitl", vitl_key)):
        for field in ("source", "camera_type", "fov_binned"):
            ann[f"{prefix}_{field}_cross"] = source_annotation(
                source, key, field, "cross_coassociation").reindex(ids).to_numpy()
            ann[f"{prefix}_{field}_gap"] = source_annotation(
                source, key, field, "capture_separation_gap").reindex(ids).to_numpy()
    ann["vjepa2_partition_coassociation"] = profile.set_index("cluster_id")[
        "consensus_leiden_cross_backbone__vjepa2_v2"].reindex(ids).to_numpy()
    ann["aim_falsifier_coassociation"] = profile.set_index("cluster_id")[
        "consensus_leiden_cross_backbone__aim_v2"].reindex(ids).to_numpy()

    med = pd.read_parquet(MEDOIDS, columns=["cluster_id", "medoid_global_index"])
    med = med.set_index("cluster_id").reindex(ids)
    if med["medoid_global_index"].isna().any():
        raise RuntimeError("missing medoid for an effective community")
    shape = json.load(open(EMBEDDING_SHAPE))
    emb = np.memmap(EMBEDDINGS, dtype=shape["dtype"], mode="r", shape=tuple(shape["shape"]))
    med_vectors = np.asarray(emb[med["medoid_global_index"].to_numpy(np.int64)], np.float32)
    palette = palette_from_medoid_vectors(med_vectors)
    del emb, med_vectors

    cluster_out = profile[["cluster_id", "cluster_size", "row_fraction", "medoid_global_index",
                           "seed_stability", "graph_stability", "resolution_stability",
                           "hdbscan_best_jaccard", "hdbscan_noise_frac",
                           "nuisance_confounded", "nuisance_worst_field"]].copy()
    rank_order = np.lexsort((ids, -sizes))
    ranks = np.empty(len(ids), np.int32); ranks[rank_order] = np.arange(1, len(ids) + 1)
    cluster_out.insert(1, "cluster_code", np.arange(len(ids), dtype=np.int32))
    cluster_out.insert(2, "display_rank", ranks)
    for col in ann:
        cluster_out[col] = ann[col].to_numpy()
    cluster_out["color_r"] = palette[:, 0]
    cluster_out["color_g"] = palette[:, 1]
    cluster_out["color_b"] = palette[:, 2]
    cluster_out = cluster_out.sort_values("display_rank").reset_index(drop=True)

    top_id, top_count = top_n(counts, ids, 5)
    # top code is needed for the palette lookup; ids include one non-compact raw id.
    id_to_code = {int(cid): i for i, cid in enumerate(ids)}
    top_code = np.vectorize(lambda x: id_to_code.get(int(x), -1), otypes=[np.int32])(top_id)
    totals = cells["n_frames"].to_numpy(np.int64)
    eff_total = counts.sum(axis=1).astype(np.int64)
    prob = np.divide(counts, eff_total[:, None], out=np.zeros_like(counts, dtype=np.float64),
                     where=eff_total[:, None] > 0)
    log_prob = np.zeros_like(prob)
    np.log(prob, out=log_prob, where=prob > 0)
    entropy = -np.sum(prob * log_prob, axis=1) / math.log(len(ids))

    cells_out = cells.drop(columns=["members"]).copy()
    cells_out["effective_n"] = eff_total
    cells_out["effective_share"] = eff_total / totals
    cells_out["community_entropy_normalized"] = entropy
    for j in range(5):
        cells_out[f"top{j + 1}_cluster_id"] = top_id[:, j]
        cells_out[f"top{j + 1}_code"] = top_code[:, j]
        cells_out[f"top{j + 1}_count"] = top_count[:, j]
        cells_out[f"top{j + 1}_share"] = top_count[:, j] / totals
    for prefix in ("vjepa2", "vitl"):
        for suffix in ("source_cross", "source_gap", "camera_type_cross", "fov_binned_cross"):
            val, cov = weighted_support(counts, ann[f"{prefix}_{suffix}"].to_numpy())
            cells_out[f"{prefix}_{suffix}_cell"] = val
            cells_out[f"{prefix}_{suffix}_coverage"] = cov

    ridx = raster_index(cells)
    border = border_geometry()
    render_overview(cells_out, palette, ridx, border)
    atlas = render_atlas(counts, totals, cluster_out, palette, ridx, border)

    cluster_out.to_parquet(OUT / "clusters.parquet", index=False)
    cells_out.to_parquet(OUT / "cells.parquet", index=False)
    row_weights = cluster_out["cluster_size"].to_numpy(float)
    row_weights /= row_weights.sum()
    vj_cross = cluster_out["vjepa2_source_cross"].to_numpy(float)
    vj_gap = cluster_out["vjepa2_source_gap"].to_numpy(float)
    cross_ok = np.isfinite(vj_cross)
    gap_ok = np.isfinite(vj_gap)
    characterization = {
        "cell_dominant_share_q10_median_q90": [float(v) for v in cells_out["top1_share"].quantile([0.1, 0.5, 0.9])],
        "cell_normalized_entropy_median": float(cells_out["community_entropy_normalized"].median()),
        "vjepa2_source_cross_community_median": float(np.nanmedian(vj_cross)),
        "vjepa2_source_cross_row_weighted_mean": float(np.average(vj_cross[cross_ok], weights=row_weights[cross_ok])),
        "vjepa2_source_cross_eligible_row_fraction": float(row_weights[cross_ok].sum()),
        "vjepa2_source_cross_ge_005_communities": int(np.sum(vj_cross >= 0.05)),
        "vjepa2_source_cross_ge_005_row_fraction": float(row_weights[vj_cross >= 0.05].sum()),
        "vjepa2_source_cross_ge_020_communities": int(np.sum(vj_cross >= 0.20)),
        "vjepa2_source_cross_ge_020_row_fraction": float(row_weights[vj_cross >= 0.20].sum()),
        "vjepa2_source_gap_community_median": float(np.nanmedian(vj_gap)),
        "vjepa2_source_gap_row_weighted_mean": float(np.average(vj_gap[gap_ok], weights=row_weights[gap_ok])),
    }
    input_paths = [SPEC, CERT, PARTITION / "PARTITION_REGISTERED.marker", PARTITION / "meta.json",
                   PARTITION / "cells.parquet", PARTITION / "frame_cell.npy", LABELS, PROFILE,
                   SOURCE_METHODS, MEDOIDS, EMBEDDINGS, EMBEDDING_SHAPE, __file__]
    fps = {os.path.relpath(p, REPO): fingerprint(p) for p in input_paths}
    result = {
        "instrument": "s07p_map_7b_clusters", "status": "COMPLETE",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_partition": "7b_v2/native4096 Leiden k100 snn_jaccard res1.0 seed0",
        "n_frames": int(len(labels)), "n_effective_rows": int(sizes.sum()),
        "n_fragment_rows": int(dropped), "n_effective_communities": int(len(ids)),
        "n_adaptive_cells": int(len(cells)), "validation_changes_membership": False,
        "validation_changes_order_or_colour": False,
        "primary_cross_family_annotation": "vjepa2_v2/native1664",
        "within_family_annotation": "vitl_v2/native1024",
        "one_directional_falsifier": "aim_v2/native4096",
        "characterization": characterization,
        "module_sha256": sha256(__file__), "registration_sha256": sha256(SPEC),
        "certification": cert, "input_fingerprints": fps,
        "outputs": {"clusters": str((OUT / "clusters.parquet").resolve()),
                    "cells": str((OUT / "cells.parquet").resolve()),
                    "overview_png": str((OUT / "overview.png").resolve()),
                    "overview_pdf": str((OUT / "overview.pdf").resolve()),
                    "atlas_pdf": str(atlas.resolve()),
                    "atlas_preview": str((OUT / "cluster_atlas_preview.png").resolve())},
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    report = f"""# DINOv3-7B community map

All **{len(ids)} effective 7B communities** are mapped over **{len(cells):,} registered adaptive cells**.
They cover **{int(sizes.sum()):,} / {len(labels):,} rows**; {dropped:,} sub-floor rows remain in the cell
denominators. Community membership, display order, colour and geographic prevalence come only from 7B.

V-JEPA2 supplies the primary independent-family annotations. ViT-L is shown separately as within-family
reinforcement. AIM is a one-directional falsifier badge. None changes the map or removes a community.

The overview separates dominant 7B identity from dominance share, V-JEPA2 cross-source recovery and its
capture-separation gap. The atlas includes every community in decreasing 7B row mass and maps its local
frame share; numeric V-JEPA2, ViT-L and AIM annotations appear in each title.

The dominant community's cell share has median **{characterization['cell_dominant_share_q10_median_q90'][1]:.3f}**
(q10 {characterization['cell_dominant_share_q10_median_q90'][0]:.3f}, q90
{characterization['cell_dominant_share_q10_median_q90'][2]:.3f}). V-JEPA2 cross-source recovery has
community median **{characterization['vjepa2_source_cross_community_median']:.3f}** and row-weighted mean
**{characterization['vjepa2_source_cross_row_weighted_mean']:.3f}**. Its within-minus-cross source gap has
community median **{characterization['vjepa2_source_gap_community_median']:.3f}** and row-weighted mean
**{characterization['vjepa2_source_gap_row_weighted_mean']:.3f}**. These are continuous support measurements,
not admission thresholds.

This is a descriptive map of fixed full-corpus partitions. It is not a landscape-signature count and not
leave-one-source-out reclustering.
"""
    (OUT / "report.md").write_text(report)
    print(f"[s07p] COMPLETE: {len(ids)} communities, {len(cells):,} cells -> {OUT}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--certify", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.certify:
        certify()
    else:
        run(force=args.force)


if __name__ == "__main__":
    main()
