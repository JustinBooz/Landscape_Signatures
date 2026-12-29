"""Finite three-seed region-atom construct diagnostic on the existing gather.

This is a development diagnostic on stopping-validation blocks, not an
independent test, semantic certificate, or national rate estimate.  The frozen
selection and query/reference IDs are written before any model is evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import nnls
from scipy.stats import spearmanr
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "graph_pipeline"))
from interrogation.sae import encode_csr  # noqa: E402  production rule, unchanged

GATHER = ROOT / "graph_pipeline/outputs_v2_vitl/region_axes/gather"
MODELS = ROOT / "graph_pipeline/outputs_v2_vitl/region_sae"
PROTOCOL = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/atom_construct_assessment_20261229/protocol.json")
PROTOCOL_SEED = 20261229
ORIGINAL_SEED = 20260902
M = 32768
DIM = 1024
CELLS = 64


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def finite(v):
    v = float(v)
    return v if np.isfinite(v) else None


def quantiles(v):
    v = np.asarray([x for x in v if x is not None], dtype=np.float64)
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), **({k: finite(x) for k, x in zip(
        ("min", "p10", "median", "p90", "max"), np.quantile(v, [0, .1, .5, .9, 1]))} if len(v) else {})}


def corr(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return None
    return finite(np.corrcoef(a[valid], b[valid])[0, 1])


def rank_corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return finite(spearmanr(a, b).statistic)


def score(y, pred):
    y = np.asarray(y, np.float64); pred = np.asarray(pred, np.float64)
    if len(y) < 2:
        return {"n": int(len(y)), "r2": None, "correlation": None}
    den = np.sum((y - y.mean()) ** 2, dtype=np.float64)
    return {"n": int(len(y)), "r2": finite(1 - np.sum((y-pred)**2, dtype=np.float64)/den) if den > 0 else None,
            "correlation": corr(y, pred)}


def firing(y, pred):
    target = np.asarray(y) > 0
    predicted = np.asarray(pred) > 0
    hit = int(np.sum(target & predicted))
    n_pred = int(np.sum(predicted)); n_target = int(np.sum(target))
    return {"precision": hit/n_pred if n_pred else None,
            "recall": hit/n_target if n_target else None,
            "hit": hit, "predicted_positive": n_pred, "target_positive": n_target}


def normalized_rows(raw):
    x = np.asarray(raw, np.float32)
    norm = np.linalg.norm(x, axis=1)
    good = np.all(np.isfinite(x), axis=1) & np.isfinite(norm) & (norm > 1e-6)
    x[~good] = 0
    x[good] /= norm[good, None]
    return x, good


def choose_panel(frames: pd.DataFrame, out: Path):
    """Freeze block split, capped frames, pairs and retrieval IDs before outcomes."""
    sel_path = out / "selection.parquet"
    source_hash = digest_file(GATHER / "frames.parquet")
    protocol_hash = digest_file(PROTOCOL)
    if sel_path.exists():
        selection = pd.read_parquet(sel_path)
        design = json.loads((out / "design.json").read_text())
        if design.get("frames_sha256") != source_hash or design.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("Existing selection is bound to different frames or protocol")
        if design.get("selection_sha256") != digest_file(sel_path) or design.get("fixed_ids_sha256") != digest_file(out / "fixed_ids.npz"):
            raise RuntimeError("Existing fixed selection or IDs were modified")
        return selection, design
    rng0 = np.random.default_rng(ORIGINAL_SEED)
    blocks = np.unique(frames.block5km.values)
    val_blocks = rng0.choice(blocks, size=max(1, int(len(blocks) * .05)), replace=False)
    rng = np.random.default_rng(PROTOCOL_SEED)
    val_blocks = np.sort(val_blocks)
    shuffled = rng.permutation(val_blocks)
    midpoint = len(shuffled) // 2
    if midpoint == 0 or midpoint == len(shuffled):
        raise ValueError("Insufficient validation blocks for two halves")
    chunks = []
    source_values = frames.source.fillna("?").astype(str).to_numpy()
    for half, block_set in (("fit", shuffled[:midpoint]), ("assessment", shuffled[midpoint:])):
        eligible = np.flatnonzero(np.isin(frames.block5km.values, block_set))
        for provider in sorted(np.unique(source_values[eligible])):
            candidates = eligible[source_values[eligible] == provider]
            picked = rng.choice(candidates, size=min(256, len(candidates)), replace=False)
            chunks.extend((int(i), half, provider) for i in np.sort(picked))
    selected = pd.DataFrame(chunks, columns=["frame_index", "half", "source"])
    if selected.empty:
        raise ValueError("No frames selected")
    selected = selected.sort_values(["half", "source", "frame_index"]).reset_index(drop=True)
    selected["uid"] = frames.uid.iloc[selected.frame_index.to_numpy()].to_numpy()
    selected["block5km"] = frames.block5km.iloc[selected.frame_index.to_numpy()].to_numpy()
    selected["panel_frame"] = np.arange(len(selected), dtype=np.int32)
    selected["row_start"] = selected.frame_index.to_numpy(np.int64) * CELLS
    # One cell per query image is selected before codes or reconstruction exist.
    selected["query_cell"] = rng.integers(0, CELLS, len(selected), dtype=np.int16)
    fit = selected.index[selected.half == "fit"].to_numpy()
    assessment = selected.index[selected.half == "assessment"].to_numpy()
    image_queries = np.concatenate([rng.choice(v, min(16, len(v)), replace=False)
        for _, group in selected.loc[assessment].groupby("source", sort=True)
        if len(v := group.index.to_numpy())])
    image_refs = np.concatenate([rng.choice(v, min(128, len(v)), replace=False)
        for _, group in selected.loc[fit].groupby("source", sort=True)
        if len(v := group.index.to_numpy())])
    token_refs = rng.choice(np.concatenate([np.arange(i*CELLS, (i+1)*CELLS) for i in fit]),
                            min(4096, len(fit)*CELLS), replace=False)
    assessment_tokens = np.concatenate([np.arange(i*CELLS, (i+1)*CELLS) for i in assessment])
    if len(assessment_tokens) < 2:
        raise ValueError("Insufficient assessment tokens")
    # Fixed balanced pair design: half provider-matched, half cross-provider.
    providers = selected.source.to_numpy()
    same_l, same_r, cross_l, cross_r = [], [], [], []
    by_provider = {s: assessment_tokens[providers[assessment_tokens//CELLS] == s]
                   for s in sorted(set(providers[assessment]))}
    possible_same = [s for s, v in by_provider.items() if len(v) > 1]
    possible_cross = [s for s, v in by_provider.items() if len(v) and any(len(w) for t,w in by_provider.items() if t != s)]
    for _ in range(8192):
        if possible_same:
            v = by_provider[rng.choice(possible_same)]
            pair = rng.choice(v, 2, replace=False)
            same_l.append(int(pair[0])); same_r.append(int(pair[1]))
        if possible_cross:
            s = rng.choice(possible_cross)
            t = rng.choice([t for t, v in by_provider.items() if t != s and len(v)])
            cross_l.append(int(rng.choice(by_provider[s]))); cross_r.append(int(rng.choice(by_provider[t])))
    # A separate within-image condition exposes trivial local similarity.
    within_frames = rng.choice(assessment, 4096, replace=True)
    within_cells = np.empty((4096, 2), dtype=np.int16)
    within_cells[:, 0] = rng.integers(0, CELLS, size=4096)
    within_cells[:, 1] = (within_cells[:, 0] + rng.integers(1, CELLS, size=4096)) % CELLS
    within_l = within_frames*CELLS + within_cells[:, 0]
    within_r = within_frames*CELLS + within_cells[:, 1]
    if not same_l or not cross_l:
        raise ValueError("Both pair strata need eligible assessment rows")
    np.savez(out / "fixed_ids.npz", image_queries=image_queries, image_refs=image_refs,
             token_refs=token_refs, pair_left=np.asarray(same_l+cross_l),
             pair_right=np.asarray(same_r+cross_r), pair_group=np.asarray([0]*len(same_l)+[1]*len(cross_l)),
             within_left=within_l, within_right=within_r)
    selected.to_parquet(sel_path, index=False)
    design = {"original_blocks": int(len(blocks)), "validation_blocks": int(len(val_blocks)),
              "fit_blocks": int(midpoint), "assessment_blocks": int(len(shuffled)-midpoint),
              "fit_frame_count": int(len(fit)), "assessment_frame_count": int(len(assessment)),
              "source_half_counts": {f"{h}:{s}": int(n) for (h,s),n in selected.groupby(["half","source"]).size().items()},
              "selection_seed": PROTOCOL_SEED, "original_validation_seed": ORIGINAL_SEED,
              "original_validation_fraction": .05, "pairs": len(same_l)+len(cross_l),
              "frames_sha256": source_hash, "protocol_sha256": protocol_hash,
              "selection_sha256": digest_file(sel_path), "fixed_ids_sha256": digest_file(out / "fixed_ids.npz"),
              "historical_split_receipt": "Inferred from common s36_region_sae.py split_rows default; original block-index receipt not independently checked"}
    write_json(out / "design.json", design)
    return selected, design


def materialize_input(selection, out):
    path = out / "input_normalized.npy"
    valid_path = out / "valid.npy"
    receipt_path = out / "input_receipt.json"
    if path.exists() and valid_path.exists() and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        source_stat = (GATHER / "fit8_aligned.npy").stat()
        if receipt.get("source_size") != source_stat.st_size or receipt.get("source_mtime_ns") != source_stat.st_mtime_ns:
            raise RuntimeError("Source feature file changed since selected input was materialized")
        return np.load(path, mmap_mode="r"), np.load(valid_path), receipt
    source = np.load(GATHER / "fit8_aligned.npy", mmap_mode="r")
    if source.shape != (12_800_000, DIM):
        raise ValueError(f"Unexpected gather shape {source.shape}")
    n = len(selection)*CELLS
    if n*DIM*source.dtype.itemsize > 1_000_000_000:
        raise ValueError("Selected feature logical read exceeds 1 GB")
    tmp = out / "input_normalized.tmp.npy"
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, DIM))
    valid = np.zeros(n, bool)
    h = hashlib.sha256()
    nonfinite = zero = 0
    for first in range(0, len(selection), 64):
        frame_idx = selection.frame_index.iloc[first:first+64].to_numpy(np.int64)
        rows = (frame_idx[:, None]*CELLS + np.arange(CELLS)[None, :]).ravel()
        raw = np.asarray(source[rows], np.float32)
        good_finite = np.all(np.isfinite(raw), axis=1)
        norm = np.linalg.norm(raw, axis=1)
        nonfinite += int((~good_finite | ~np.isfinite(norm)).sum())
        zero += int((good_finite & np.isfinite(norm) & (norm <= 1e-6)).sum())
        normed, good = normalized_rows(raw)
        start = first*CELLS
        x[start:start+len(rows)] = normed
        valid[start:start+len(rows)] = good
        h.update(normed.tobytes())
    x.flush(); del x
    tmp.replace(path)
    np.save(valid_path, valid)
    receipt = {"source_path": str(GATHER / "fit8_aligned.npy"), "source_shape": list(source.shape),
               "source_dtype": str(source.dtype), "selected_feature_logical_bytes": int(n*DIM*source.dtype.itemsize),
               "source_size": (GATHER / "fit8_aligned.npy").stat().st_size,
               "source_mtime_ns": (GATHER / "fit8_aligned.npy").stat().st_mtime_ns,
               "selected_normalized_sha256": h.hexdigest(), "selected_rows": n,
               "nonfinite_rows": nonfinite, "zero_rows": zero, "valid_rows": int(valid.sum())}
    write_json(receipt_path, receipt)
    return np.load(path, mmap_mode="r"), valid, receipt


def seed_paths(out, seed):
    d = out / f"seed{seed}"
    d.mkdir(exist_ok=True)
    return d


def evaluate_seed(seed, out, x, valid, selection, device, input_sha):
    d = seed_paths(out, seed)
    done = d / "receipt.json"
    if done.exists():
        receipt = json.loads(done.read_text())
        if receipt.get("selected_normalized_sha256") != input_sha:
            raise RuntimeError(f"Seed {seed} encoding belongs to another input selection")
        return receipt
    start = time.time()
    pp = MODELS / f"lattice8_vitl_m32768_k64_s{seed}_conv/params.pt"
    param_hash = digest_file(pp)
    p = torch.load(pp, map_location=device, weights_only=False)
    if p["_meta"]["dict_size"] != M or p["_meta"]["k"] != 64:
        raise ValueError("Unexpected model dimensions")
    model_meta = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in p["_meta"].items()}
    n = len(x); valid_idx = np.flatnonzero(valid)
    # The production encoder is unchanged. Invalid rows are absent from its input;
    # returned codes are expanded back to fixed panel row IDs afterward.
    def batches():
        for i in range(0, len(valid_idx), 512):
            yield np.asarray(x[valid_idx[i:i+512]], np.float32)
    encoded = encode_csr(p, batches(), len(valid_idx), batch=512)
    coo = encoded.tocoo()
    codes = sparse.csr_matrix((coo.data, (valid_idx[coo.row], coo.col)), shape=(n, M), dtype=np.float32)
    codes.sort_indices()
    sparse.save_npz(d / "codes.npz", codes, compressed=True)
    del encoded, coo
    tmp = d / "reconstruction.tmp.npy"
    recon = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, DIM))
    w = p["W_dec"].detach().cpu().numpy().astype(np.float32)
    bias = p["b_dec"].detach().cpu().numpy().astype(np.float32)
    for i in range(0, n, 2048):
        recon[i:i+2048] = np.asarray(codes[i:i+2048] @ w, np.float32) + bias
    recon.flush(); del recon, w, bias, p
    tmp.replace(d / "reconstruction.npy")
    reconstruction = np.load(d / "reconstruction.npy", mmap_mode="r")
    metrics = reconstruction_metrics(x, reconstruction, codes, valid, selection)
    write_json(d / "reconstruction_metrics.json", metrics)
    receipt = {"seed": seed, "params_path": str(pp), "params_sha256": param_hash,
               "selected_normalized_sha256": input_sha,
               "codes_nnz": int(codes.nnz), "mean_l0_valid": finite(codes.nnz/max(valid.sum(),1)),
               "fraction_at_256_cap": finite(np.mean(np.diff(codes.indptr)[valid] == 256)),
               "model_meta": model_meta,
               "threshold": "interrogation.sae.encode_csr production rule", "seconds": time.time()-start,
               "ru_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "codes_sha256": digest_file(d / "codes.npz"),
               "reconstruction_sha256": digest_file(d / "reconstruction.npy")}
    write_json(done, receipt)
    return receipt


def reconstruction_metrics(x, recon, codes, valid, selection):
    n = len(x)
    labels = np.repeat(selection.source.to_numpy(), CELLS)
    halves = np.repeat(selection.half.to_numpy(), CELLS)
    cells = np.tile(np.arange(CELLS), len(selection))
    groups = {"overall": np.ones(n, bool)}
    groups.update({f"half:{h}": halves == h for h in ("fit", "assessment")})
    groups.update({f"provider:{s}": labels == s for s in sorted(set(labels))})
    groups.update({f"cell:{c}": cells == c for c in range(CELLS)})
    groups.update({f"half:{h}:provider:{s}": (halves == h) & (labels == s)
                   for h in ("fit", "assessment") for s in sorted(set(labels))})
    groups.update({f"half:{h}:cell:{c}": (halves == h) & (cells == c)
                   for h in ("fit", "assessment") for c in range(CELLS)})
    # Float64 first and second moments yield a correctly centered full-panel
    # denominator, including when the mean is not zero.
    acc = {k: {"n": 0, "sum": np.zeros(DIM, np.float64), "sum_sq": 0., "error_sq": 0.,
               "errors": [], "cosines": [], "l0": []} for k in groups}
    l0_all = np.diff(codes.indptr)
    for i in range(0, n, 2048):
        j = min(n, i+2048)
        xx = np.asarray(x[i:j], np.float64)
        rr = np.asarray(recon[i:j], np.float64)
        err = np.sum((xx-rr)**2, axis=1, dtype=np.float64)
        rnorm = np.linalg.norm(rr, axis=1)
        cosine = np.sum(xx*rr, axis=1) / np.maximum(rnorm, 1e-12)
        for name, mask in groups.items():
            take = mask[i:j] & valid[i:j]
            if not take.any():
                continue
            aa = acc[name]; yy = xx[take]
            aa["n"] += int(take.sum()); aa["sum"] += yy.sum(axis=0, dtype=np.float64)
            aa["sum_sq"] += float(np.sum(yy*yy, dtype=np.float64))
            aa["error_sq"] += float(err[take].sum(dtype=np.float64))
            aa["errors"].append(err[take]); aa["cosines"].append(cosine[take]); aa["l0"].append(l0_all[i:j][take])
    result = {}
    for name, aa in acc.items():
        den = aa["sum_sq"] - float(np.dot(aa["sum"], aa["sum"]))/max(aa["n"], 1)
        result[name] = {"n_valid": aa["n"], "centered_denominator": finite(den),
                        "fvu": finite(aa["error_sq"]/den) if den > 0 else None,
                        "squared_error": quantiles(np.concatenate(aa["errors"]) if aa["errors"] else []),
                        "cosine": quantiles(np.concatenate(aa["cosines"]) if aa["cosines"] else []),
                        "l0": quantiles(np.concatenate(aa["l0"]) if aa["l0"] else [])}
    return result


def row_cosine_dense(a, b):
    den = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
    return np.sum(a*b, axis=1)/np.maximum(den, 1e-12)


def pair_metrics(out, x, valid, selection, codes, recon):
    ids = np.load(out / "fixed_ids.npz")
    l = np.concatenate((ids["pair_left"], ids["within_left"]))
    r = np.concatenate((ids["pair_right"], ids["within_right"]))
    group = np.concatenate((ids["pair_group"], np.full(len(ids["within_left"]), 2)))
    keep = valid[l] & valid[r]
    l, r, group = l[keep], r[keep], group[keep]
    native = row_cosine_dense(np.asarray(x[l]), np.asarray(x[r]))
    result = {"n_planned": int(len(keep)), "n_valid": int(len(l)), "groups": {}}
    series = {"input": native}
    for seed in range(3):
        c = codes[seed]
        dot = c[l].multiply(c[r]).sum(axis=1).A.ravel()
        norms = np.sqrt(c.multiply(c).sum(axis=1)).A.ravel()
        series[f"code_s{seed}"] = dot/np.maximum(norms[l]*norms[r], 1e-12)
        rr = recon[seed]
        series[f"reconstruction_s{seed}"] = row_cosine_dense(np.asarray(rr[l]), np.asarray(rr[r]))
    # Input cosine bands show whether apparent correlation is concentrated in
    # trivially similar pairs; within-image is reported separately.
    bands = np.digitize(native, [-.25, 0, .25, .5, .75, .9])
    for g, mask in (("provider_matched", group == 0), ("cross_provider", group == 1),
                    ("same_image", group == 2)):
        result["groups"][g] = {"n": int(mask.sum()), "spearman_of_pairwise_cosines": {
            f"{a}__{b}": rank_corr(series[a][mask], series[b][mask])
            for i, a in enumerate(series) for b in list(series)[i+1:]},
            "input_cosine": quantiles(native[mask]),
            "input_cosine_bands": {str(b): {"n": int((mask & (bands == b)).sum()),
                "code_s0_vs_input": rank_corr(series["code_s0"][mask & (bands == b)], native[mask & (bands == b)])}
                for b in range(7)}}
    write_json(out / "pair_metrics.json", result)
    return result


def mean_codes(c, frame_ids):
    chunks = [sparse.csr_matrix(c[i*CELLS:(i+1)*CELLS].sum(axis=0) / CELLS) for i in frame_ids]
    return sparse.vstack(chunks, format="csr")


def cosine_top10(q, r, sparse_mode=False):
    if sparse_mode:
        qn = np.sqrt(q.multiply(q).sum(axis=1)).A.ravel()
        rn = np.sqrt(r.multiply(r).sum(axis=1)).A.ravel()
        sim = (q @ r.T).toarray() / np.maximum(qn[:,None]*rn[None,:], 1e-12)
    else:
        q = np.asarray(q, np.float32); r = np.asarray(r, np.float32)
        qn = np.linalg.norm(q, axis=1); rn = np.linalg.norm(r, axis=1)
        sim = (q @ r.T) / np.maximum(qn[:,None]*rn[None,:], 1e-12)
    order = np.argsort(-sim, axis=1, kind="stable")[:, :min(10, r.shape[0])]
    return order, np.take_along_axis(sim, order, axis=1), sim


def retrieval_metrics(out, x, valid, selection, codes, recon):
    ids = np.load(out / "fixed_ids.npz")
    iq = ids["image_queries"]; ir = ids["image_refs"]
    tq = iq*CELLS + selection.query_cell.to_numpy()[iq]
    tr = ids["token_refs"]
    frame_valid = valid.reshape(-1, CELLS).all(axis=1)
    image_take_q = frame_valid[iq]; image_take_r = frame_valid[ir]
    region_take_q = valid[tq]; region_take_r = valid[tr]
    rows = []
    for level, qids, rids in (("image", iq[image_take_q], ir[image_take_r]),
                              ("region", tq[region_take_q], tr[region_take_r])):
        if len(qids) == 0 or len(rids) == 0:
            continue
        representations = {}
        if level == "image":
            representations["input"] = (np.stack([np.asarray(x[i*CELLS:(i+1)*CELLS]).mean(axis=0) for i in qids]),
                                        np.stack([np.asarray(x[i*CELLS:(i+1)*CELLS]).mean(axis=0) for i in rids]), False)
            for s in range(3):
                representations[f"reconstruction_s{s}"] = (np.stack([np.asarray(recon[s][i*CELLS:(i+1)*CELLS]).mean(axis=0) for i in qids]),
                                                           np.stack([np.asarray(recon[s][i*CELLS:(i+1)*CELLS]).mean(axis=0) for i in rids]), False)
                representations[f"code_s{s}"] = (mean_codes(codes[s], qids), mean_codes(codes[s], rids), True)
        else:
            representations["input"] = (np.asarray(x[qids]), np.asarray(x[rids]), False)
            for s in range(3):
                representations[f"reconstruction_s{s}"] = (np.asarray(recon[s][qids]), np.asarray(recon[s][rids]), False)
                representations[f"code_s{s}"] = (codes[s][qids], codes[s][rids], True)
        tops = {}
        for name, (q, r, is_sparse) in representations.items():
            tops[name] = cosine_top10(q, r, is_sparse)
        for pos, qid in enumerate(qids):
            item = {"level": level, "query_panel_id": int(qid), "query_uid": str(selection.uid.iloc[qid if level == "image" else qid//CELLS]),
                    "source": str(selection.source.iloc[qid if level == "image" else qid//CELLS])}
            native = set(tops["input"][0][pos].tolist())
            for name, (indices, scores, full_scores) in tops.items():
                item[f"{name}_top10_ids"] = [int(rids[i]) for i in indices[pos]]
                item[f"{name}_top10_scores"] = [float(v) for v in scores[pos]]
                if name != "input":
                    item[f"{name}_overlap_input"] = len(native & set(indices[pos].tolist())) / min(10, len(rids))
                    item[f"{name}_full_score_spearman_input"] = rank_corr(tops["input"][2][pos], full_scores[pos])
                cutoff = scores[pos, -1]
                item[f"{name}_top10_cutoff_ties"] = int(np.sum(np.isclose(full_scores[pos], cutoff, rtol=0, atol=1e-7)))
            for kind in ("code", "reconstruction"):
                for a in range(3):
                    for b in range(a+1, 3):
                        ka, kb = f"{kind}_s{a}", f"{kind}_s{b}"
                        item[f"{ka}_{kb}_overlap"] = len(set(tops[ka][0][pos]) & set(tops[kb][0][pos])) / min(10, len(rids))
            rows.append(item)
    pd.DataFrame(rows).to_parquet(out / "retrieval_queries.parquet", index=False)
    summary = {"n_image_queries": int(sum(r["level"] == "image" for r in rows)),
               "n_region_queries": int(sum(r["level"] == "region" for r in rows)),
               "chance_top10_overlap": {"image": min(10, int(image_take_r.sum()))/max(int(image_take_r.sum()), 1),
                                        "region": min(10, int(region_take_r.sum()))/max(int(region_take_r.sum()), 1)},
               "overlap_quantiles": {k: quantiles([r[k] for r in rows if k in r])
                  for k in sorted({k for r in rows for k in r if k.endswith("_overlap_input") or k.endswith("_overlap")})}}
    # IDs for fixed random, highest agreement and highest disagreement examples.
    rng = np.random.default_rng(PROTOCOL_SEED + 3)
    examples = {}
    for level in ("image", "region"):
        subset = [r for r in rows if r["level"] == level]
        if not subset:
            continue
        key = "code_s0_overlap_input"
        ranked = sorted(subset, key=lambda r: (r[key], r["query_panel_id"]))
        examples[level] = {"disagreement": [r["query_panel_id"] for r in ranked[:min(8,len(ranked))]],
                           "agreement": [r["query_panel_id"] for r in ranked[-min(8,len(ranked)):]],
                           "fixed_random": [r["query_panel_id"] for r in rng.choice(subset, min(8,len(subset)), replace=False)]}
    summary["illustrative_query_ids"] = examples
    summary["scope"] = "Regional representation analogue only; deployed search uses threshold SAE, retained-cell L2 codes, H/Q solve, axes, and unwhitened Euclidean capture-profile ranking."
    write_json(out / "retrieval_summary.json", summary)
    return summary


def atom_panel(out, codes, valid, selection):
    c0 = codes[0]
    fit_mask = (np.repeat(selection.half.to_numpy() == "fit", CELLS) & valid)
    fit_ids = np.flatnonzero(fit_mask)
    fit = [c[fit_ids] for c in codes]
    supports = np.diff(fit[0].tocsc().indptr)
    active = np.flatnonzero(supports > 0)
    rng = np.random.default_rng(PROTOCOL_SEED)
    q = np.quantile(supports[active], [.25, .5, .75]) if len(active) else [0, 0, 0]
    # Rank boundaries keep all four observed-only strata populated even when
    # integer occurrence counts tie at a quartile boundary.
    ordered = active[np.lexsort((active, supports[active]))]
    strata = np.array_split(ordered, 4)
    focal = []
    for quartile in range(4):
        pool = strata[quartile]
        focal.extend((int(a), quartile) for a in rng.choice(pool, min(64, len(pool)), replace=False))
    providers = np.repeat(selection.source.to_numpy(), CELLS)[fit_ids]
    provider_counts = {s: int((providers == s).sum()) for s in sorted(set(providers))}
    provider_support = {s: np.diff(fit[0][providers == s].tocsc().indptr) for s in provider_counts}
    panel_rows = []
    for atom in range(M):
        per = {s: int(arr[atom]) for s, arr in provider_support.items()}
        total = int(supports[atom])
        panel_rows.append({"atom": atom, "fit_support": total, "fit_occurrence_rate": total/max(len(fit_ids), 1),
                           "provider_support_json": json.dumps(per, sort_keys=True),
                           "max_provider_share": max(per.values())/total if total else None,
                           "inactive": total == 0})
    pd.DataFrame(panel_rows).to_parquet(out / "seed0_all_atom_support.parquet", index=False)
    write_json(out / "focal_atoms.json", {"focal": [{"atom": a, "quartile": q} for a,q in focal],
                                           "quartile_boundaries_support": list(map(float, q)),
                                           "quartile_rule": "Observed atoms ranked by fit support, ties by atom ID, then split into four equal-count strata; support boundaries describe values and do not define membership",
                                           "active_atoms": int(len(active)), "unobserved_fraction": 1-len(active)/M,
                                           "fit_rows": int(len(fit_ids)), "provider_rows": provider_counts})
    return focal, fit_ids


def top_matches(left, right, focal, self_exclude=False):
    """Coactivation cosine in 32-focal rectangular slabs; never M by M."""
    ln = np.sqrt(left.multiply(left).sum(axis=0)).A.ravel()
    rn = np.sqrt(right.multiply(right).sum(axis=0)).A.ravel()
    answers = {}
    for start in range(0, len(focal), 32):
        atoms = [a for a, _ in focal[start:start+32]]
        dots = (left[:, atoms].T @ right).toarray()
        sim = dots / np.maximum(ln[atoms,None]*rn[None,:], 1e-12)
        for i, atom in enumerate(atoms):
            if self_exclude:
                sim[i, atom] = -np.inf
            if ln[atom] <= 0:
                answers[atom] = []
                continue
            eligible = np.flatnonzero(rn > 0)
            if len(eligible) == 0:
                answers[atom] = []
                continue
            order = eligible[np.argsort(-sim[i,eligible], kind="stable")[:4]]
            answers[atom] = [(int(j), float(sim[i,j])) for j in order]
    return answers


def association_metrics(out, codes, valid, selection):
    focal, fit_ids = atom_panel(out, codes, valid, selection)
    assess_mask = np.repeat(selection.half.to_numpy() == "assessment", CELLS) & valid
    assess_ids = np.flatnonzero(assess_mask)
    providers = np.repeat(selection.source.to_numpy(), CELLS)[assess_ids]
    cells = assess_ids % CELLS
    rng = np.random.default_rng(PROTOCOL_SEED + 1)
    permutations = np.arange(len(assess_ids))
    for s in sorted(set(providers)):
        for cell in range(CELLS):
            idx = np.flatnonzero((providers == s) & (cells == cell))
            permutations[idx] = rng.permutation(idx)
    fit = [c[fit_ids] for c in codes]
    assess = [c[assess_ids] for c in codes]
    supports = [np.diff(c.tocsc().indptr) for c in fit]
    records = []
    partner_counts = {}
    for other_seed in (0, 1, 2):
        matches = top_matches(fit[0], fit[other_seed], focal, self_exclude=(other_seed == 0))
        partner_counts[str(other_seed)] = {}
        for atom, quartile in focal:
            yfit = fit[0][:, atom].toarray().ravel().astype(np.float64)
            y = assess[0][:, atom].toarray().ravel().astype(np.float64)
            choices = matches[atom]
            for partner, _ in choices:
                key = str(partner)
                partner_counts[str(other_seed)][key] = partner_counts[str(other_seed)].get(key, 0) + 1
            # Frequency comparator is selected by fit occurrence only. Exclude
            # best-four matches; the same-seed comparator also excludes self.
            forbidden = ({atom} if other_seed == 0 else set()) | {j for j, _ in choices}
            eligible = np.flatnonzero(supports[other_seed] > 0)
            eligible = eligible[~np.isin(eligible, list(forbidden))]
            comparator = (int(eligible[np.argmin(np.abs(supports[other_seed][eligible].astype(np.int64)-int(supports[0][atom])))])
                          if len(eligible) else None)
            for k in (1, 4, 0):
                take = choices[:k] if k else ([(comparator, None)] if comparator is not None else [])
                if not take:
                    continue
                pred_atoms = [j for j, _ in take]
                xfit = fit[other_seed][:, pred_atoms].toarray().astype(np.float64)
                xa = assess[other_seed][:, pred_atoms].toarray().astype(np.float64)
                coef = nnls(xfit, yfit)[0] if np.any(yfit) and np.any(xfit) else np.zeros(len(take))
                pred = xa @ coef
                positive = y > 0
                shuffled = pred[permutations]
                records.append({"focal_atom": atom, "quartile": quartile, "other_seed": other_seed,
                                "top_k": k, "comparison": "frequency_matched" if k == 0 else ("within_seed" if other_seed == 0 else "cross_seed"),
                                "matched_atoms": json.dumps(pred_atoms),
                                "match_cosines": json.dumps([v for _,v in take]),
                                "coefficients": json.dumps(coef.tolist()), "fit_n": len(yfit),
                                "fit_target_positive": int((yfit > 0).sum()), "assessment_n": len(y),
                                "assessment_target_positive": int(positive.sum()),
                                "fit_target_activation_mass": float(yfit.sum()),
                                "assessment_target_activation_mass": float(y.sum()),
                                "fit": score(yfit, xfit @ coef), "all": score(y, pred),
                                "positive": score(y[positive], pred[positive]),
                                "shuffled_all": score(y, shuffled),
                                "shuffled_positive": score(y[positive], shuffled[positive]),
                                "firing": firing(y, pred), "shuffled_firing": firing(y, shuffled)})
    # Nested score dictionaries are encoded explicitly for portable Parquet.
    for record in records:
        for name in ("fit", "all", "positive", "shuffled_all", "shuffled_positive", "firing", "shuffled_firing"):
            value = record.pop(name)
            for field, v in value.items():
                record[f"{name}_{field}"] = v
    pd.DataFrame(records).to_parquet(out / "activation_associations.parquet", index=False)
    summary = {"focal_atoms": len(focal), "records": len(records), "assessment_rows": len(assess_ids),
               "shuffled_control": "Assessment predictions permuted within provider x cell; targets fixed",
               "shuffled_fixed_point_fraction": finite(np.mean(permutations == np.arange(len(permutations)))),
               "threshold_sensitivity": "UNMEASURED; only frozen production threshold was encoded",
               "partner_reuse": {s: {"unique_top4_partners": len(v), "most_reused": sorted(v.items(), key=lambda z: (-z[1], int(z[0])))[:20]}
                                 for s,v in partner_counts.items()},
               "by_seed_topk": {f"s{s}_top{k}": {"r2": quantiles([r["all_r2"] for r in records if r["other_seed"] == s and r["top_k"] == k]),
                                                  "positive_r2": quantiles([r["positive_r2"] for r in records if r["other_seed"] == s and r["top_k"] == k]),
                                                  "shuffled_r2": quantiles([r["shuffled_all_r2"] for r in records if r["other_seed"] == s and r["top_k"] == k]),
                                                  "firing_precision": quantiles([r["firing_precision"] for r in records if r["other_seed"] == s and r["top_k"] == k]),
                                                  "firing_recall": quantiles([r["firing_recall"] for r in records if r["other_seed"] == s and r["top_k"] == k]),
                                                  "activation_mass_weighted_r2": finite(np.average(
                                                      [r["all_r2"] for r in records if r["other_seed"] == s and r["top_k"] == k and r["all_r2"] is not None],
                                                      weights=[r["assessment_target_activation_mass"] for r in records if r["other_seed"] == s and r["top_k"] == k and r["all_r2"] is not None]))
                                                      if any(r["other_seed"] == s and r["top_k"] == k and r["all_r2"] is not None and r["assessment_target_activation_mass"] > 0 for r in records) else None}
                                  for s in (0,1,2) for k in (0,1,4)}}
    write_json(out / "association_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; set CUDA_VISIBLE_DEVICES to the GPU 1 UUID")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "selection.parquet").exists():
        frames = pd.read_parquet(GATHER / "frames.parquet", columns=["uid", "source", "block5km"])
    else:
        frames = None
    selection, design = choose_panel(frames, out)
    x, valid, input_receipt = materialize_input(selection, out)
    for seed in range(3):
        receipt = evaluate_seed(seed, out, x, valid, selection, args.device, input_receipt["selected_normalized_sha256"])
        print(json.dumps({"seed_complete": seed, "seconds": receipt["seconds"]}), flush=True)
    codes = [sparse.load_npz(seed_paths(out, s) / "codes.npz").tocsr() for s in range(3)]
    recon = [np.load(seed_paths(out, s) / "reconstruction.npy", mmap_mode="r") for s in range(3)]
    pair = pair_metrics(out, x, valid, selection, codes, recon)
    retrieval = retrieval_metrics(out, x, valid, selection, codes, recon)
    associations = association_metrics(out, codes, valid, selection)
    write_json(out / "summary.json", {"scope": "Stopping-validation development diagnostic; no independent, semantic, national, or repeat claim",
              "design": design, "input": input_receipt, "seed_receipts": [json.loads((seed_paths(out,s)/"receipt.json").read_text()) for s in range(3)],
              "pairs": pair, "retrieval": retrieval, "associations": associations,
              "script_sha256": digest_file(Path(__file__)), "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print("complete", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
