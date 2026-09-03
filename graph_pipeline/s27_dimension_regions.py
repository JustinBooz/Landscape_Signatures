#!/usr/bin/env python
"""s27_dimension_regions — stage 1: the per-place VARIETY field on a metric lattice.

Registered frame (GEOMETRY_COMPLETION_PLAN §4.1): estimation sites are a lattice in
EPSG:2056 at pitch P with overlapping metric discs of radius R > P. No h3 cell, canton
or municipality enters estimation. Scene = exact-LV95-coordinate group; representative
frame = lowest row index (the M4 convention). Every site draws a MATCHED number of
scenes — the 2026-08-11 estimator measurements (ANALYSIS_SEQUENCE §2) showed effective
rank grows without bound in n, so unmatched counts are not comparable across places.
Sites below the matched count are EXCLUDED and reported, never padded.

Per site this emits the full eigen-spectrum, the leading subspace basis (for the
continuity/rotation field and the ruler-validity map), the matched-n variety scalars
(rank90, participation ratio), TwoNN on the same matched sample, and diagnostics
(available scenes, road density, land-cover entropy, source entropy). The report
computes the registered capture gate: association of variety with available-scene
count, raw and partial on urbanity covariates (bar: partial <= 0.10).

Checkpointed in shards; resumable; --limit for smoke runs. GPU (batched eigh) with
CPU fallback. Stage 2 (segmentation into R_dim/R_grad/R_joint) is a separate run
mode, implemented after the fields exist on all backbones.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import rigor  # noqa: E402


def log(m):
    print(f"[s27] {m}", flush=True)


def site_seed(base, ix, iy):
    h = hashlib.sha1(f"{base}:{ix}:{iy}".encode()).hexdigest()
    return int(h[:8], 16)


def build_scene_table(man):
    """Scene = exact coordinate group; representative = lowest row index (M4)."""
    e = man.lv95_easting.to_numpy(np.float64)
    n = man.lv95_northing.to_numpy(np.float64)
    ok = np.isfinite(e) & np.isfinite(n)
    if "is_zero_vector" in man:
        ok &= ~man.is_zero_vector.to_numpy(bool)
    key = np.stack([np.round(e * 1000).astype(np.int64),
                    np.round(n * 1000).astype(np.int64)], axis=1)
    rows = np.flatnonzero(ok)
    k = key[rows]
    order = np.lexsort((k[:, 1], k[:, 0]))
    ks, rs = k[order], rows[order]
    new = np.r_[True, (np.diff(ks[:, 0]) != 0) | (np.diff(ks[:, 1]) != 0)]
    gid = np.cumsum(new) - 1
    n_scenes = gid[-1] + 1
    rep = np.full(n_scenes, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(rep, gid, rs)
    first = np.flatnonzero(new)
    return rep, e[rs[first]], n[rs[first]]


def stage_rotation(a):
    """Continuity, manifold-native half: how fast the local subspace ROTATES
    between neighbouring lattice sites. Principal angles between the persisted
    rank-32 bases of 8-neighbourhood site pairs. CPU; minutes."""
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    B = np.load(os.path.join(out_dir, "variety_field_bases_fp16.npy"))
    assert len(F) == len(B), "sites/bases mismatch"
    out_pq = os.path.join(out_dir, "variety_field_rotation.parquet")
    if os.path.exists(out_pq):
        log(f"complete: {out_pq} exists — skipping")
        return
    pos = {(int(r.gx), int(r.gy)): i for i, r in F.iterrows()}
    # orthonormalize once per site (bases are near-orthonormal; QR cleans fp16)
    log(f"orthonormalizing {len(B)} bases (rank {B.shape[1]}, d {B.shape[2]})")
    Q = np.empty(B.shape, np.float32)
    for i in range(len(B)):
        Q[i] = np.linalg.qr(B[i].astype(np.float32).T)[0].T
    pairs = []
    for (gx, gy), i in pos.items():
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = pos.get((gx + dx, gy + dy))
            if j is not None:
                pairs.append((i, j))
    log(f"{len(pairs)} neighbour pairs")
    rec = []
    for i, j in pairs:
        s = np.linalg.svd(Q[i] @ Q[j].T, compute_uv=False)
        ang = np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))
        rec.append({"site_a": int(F.site_id.iloc[i]), "site_b": int(F.site_id.iloc[j]),
                    "theta1_deg": float(ang[0]), "theta_mean_deg": float(ang.mean()),
                    "chordal": float(np.sqrt(np.sum(np.sin(np.radians(ang)) ** 2)))})
    D = pd.DataFrame(rec)
    D.to_parquet(out_pq, index=False)
    # per-site rotation intensity = mean chordal distance to its neighbours
    m = pd.concat([D.rename(columns={"site_a": "site", "chordal": "c"})[["site", "c"]],
                   D.rename(columns={"site_b": "site", "chordal": "c"})[["site", "c"]]])
    rot = m.groupby("site")["c"].mean().rename("rotation_chordal")
    F2 = F.merge(rot, left_on="site_id", right_index=True, how="left")
    F2.to_parquet(os.path.join(out_dir, "variety_field_sites.parquet"), index=False)
    log(f"wrote {out_pq}; rotation_chordal added to sites "
        f"(median theta1 {D.theta1_deg.median():.1f} deg, "
        f"mean angle {D.theta_mean_deg.median():.1f} deg)")


def stage_splithalf(a, tor):
    """Split-half reliability (L8): re-measure every qualifying site TWICE from
    DISJOINT halves of its available scenes (deterministic parity split), matched
    n per half. Reports the cross-half correlation of each field quantity — the
    check that distinguishes 'field of the landscape' from 'field of the noise'."""
    import pyarrow.parquet as pq
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    out_pq = os.path.join(out_dir, "variety_field_splithalf.parquet")
    if os.path.exists(out_pq):
        log(f"complete: {out_pq} exists — skipping")
        return
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    avail = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"] +
                          (["is_zero_vector"] if "is_zero_vector" in avail else []))
    n_rows = len(man)
    shp = json.load(open(os.path.join(config.OUTPUT_DIR,
                                      "embeddings_normed_shape.json")))
    d = int(shp["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))
    rep, se, sn = build_scene_table(man)
    del man
    n_half = a.n_scenes // 2
    P, R = a.pitch_m, a.radius_m
    e0 = se.min() if len(se) else 0.0
    n0 = sn.min() if len(sn) else 0.0

    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([se, sn]))
    rows_out = []
    t0 = time.time()
    B = a.batch
    batch_X, batch_site, batch_half = [], [], []

    def gram_stats(Xb):
        n = Xb.shape[1]
        if tor is not None:
            t = tor.from_numpy(Xb).cuda()
            t = t - t.mean(1, keepdim=True)
            G = tor.matmul(t, t.transpose(1, 2)) / (n - 1)
            w = tor.linalg.eigvalsh(G).flip(1).clamp(min=0).cpu().numpy().astype(np.float64)
            del t, G
        else:
            Xc = Xb - Xb.mean(1, keepdims=True)
            G = np.einsum("bik,bjk->bij", Xc, Xc) / (n - 1)
            w = np.linalg.eigvalsh(G)[:, ::-1].clip(min=0)
        p = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
        r90 = np.array([np.searchsorted(np.cumsum(pi), 0.90) + 1 for pi in p])
        pr = 1.0 / np.maximum((p ** 2).sum(1), 1e-12)
        return r90, pr

    def run_b():
        nonlocal batch_X, batch_site, batch_half
        if not batch_X:
            return
        Xb = np.stack(batch_X)
        r90, pr = gram_stats(Xb)
        for b in range(len(batch_site)):
            tw = np.nan
            try:
                tw = float(rigor.twonn_intrinsic_dimension(Xb[b]))
            except Exception:
                pass
            rows_out.append({"site_id": batch_site[b], "half": batch_half[b],
                             "rank90": float(r90[b]), "pr": float(pr[b]),
                             "twonn": tw})
        batch_X, batch_site, batch_half = [], [], []

    n_skip = 0
    for _, r in F.iterrows():
        cand = tree.query_ball_point([r.e, r.n], a.radius_m)
        cand = np.asarray(cand, dtype=np.int64)
        parity = cand % 2
        halves = (cand[parity == 0], cand[parity == 1])
        if len(halves[0]) < n_half or len(halves[1]) < n_half:
            n_skip += 1
            continue
        for h, hsel in enumerate(halves):
            rng = np.random.default_rng(site_seed(a.seed + 7 + h,
                                                  int(r.gx), int(r.gy)))
            pick = hsel[rng.choice(len(hsel), n_half, replace=False)]
            rows = np.sort(rep[pick])
            batch_X.append(np.asarray(emb[rows], dtype=np.float32))
            batch_site.append(int(r.site_id))
            batch_half.append(h)
            if len(batch_X) >= B:
                run_b()
        if len(rows_out) and len(rows_out) % 960 == 0:
            log(f"  {len(rows_out)//2} sites split ({time.time()-t0:.0f}s)")
    run_b()
    D = pd.DataFrame(rows_out)
    D.to_parquet(out_pq, index=False)
    W = D.pivot_table(index="site_id", columns="half",
                      values=["rank90", "pr", "twonn"])
    rel = {}
    for q in ("rank90", "pr", "twonn"):
        x, y = W[(q, 0)].to_numpy(), W[(q, 1)].to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        rel[q] = {"pearson": float(np.corrcoef(x[m], y[m])[0, 1]),
                  "spearman": float(pd.Series(x[m]).corr(pd.Series(y[m]),
                                                         method="spearman")),
                  "n_sites": int(m.sum())}
    rep_j = {"variant": config.VARIANT, "tag": tag, "n_half": n_half,
             "sites_split": int(len(W)), "sites_skipped_thin_half": int(n_skip),
             "reliability": rel, "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(out_dir, "variety_field_splithalf_report.json"), "w") as f:
        json.dump(rep_j, f, indent=2)
    log(f"wrote {out_pq} ({len(W)} sites, {n_skip} skipped)")
    for q, v in rel.items():
        log(f"  RELIABILITY {q}: pearson {v['pearson']:+.3f} "
            f"spearman {v['spearman']:+.3f} (n={v['n_sites']})")


# ---------------------------------------------------------------------------
# TRANSITIONS (registered: config/s27_region_discovery_preregistration.yaml)
# ---------------------------------------------------------------------------
ORIENTS = np.radians([0.0, 45.0, 90.0, 135.0])
NULL_TIERS = (32, 512, 4096)  # adaptive: escalate only sites beating the tier
FLOOR_LOGPR = 0.0953          # ln(1.10), registered
FLOOR_CHAR_X_NULLMED = 1.5    # registered


def _halfpair_stats(X_site, subsets, n_half, tor, chunk=96):
    """BOTH channels for each (2*n_half)-row subset of X_site, one GPU pass:
    complexity |log PR_a - log PR_b| and character ||mean_a - mean_b||.
    subsets: (S, 2*n_half) local row indices. Returns (d_log, d_chr) float64."""
    S = len(subsets)
    d_log = np.empty(S, np.float64)
    d_chr = np.empty(S, np.float64)

    def pr_of(Xb, tor_):
        m = Xb.shape[1]
        Xb = Xb - Xb.mean(1, keepdim=True)
        G = tor_.matmul(Xb, Xb.transpose(1, 2)) / (m - 1)
        w = tor_.linalg.eigvalsh(G).clamp(min=0)
        p = w / w.sum(1, keepdim=True).clamp(min=1e-12)
        return 1.0 / (p ** 2).sum(1).clamp(min=1e-12)

    if tor is not None:
        Xg = tor.from_numpy(X_site).cuda()
        subg = tor.from_numpy(np.ascontiguousarray(subsets)).cuda()
        for s0 in range(0, S, chunk):
            sub = subg[s0:s0 + chunk]
            Xa = Xg[sub[:, :n_half]]
            Xb_ = Xg[sub[:, n_half:]]
            pra, prb = pr_of(Xa, tor), pr_of(Xb_, tor)
            d_log[s0:s0 + chunk] = (pra.log() - prb.log()).abs().cpu().numpy()
            d_chr[s0:s0 + chunk] = (Xa.mean(1) - Xb_.mean(1)).norm(dim=1).cpu().numpy()
            del sub, Xa, Xb_, pra, prb
        del Xg, subg
    else:
        for i, sel in enumerate(subsets):
            res = []
            for half in (sel[:n_half], sel[n_half:]):
                Xh = X_site[half]
                Xc = Xh - Xh.mean(0, keepdims=True)
                G = (Xc @ Xc.T) / (len(half) - 1)
                w = np.linalg.eigvalsh(G).clip(min=0)
                p = w / max(w.sum(), 1e-12)
                res.append((1.0 / max((p ** 2).sum(), 1e-12), Xh.mean(0)))
            d_log[i] = abs(np.log(res[0][0]) - np.log(res[1][0]))
            d_chr[i] = float(np.linalg.norm(res[0][1] - res[1][1]))
    return d_log, d_chr


def _balanced_splits(pool_size, n_draws, n_take, rng):
    """(n_draws, n_take) random subsets without replacement, vectorized."""
    return np.argsort(rng.random((n_draws, pool_size)), axis=1)[:, :n_take] \
        .astype(np.int64)


def transition_scan(site_iter, get_rows, get_emb, n_half, seed, tor, log_every=200):
    """Core instrument, shared by the battery and the real run.
    site_iter yields (site_id, gx, gy, ce, cn, scene_idx, scene_e, scene_n);
    get_rows(scene_idx) -> global row ids; get_emb(rows) -> (len, d) float32.
    GENERATOR: yields one record per measured site (callers checkpoint)."""
    t0 = time.time()
    for k_site, (sid, gx, gy, ce, cn, sc_idx, sc_e, sc_n) in enumerate(site_iter):
        rng = np.random.default_rng(site_seed(seed + 101, int(gx), int(gy)))
        de, dn = sc_e - ce, sc_n - cn
        # observed oriented splits (need n_half per side for every kept orientation)
        picks, kept_or = [], []
        for th in ORIENTS:
            side = de * np.cos(th) + dn * np.sin(th)
            a_, b_ = np.flatnonzero(side >= 0), np.flatnonzero(side < 0)
            if len(a_) < n_half or len(b_) < n_half:
                continue
            picks.append((rng.choice(a_, n_half, replace=False),
                          rng.choice(b_, n_half, replace=False)))
            kept_or.append(th)
        if not picks:
            continue
        # one gather per site: union of everything the site will touch
        pool = np.unique(np.concatenate([np.concatenate(p) for p in picks]))
        if len(pool) < 2 * n_half:
            continue
        rows = get_rows(sc_idx[pool])
        X = get_emb(rows)
        loc = {g: i for i, g in enumerate(pool)}
        remap = np.vectorize(loc.__getitem__)
        obs_subsets = np.stack([remap(np.concatenate(p)) for p in picks])
        n_obs = len(obs_subsets)
        obs_cx, obs_ch = _halfpair_stats(X, obs_subsets, n_half, tor)
        rec = {"site_id": int(sid), "gx": int(gx), "gy": int(gy),
               "e": float(ce), "n": float(cn),
               "n_orientations": n_obs, "pool": int(len(pool))}
        rec["complexity_obs"] = float(obs_cx.max())
        rec["complexity_orient_deg"] = float(np.degrees(kept_or[int(np.argmax(obs_cx))]))
        rec["character_obs"] = float(obs_ch.max())
        rec["character_orient_deg"] = float(np.degrees(kept_or[int(np.argmax(obs_ch))]))
        # null: balanced bipartitions of the same pool, max over 4 per draw,
        # ADAPTIVE resolution — a fixed 32-draw null floors p at 1/33, which BH
        # can never accept at small firing fractions (the 2026-08-12 battery
        # failure). Escalate only sites that beat an entire tier.
        exceed = {"complexity": 0, "character": 0}
        med0 = {}
        draws_done = 0
        for tier in NULL_TIERS:
            add = tier - draws_done
            subs = _balanced_splits(len(pool), add * 4, 2 * n_half, rng)
            ncx, nch = _halfpair_stats(X, subs, n_half, tor)
            ncx = ncx.reshape(add, 4).max(1)
            nch = nch.reshape(add, 4).max(1)
            if draws_done == 0:
                med0 = {"complexity": float(np.median(ncx)),
                        "character": float(np.median(nch))}
            exceed["complexity"] += int((ncx >= rec["complexity_obs"]).sum())
            exceed["character"] += int((nch >= rec["character_obs"]).sum())
            draws_done = tier
            if exceed["complexity"] > 1 and exceed["character"] > 1:
                break     # p already resolved above the floor for both channels
        for name in ("complexity", "character"):
            rec[f"{name}_null_med"] = med0[name]
            rec[f"{name}_p"] = float((1 + exceed[name]) / (draws_done + 1))
        rec["null_draws"] = draws_done
        yield rec
        if log_every and (k_site + 1) % log_every == 0:
            log(f"  transitions {k_site+1} sites ({time.time()-t0:.0f}s)")


def _fdr_and_floors(T):
    """BH-FDR per channel + the registered effect floors -> fire flags."""
    for name, floor_abs in (("complexity", FLOOR_LOGPR), ("character", None)):
        p = T[f"{name}_p"].to_numpy()
        m = len(p)
        o = np.argsort(p)
        q = np.empty(m)
        q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        T[f"{name}_q"] = np.clip(q, 0, 1)
        floor = (T[f"{name}_obs"] >= floor_abs) if floor_abs is not None else \
            (T[f"{name}_obs"] >= FLOOR_CHAR_X_NULLMED * T[f"{name}_null_med"])
        T[f"{name}_fire"] = (T[f"{name}_q"] < 0.05) & floor
    return T


def stage_transitions(a, tor):
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    out_pq = os.path.join(out_dir, "variety_field_transitions.parquet")
    if os.path.exists(out_pq):
        log(f"complete: {out_pq} exists — skipping")
        return
    lock = os.path.join(out_dir, "TRANSITIONS_RUNNING.lock")
    if os.path.exists(lock):
        try:
            with open(lock) as fh:
                other = int(fh.read().strip())
            os.kill(other, 0)          # raises if the pid is gone
            log(f"another transitions run holds the lock (pid {other}) — skipping")
            return
        except (ValueError, ProcessLookupError, PermissionError):
            log("stale lock found — removing and continuing")
            os.remove(lock)
    with open(lock, "w") as fh:
        fh.write(str(os.getpid()))
    import atexit
    atexit.register(lambda: os.path.exists(lock) and os.remove(lock))

    marker = os.path.join(config.BASE_DIR, "DIMREGION_TRANSITIONS_CERTIFIED.marker")
    if not os.path.exists(marker):
        raise SystemExit("[s27] transitions renders a verdict-bearing field but the "
                         "instrument is UNCERTIFIED — run --stage certify first")
    with open(marker) as f:
        mk = json.load(f)
    if mk.get("code_sha1") != _code_sha1():
        raise SystemExit("[s27] certification marker is for a DIFFERENT code version — "
                         "re-run --stage certify")
    import pyarrow.parquet as pq
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    avail = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"] +
                          (["is_zero_vector"] if "is_zero_vector" in avail else []))
    n_rows = len(man)
    shp = json.load(open(os.path.join(config.OUTPUT_DIR,
                                      "embeddings_normed_shape.json")))
    d = int(shp["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))
    rep, se, sn = build_scene_table(man)
    del man
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([se, sn]))

    shard_dir = os.path.join(out_dir, "transitions_shards")
    os.makedirs(shard_dir, exist_ok=True)
    done = set()
    for fn in os.listdir(shard_dir):
        if fn.endswith(".json"):
            with open(os.path.join(shard_dir, fn)) as fh:
                done.update(r["site_id"] for r in json.load(fh))
    if done:
        log(f"resume: {len(done)} sites already in shards")

    def site_iter():
        for _, r in F.iterrows():
            if int(r.site_id) in done:
                continue
            cand = np.asarray(tree.query_ball_point([r.e, r.n], a.radius_m),
                              dtype=np.int64)
            if len(cand) < 2 * (a.n_scenes // 2):
                continue
            yield (r.site_id, r.gx, r.gy, r.e, r.n, cand, se[cand], sn[cand])

    buf, shard_i = [], len([f for f in os.listdir(shard_dir) if f.endswith(".json")])
    for rec in transition_scan(
            site_iter(),
            get_rows=lambda sc: rep[sc],  # ORDER-PRESERVING — sorting scrambles
            get_emb=lambda rows: np.asarray(emb[rows], dtype=np.float32),
            n_half=a.n_scenes // 2, seed=a.seed, tor=tor):
        buf.append(rec)
        if len(buf) >= 200:
            with open(os.path.join(shard_dir, f"ts_{shard_i:05d}.json"), "w") as fh:
                json.dump(buf, fh)
            shard_i += 1
            buf = []
    if buf:
        with open(os.path.join(shard_dir, f"ts_{shard_i:05d}.json"), "w") as fh:
            json.dump(buf, fh)
    all_recs = []
    for fn in sorted(os.listdir(shard_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(shard_dir, fn)) as fh:
                all_recs.extend(json.load(fh))
    T = _fdr_and_floors(pd.DataFrame(all_recs).sort_values("site_id")
                        .reset_index(drop=True))
    T.to_parquet(out_pq, index=False)
    rep_j = {"variant": config.VARIANT, "tag": tag,
             "prereg": "config/s27_region_discovery_preregistration.yaml",
             "certified_marker": mk, "sites": int(len(T)),
             "complexity_fire": int(T.complexity_fire.sum()),
             "character_fire": int(T.character_fire.sum()),
             "both_fire": int((T.complexity_fire & T.character_fire).sum())}
    with open(os.path.join(out_dir, "variety_field_transitions_report.json"),
              "w") as f:
        json.dump(rep_j, f, indent=2)
    log(f"wrote {out_pq}: {len(T)} sites | complexity fires {rep_j['complexity_fire']} "
        f"| character fires {rep_j['character_fire']} | both {rep_j['both_fire']}")


def _code_sha1():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def stage_certify(a, tor):
    """Known-answer battery for the transitions instrument (registered cases:
    step fires at the boundary, constant stays quiet, ramp reported with
    morphology — its verdict rule lands at segmentation)."""
    rng = np.random.default_rng(a.seed)
    G, n_per, D = 40, 420, 64
    results = {}

    def synth_plane(kind):
        """Grid of sites; each cell holds n_per scenes with a location-dependent
        spectrum. Effective rank low (~6) to high (~20) by regime."""
        sites, sc_e, sc_n, X = [], [], [], []
        U = np.linalg.qr(rng.standard_normal((D, D)))[0]
        for gy in range(G):
            for gx in range(G):
                if kind == "step":
                    hi = gx >= G // 2
                    k_eff = 20 if hi else 6
                elif kind == "ramp":
                    k_eff = 6 + (20 - 6) * gx / (G - 1)
                else:
                    k_eff = 12
                s = np.exp(-np.arange(D) / (k_eff / 2.0))
                pts = rng.standard_normal((n_per, D)) * s
                pts = pts @ U.T
                pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                X.append(pts.astype(np.float32))
                ce, cn = gx * 1000.0, gy * 1000.0
                sc_e.append(ce + rng.uniform(-500, 500, n_per))
                sc_n.append(cn + rng.uniform(-500, 500, n_per))
                sites.append((gy * G + gx, gx, gy, ce, cn))
        return sites, np.concatenate(sc_e), np.concatenate(sc_n), np.concatenate(X)

    for kind in ("step", "constant", "ramp"):
        sites, e_all, n_all, X_all = synth_plane(kind)
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([e_all, n_all]))

        def site_iter():
            for sid, gx, gy, ce, cn in sites:
                cand = np.asarray(tree.query_ball_point([ce, cn], 1750.0),
                                  dtype=np.int64)
                if len(cand) < 200:
                    continue
                yield (sid, gx, gy, ce, cn, cand, e_all[cand], n_all[cand])

        recs = transition_scan(site_iter(), get_rows=lambda sc: sc,
                               get_emb=lambda rows: X_all[rows],
                               n_half=100, seed=a.seed, tor=tor, log_every=0)
        T = _fdr_and_floors(pd.DataFrame(recs))
        fire = T.complexity_fire.to_numpy()
        gx = T.gx.to_numpy()
        if kind == "step":
            # inner band = the two columns whose discs STRADDLE the step; the
            # halo columns only clip it and are not expected to fire at
            # matched power (52% over a 4-column band = inner ~100%, run 2)
            inner = np.abs(gx - (G // 2 - 0.5)) <= 0.5
            halo = (~inner) & (np.abs(gx - (G // 2 - 0.5)) <= 2.5)
            interior = ~inner & ~halo
            results[kind] = {
                "boundary_fire_rate": float(fire[inner].mean()),
                "halo_fire_rate": float(fire[halo].mean()),
                "interior_fire_rate": float(fire[interior].mean()),
                "pass": bool(fire[inner].mean() >= 0.80
                             and fire[interior].mean() < 0.05)}
        elif kind == "constant":
            results[kind] = {"fire_rate": float(fire.mean()),
                             "pass": bool(fire.mean() < 0.02)}
        else:
            results[kind] = {"fire_rate": float(fire.mean()),
                             "note": "reported; ramp-vs-break verdict is the "
                                     "segmentation morphology null's job"}
        log(f"battery {kind}: {results[kind]}")

    ok = results["step"]["pass"] and results["constant"]["pass"]
    out = {"certified": bool(ok), "code_sha1": _code_sha1(),
           "date": "2026-08-12", "battery": results,
           "params": {"orientations": 4, "null_tiers": list(NULL_TIERS),
                      "floor_logpr": FLOOR_LOGPR,
                      "floor_char": FLOOR_CHAR_X_NULLMED}}
    marker = os.path.join(config.BASE_DIR, "DIMREGION_TRANSITIONS_CERTIFIED.marker")
    if ok:
        with open(marker, "w") as f:
            json.dump(out, f, indent=2)
        log(f"CERTIFIED — marker written: {marker}")
    else:
        if os.path.exists(marker):
            os.remove(marker)
        log("BATTERY FAILED — no marker; transitions will refuse to run")
    with open(os.path.join(config.BASE_DIR, "dimregion_battery_report.json"),
              "w") as f:
        json.dump(out, f, indent=2)


def stage_appearance(a, tor):
    """Per-site APPEARANCE content field for segmentation (2026-08-13, after the
    degenerate first cut): the site's mean embedding over the SAME seeded n=400
    field draw, plus a per-site noise floor = distance between the two seeded
    half-sample means (same halves as --stage splithalf), scaled to full n by
    1/sqrt(2). R_grad boundaries certify against THIS, not against edge
    strength (the first wiring's error)."""
    import pyarrow.parquet as pq
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    out_pq = os.path.join(out_dir, "variety_field_appearance.parquet")
    if os.path.exists(out_pq):
        log(f"complete: {out_pq} exists — skipping")
        return
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    avail = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"] +
                          (["is_zero_vector"] if "is_zero_vector" in avail else []))
    n_rows = len(man)
    shp = json.load(open(os.path.join(config.OUTPUT_DIR,
                                      "embeddings_normed_shape.json")))
    d = int(shp["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))
    rep, se, sn = build_scene_table(man)
    del man
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([se, sn]))
    n_half = a.n_scenes // 2
    means = np.zeros((len(F), d), np.float16)
    noise = np.full(len(F), np.nan, np.float64)
    t0 = time.time()
    for k_i, (_, r) in enumerate(F.iterrows()):
        cand = np.asarray(tree.query_ball_point([r.e, r.n], a.radius_m),
                          dtype=np.int64)
        # full-draw mean: reproduce the FIELD stage's exact n=400 site draw
        if len(cand) >= a.n_scenes:
            rng = np.random.default_rng(site_seed(a.seed, int(r.gx), int(r.gy)))
            pick = cand[rng.choice(len(cand), a.n_scenes, replace=False)]
            X = np.asarray(emb[np.sort(rep[pick])], dtype=np.float32)
            means[k_i] = X.mean(0).astype(np.float16)
        # half means: reproduce the SPLIT-HALF stage's exact halves
        parity = cand % 2
        halves = (cand[parity == 0], cand[parity == 1])
        if len(halves[0]) >= n_half and len(halves[1]) >= n_half:
            hm = []
            for h, hsel in enumerate(halves):
                rng = np.random.default_rng(site_seed(a.seed + 7 + h,
                                                      int(r.gx), int(r.gy)))
                pick = hsel[rng.choice(len(hsel), n_half, replace=False)]
                Xh = np.asarray(emb[np.sort(rep[pick])], dtype=np.float32)
                hm.append(Xh.mean(0))
            # half-mean distance -> full-n noise (variance ~ 1/n)
            noise[k_i] = float(np.linalg.norm(hm[0] - hm[1])) / np.sqrt(2.0)
        if (k_i + 1) % 1000 == 0:
            log(f"  appearance {k_i+1}/{len(F)} sites ({time.time()-t0:.0f}s)")
    np.save(os.path.join(out_dir, "variety_field_site_means_fp16.npy"), means)
    pd.DataFrame({"site_id": F.site_id, "appearance_noise": noise}).to_parquet(
        out_pq, index=False)
    fin = np.isfinite(noise)
    log(f"wrote site means + noise ({fin.sum()}/{len(F)} sites with floors; "
        f"median floor {np.nanmedian(noise):.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("field", "rotation", "splithalf",
                                        "transitions", "certify", "appearance"),
                    default="field")
    ap.add_argument("--pitch-m", type=float, default=2000.0)
    ap.add_argument("--radius-m", type=float, default=3500.0)
    ap.add_argument("--n-scenes", type=int, default=400)
    ap.add_argument("--rank", type=int, default=32, help="basis vectors persisted")
    ap.add_argument("--spec-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--limit", type=int, default=0, help="smoke: stop after N qualifying sites")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.stage == "rotation":
        stage_rotation(a)
        return
    if a.stage in ("splithalf", "transitions", "certify", "appearance"):
        tor_ = None
        if not a.cpu:
            try:
                import torch
                if torch.cuda.is_available():
                    tor_ = torch
            except Exception:
                pass
        {"splithalf": stage_splithalf, "transitions": stage_transitions,
         "certify": stage_certify, "appearance": stage_appearance}[a.stage](a, tor_)
        return

    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    final_pq = os.path.join(out_dir, "variety_field_sites.parquet")
    if os.path.exists(final_pq) and not a.limit:
        log(f"complete: {final_pq} exists — skipping (checkpoint contract)")
        return

    tor = None
    if not a.cpu:
        try:
            import torch
            if torch.cuda.is_available():
                tor = torch
        except Exception:
            pass
    log(f"variant={config.VARIANT} tag={tag} P={a.pitch_m:.0f}m R={a.radius_m:.0f}m "
        f"matched_n={a.n_scenes} device={'cuda' if tor else 'cpu'}")

    import pyarrow.parquet as pq
    avail = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    man_cols = ["lv95_easting", "lv95_northing"] + \
        [c for c in ("is_zero_vector", "source") if c in avail]
    man = pd.read_parquet(config.manifest_path(), columns=man_cols)
    n_rows = len(man)
    shp = json.load(open(os.path.join(config.OUTPUT_DIR,
                                      "embeddings_normed_shape.json")))
    d = int(shp["shape"][1])
    assert int(shp["shape"][0]) == n_rows, "manifest/memmap row mismatch"
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))

    src_codes = None
    if "source" in man:
        src_codes = man["source"].astype("category").cat.codes.to_numpy(np.int16)

    rep, se, sn = build_scene_table(man)
    del man
    log(f"{len(rep):,} scenes over {n_rows:,} frames")

    rd = None
    lc_codes = None
    gp = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
    if os.path.exists(gp):
        g = pd.read_parquet(gp, columns=["road_density_250m", "landcover_class"])
        rd = pd.to_numeric(g["road_density_250m"], errors="coerce").to_numpy(np.float32)
        lc_codes = g["landcover_class"].astype("category").cat.codes.to_numpy(np.int16)
        del g
    rd_s = rd[rep] if rd is not None else None
    lc_s = lc_codes[rep] if lc_codes is not None else None
    src_s = src_codes[rep] if src_codes is not None else None

    # grid-bucket the scenes at pitch P; a disc of radius R spans +-ceil(R/P) cells
    P, R = a.pitch_m, a.radius_m
    e0, n0 = se.min(), sn.min()
    ix = np.floor((se - e0) / P).astype(np.int32)
    iy = np.floor((sn - n0) / P).astype(np.int32)
    W, H = ix.max() + 1, iy.max() + 1
    cell = iy.astype(np.int64) * W + ix
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    starts = np.searchsorted(cs, np.arange(W * H))
    ends = np.searchsorted(cs, np.arange(W * H), side="right")
    reach = int(np.ceil(R / P))
    log(f"lattice {W} x {H} sites @ {P:.0f} m, disc reach ±{reach} cells")

    done = set()
    for f in sorted(os.listdir(shard_dir)):
        if f.endswith(".npz"):
            z = np.load(os.path.join(shard_dir, f), allow_pickle=True)
            done.update(int(s) for s in z["site_id"])
    if done:
        log(f"resume: {len(done)} sites already in shards")

    def entropy(codes):
        if codes is None or len(codes) == 0:
            return np.nan
        _, cnt = np.unique(codes, return_counts=True)
        p = cnt / cnt.sum()
        return float(-(p * np.log(p)).sum())

    def measure_batch(Xb):
        """Xb: (B, n, d) float32 -> spectra (B, spec), bases (B, rank, d),
        rank90, pr, top1."""
        B, n, _ = Xb.shape
        if tor is not None:
            t = tor.from_numpy(Xb).cuda()
            t = t - t.mean(1, keepdim=True)
            G = tor.matmul(t, t.transpose(1, 2)) / (n - 1)
            w, U = tor.linalg.eigh(G)
            w = tor.flip(w, [2 - 1]).clamp(min=0)          # (B, n) descending
            U = tor.flip(U, [2])
            V = tor.matmul(t.transpose(1, 2), U[:, :, :a.rank])   # (B, d, rank)
            V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)
            w_np = w.cpu().numpy().astype(np.float64)
            V_np = V.transpose(1, 2).cpu().numpy().astype(np.float16)
            del t, G, w, U, V
        else:
            Xc = Xb - Xb.mean(1, keepdims=True)
            G = np.einsum("bik,bjk->bij", Xc, Xc) / (n - 1)
            w_np = np.linalg.eigvalsh(G)[:, ::-1].clip(min=0)
            V_np = np.zeros((B, a.rank, Xb.shape[2]), np.float16)
            for b in range(B):
                _, U = np.linalg.eigh(G[b])
                V = Xc[b].T @ U[:, ::-1][:, :a.rank]
                V /= np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-9)
                V_np[b] = V.T.astype(np.float16)
        p = w_np / np.maximum(w_np.sum(1, keepdims=True), 1e-12)
        r90 = np.array([np.searchsorted(np.cumsum(pi), 0.90) + 1 for pi in p])
        pr = 1.0 / np.maximum((p ** 2).sum(1), 1e-12)
        spec = w_np[:, :a.spec_len].astype(np.float32)
        return spec, V_np, r90.astype(np.float32), pr.astype(np.float32), \
            p[:, 0].astype(np.float32)

    rng_global = np.random.default_rng(a.seed)  # noqa: F841  (per-site seeds used)
    recs, spec_buf, base_buf = [], [], []
    batch_X, batch_meta = [], []
    shard_idx = len([f for f in os.listdir(shard_dir) if f.endswith(".npz")])
    n_meas = n_excl = n_empty = 0
    t0 = time.time()

    def flush_shard():
        nonlocal recs, spec_buf, base_buf, shard_idx
        if not recs:
            return
        pth = os.path.join(shard_dir, f"shard_{shard_idx:05d}.npz")
        np.savez_compressed(
            pth, site_id=np.array([r["site_id"] for r in recs], np.int64),
            recs=json.dumps(recs), spectra=np.stack(spec_buf),
            bases=np.stack(base_buf))
        shard_idx += 1
        recs, spec_buf, base_buf = [], [], []

    def run_batch():
        nonlocal batch_X, batch_meta, n_meas
        if not batch_X:
            return
        Xb = np.stack(batch_X)
        spec, bases, r90, pr, top1 = measure_batch(Xb)
        for b, meta in enumerate(batch_meta):
            tw = np.nan
            try:
                tw = float(rigor.twonn_intrinsic_dimension(Xb[b]))
            except Exception:
                pass
            meta.update(variety_rank90=float(r90[b]), variety_pr=float(pr[b]),
                        twonn=tw, top1_share=float(top1[b]))
            recs.append(meta)
            spec_buf.append(spec[b])
            base_buf.append(bases[b])
        n_meas += len(batch_meta)
        batch_X, batch_meta = [], []

    stop = False
    for gy in range(H):
        if stop:
            break
        for gx in range(W):
            sid = gy * W + gx
            if sid in done:
                continue
            ce, cn = e0 + (gx + 0.5) * P, n0 + (gy + 0.5) * P
            idxs = []
            for dy in range(-reach, reach + 1):
                yy = gy + dy
                if yy < 0 or yy >= H:
                    continue
                for dx in range(-reach, reach + 1):
                    xx = gx + dx
                    if xx < 0 or xx >= W:
                        continue
                    c = yy * W + xx
                    s, t_ = starts[c], ends[c]
                    if t_ > s:
                        idxs.append(order[s:t_])
            if not idxs:
                n_empty += 1
                continue
            cand = np.concatenate(idxs)
            dd = (se[cand] - ce) ** 2 + (sn[cand] - cn) ** 2
            inside = cand[dd <= R * R]
            n_av = len(inside)
            if n_av == 0:
                n_empty += 1
                continue
            if n_av < a.n_scenes:
                n_excl += 1
                recs_meta = None  # excluded sites tracked in report counters only
                continue
            rng = np.random.default_rng(site_seed(a.seed, gx, gy))
            pick = inside[rng.choice(n_av, a.n_scenes, replace=False)]
            rows = np.sort(rep[pick])
            X = np.asarray(emb[rows], dtype=np.float32)
            batch_X.append(X)
            batch_meta.append({
                "site_id": int(sid), "gx": int(gx), "gy": int(gy),
                "e": float(ce), "n": float(cn), "n_scenes_available": int(n_av),
                "road_density": (float(np.nanmedian(rd_s[pick]))
                                 if rd_s is not None else np.nan),
                "lc_entropy": entropy(lc_s[pick] if lc_s is not None else None),
                "source_entropy": entropy(src_s[pick] if src_s is not None else None),
            })
            if len(batch_X) >= a.batch:
                run_batch()
                if n_meas and n_meas % 480 == 0:
                    flush_shard()
                    log(f"  {n_meas} sites measured, {n_excl} excluded "
                        f"({time.time()-t0:.0f}s)")
                if a.limit and n_meas >= a.limit:
                    stop = True
                    break
    run_batch()
    flush_shard()
    log(f"pass done: {n_meas} measured, {n_excl} below matched n, {n_empty} empty "
        f"({time.time()-t0:.0f}s)")

    # ---------- assemble ----------
    all_recs, all_spec, all_base = [], [], []
    for f in sorted(os.listdir(shard_dir)):
        if not f.endswith(".npz"):
            continue
        z = np.load(os.path.join(shard_dir, f), allow_pickle=True)
        all_recs.extend(json.loads(str(z["recs"])))
        all_spec.append(z["spectra"])
        all_base.append(z["bases"])
    if not all_recs:
        log("no qualifying sites — nothing to write")
        return
    F = pd.DataFrame(all_recs).sort_values("site_id").reset_index(drop=True)
    ordr = np.argsort([r["site_id"] for r in all_recs])
    S = np.concatenate(all_spec)[ordr]
    B_ = np.concatenate(all_base)[ordr]

    if a.limit:
        final_pq = os.path.join(out_dir, "variety_field_sites_SMOKE.parquet")
    F.to_parquet(final_pq, index=False)
    np.save(os.path.join(out_dir, "variety_field_spectra.npy"), S)
    np.save(os.path.join(out_dir, "variety_field_bases_fp16.npy"), B_)

    # ---------- the registered capture gate ----------
    def pearson(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 10 else np.nan

    def partial(ycol, xcol, ctrls):
        cols = [c for c in ctrls if c in F and F[c].notna().sum() > 10]
        M = F[cols + [ycol, xcol]].dropna()
        if len(M) < 20 or not cols:
            return np.nan
        A = np.column_stack([np.ones(len(M))] + [M[c].to_numpy() for c in cols])
        ry = M[ycol].to_numpy() - A @ np.linalg.lstsq(A, M[ycol].to_numpy(),
                                                     rcond=None)[0]
        rx = M[xcol].to_numpy() - A @ np.linalg.lstsq(A, M[xcol].to_numpy(),
                                                     rcond=None)[0]
        return float(np.corrcoef(ry, rx)[0, 1])

    gate = {}
    for yc in ("variety_rank90", "twonn"):
        gate[yc] = {
            "raw_vs_available": pearson(F[yc].to_numpy(np.float64),
                                        F.n_scenes_available.to_numpy(np.float64)),
            "partial_vs_available": partial(yc, "n_scenes_available",
                                            ["road_density", "lc_entropy"]),
            "vs_road_density": pearson(F[yc].to_numpy(np.float64),
                                       F.road_density.to_numpy(np.float64)),
        }
    bar = 0.10
    gate["bar"] = bar
    gate["pass_rank90"] = (abs(gate["variety_rank90"]["partial_vs_available"]) <= bar
                           if np.isfinite(gate["variety_rank90"]
                                          ["partial_vs_available"]) else None)
    report = {
        "variant": config.VARIANT, "tag": tag,
        "params": {"pitch_m": P, "radius_m": R, "n_scenes": a.n_scenes,
                   "rank": a.rank, "seed": a.seed, "limit": a.limit},
        "n_sites_measured": int(len(F)),
        "n_sites_excluded_below_matched_n": int(n_excl + len(done) * 0),
        "n_sites_empty": int(n_empty),
        "scenes_total": int(len(rep)), "frames_total": int(n_rows),
        "capture_gate": gate,
        "variety_rank90_summary": {
            "median": float(F.variety_rank90.median()),
            "p10": float(F.variety_rank90.quantile(0.10)),
            "p90": float(F.variety_rank90.quantile(0.90))},
        "twonn_summary": {"median": float(F.twonn.median())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    rp = os.path.join(out_dir, "variety_field_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    log(f"wrote {final_pq} ({len(F)} sites) + spectra + bases + report")
    log(f"GATE rank90: raw {gate['variety_rank90']['raw_vs_available']:+.3f} "
        f"partial {gate['variety_rank90']['partial_vs_available']:+.3f} "
        f"(bar {bar}) urbanity {gate['variety_rank90']['vs_road_density']:+.3f}")


if __name__ == "__main__":
    main()
