#!/usr/bin/env python
"""s34_local_axes — LOCAL cross-backbone axes not described by the 30 global axes
(prereg: v2/local_axis_discovery_prereg.md, registered 2026-09-02).

Regions = the certified 7B joint-scheme zones at the K=48 cut (s27), ranked by
ladder persistence. Per zone and per matched-n rung: residualize each backbone's
raw embeddings on ITS global-30 span, then run the UNCHANGED s32 discovery
(MAXVAR MCCA + deflated whole-block null + half/full containment + pairwise
floors) — imported, not re-written. Tests: not-global classification across
zones, B14 adequacy closure, nuisance badging. Battery-first: `derive` REFUSES
without the sha-pinned marker. Standalone, NOT in run_pipeline.STEPS. CPU.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s32_axis_discovery as S  # noqa: E402  (certified instrument)
from s33_b14_frame_adequacy import top_frame, var_captured, N_MATCH  # noqa: E402

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "local_axis_battery")
MARKER = os.path.join(BATTERY_DIR, "LOCAL_AXIS_BATTERY_CERTIFIED.marker")
K_GLOBAL = 30
BLOCK_M = 500.0
SITE_M = 2000.0
SEED = 20260902
PAIR_FLOOR = 0.3          # presence floor for the not-global classification
CLASS_HI, CLASS_LO = 0.8, 0.2
ETA_BAR = 0.10            # nuisance badge bar (s27 capture-gate bar)
N_RAND = 8
# registered ladder: name -> (n_blocks, frames_per_block, ranks, max_k)
RUNGS = {"A": (40, 10, (16, 32), 8),
         "B": (150, 20, (32, 64), 16),
         "C": (1000, 20, (64, 128, 256), 32)}
VARIANTS = ["7b_v2", "aim_v2", "vjepa2_v2"]


def log(m):
    print(f"[s34] {m}", flush=True)


def _sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------
def orthonormal(A):
    Q, _ = np.linalg.qr(np.asarray(A, np.float64))
    return Q


def residualize(X, Q):
    """X − (X Q) Qᵀ, chunked, float32 (Q orthonormal, (d, r))."""
    out = np.empty_like(X, dtype=np.float32)
    for s in range(0, len(X), 65536):
        B = X[s:s + 65536].astype(np.float32)
        out[s:s + 65536] = B - (B @ Q.astype(np.float32)) @ Q.T.astype(np.float32)
    return out


def local_frame(axes_v, Qg):
    """Local axes (d, K) re-orthogonalized against the global span Qg."""
    if axes_v.shape[1] == 0:
        return np.zeros((axes_v.shape[0], 0))
    A = axes_v.astype(np.float64)
    A = A - Qg @ (Qg.T @ A)
    return orthonormal(A)


def min_pair_corr(ts):
    """min over view pairs of |corr| of the k-th projections; ts: list of (n, K)."""
    m, K = len(ts), ts[0].shape[1]
    out = np.ones(K)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = ts[i], ts[j]
            a = a - a.mean(0); b = b - b.mean(0)
            den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
            c = np.abs((a * b).sum(0) / np.maximum(den, 1e-12))
            c[den <= 1e-12] = 0.0
            out = np.minimum(out, c)
    return out


def classify(present, owner):
    """present: (n_zones, n_axes) bool; owner: (n_axes,) zone index of each
    axis. Returns (frac_present_in_other_zones, class) per axis."""
    n_z = present.shape[0]
    fr, cls = np.zeros(present.shape[1]), []
    for j in range(present.shape[1]):
        others = [z for z in range(n_z) if z != owner[j]]
        fr[j] = present[others, j].mean() if others else 0.0
        cls.append("global-missed" if fr[j] >= CLASS_HI else
                   "shared-local" if fr[j] >= CLASS_LO else "zone-specific")
    return fr, cls


def eta2(t, g):
    """η² of projections t (n, K) on a categorical factor g (n,)."""
    t = t - t.mean(0)
    tot = (t ** 2).sum(0)
    ss_b = np.zeros(t.shape[1])
    for lab in np.unique(g):
        m = g == lab
        if m.any():
            ss_b += m.sum() * t[m].mean(0) ** 2
    return ss_b / np.maximum(tot, 1e-12)


def closure_skill(X, Qg, Ql, rng, n_match=N_MATCH):
    """Rank-matched split-half adequacy skill of the global frame (rank r_g) and
    of the global+local frame (rank r_g + K); returns None if X is too small."""
    if len(X) < 2 * n_match:
        return None
    idx = rng.permutation(len(X))[:2 * n_match]
    A, B = X[idx[:n_match]], X[idx[n_match:]]
    Bc = B - B.mean(0)
    D = X.shape[1]
    out = {}
    for name, Q in (("glob", Qg), ("glob_local", orthonormal(np.hstack([Qg, Ql])))):
        r = Q.shape[1]
        vl = var_captured(Bc, top_frame(A, r))
        vr = float(np.mean([var_captured(Bc, np.linalg.qr(
            rng.standard_normal((D, r)))[0]) for _ in range(N_RAND)]))
        vq = var_captured(Bc, Q)
        out[f"skill_{name}"] = (vq - vr) / (vl - vr) if vl > vr else float("nan")
        out[f"v_{name}"] = vq
    out["closure"] = out["skill_glob_local"] - out["skill_glob"]
    out["k_local"] = int(Ql.shape[1])
    return out


def discover_zone(views_res, blocks, rung, seed, progress=False):
    nb, B, ranks, max_k = RUNGS[rung]
    return S.discover(views_res, blocks, ranks=ranks, n_perm=100,
                      max_k=max_k, seed=seed, progress=progress)


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
def gen_local_field(n_zones=4, n_zone=4000, B=20, dims=(96, 96, 64),
                    k_glob=8, k_loc=3, k_extra=0, n_private=4, noise=0.10,
                    seed=0, loc_scale=1.0):
    """Global-linear field + zone-specific shared latents. Returns views (list
    of (n_zones*n_zone, d)), zone labels, block ids, planted frames."""
    rng = np.random.default_rng(seed)
    n = n_zones * n_zone
    zone = np.repeat(np.arange(n_zones), n_zone)
    blocks = np.arange(n) // B
    Lg = rng.standard_normal((n, k_glob)) / np.sqrt(np.arange(1, k_glob + 1))
    Le = rng.standard_normal((n, k_extra)) * 0.8
    Lz = [rng.standard_normal((n_zone, k_loc)) * loc_scale
          / np.sqrt(np.arange(1, k_loc + 1)) for _ in range(n_zones)]
    views, Mg, Mz, Me = [], [], [], []
    for d in dims:
        O = np.linalg.qr(rng.standard_normal((d, d)))[0]
        c = 0
        Mg_v = O[:, c:c + k_glob]; c += k_glob
        Me_v = O[:, c:c + k_extra]; c += k_extra
        Mz_v = []
        for z in range(n_zones):
            Mz_v.append(O[:, c:c + k_loc]); c += k_loc
        P = O[:, c:c + n_private]; c += n_private
        assert c <= d
        X = Lg @ Mg_v.T + Le @ Me_v.T + 0.8 * rng.standard_normal((n, n_private)) @ P.T
        for z in range(n_zones):
            m = zone == z
            X[m] += Lz[z] @ Mz_v[z].T
        X += noise * rng.standard_normal((n, d))
        views.append(X.astype(np.float32))
        Mg.append(Mg_v); Mz.append(Mz_v); Me.append(Me_v)
    return views, zone, blocks, {"Mg": Mg, "Mz": Mz, "Me": Me}


def _battery_field(views, zone, blocks, frames, rung, seed=1, tag=""):
    """Residualize on the PLANTED global frame, discover per zone, classify."""
    n_zones = zone.max() + 1
    res = [residualize(X, orthonormal(Mg)) for X, Mg in zip(views, frames["Mg"])]
    per_zone, all_axes = [], [[] for _ in views]
    owner = []
    for z in range(n_zones):
        m = zone == z
        K, axes, rep = discover_zone([X[m] for X in res], blocks[m], rung,
                                     seed + z)
        per_zone.append((K, axes, rep))
        for v in range(len(views)):
            all_axes[v].append(axes[v][:, :K])
        owner += [z] * K
        log(f"{tag} zone {z}: K_local={K} (K@0.7 {rep['K_at_cos07']}, "
            f"rank {rep['rank_selected']})")
    A = [np.hstack(a) if a else np.zeros((X.shape[1], 0))
         for a, X in zip(all_axes, views)]
    present = np.zeros((n_zones, A[0].shape[1]), bool)
    for z in range(n_zones):
        m = zone == z
        if A[0].shape[1]:
            present[z] = min_pair_corr([X[m] @ a for X, a in zip(res, A)]) >= PAIR_FLOOR
    fr, cls = classify(present, np.asarray(owner, int)) if owner else (np.zeros(0), [])
    return per_zone, A, owner, fr, cls, res


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    res = {}
    t0 = time.time()
    # arm 1: planted zone-specific latents on a global-linear field
    views, zone, blocks, fr1 = gen_local_field(seed=0)
    pz, A, owner, frac, cls, resid = _battery_field(views, zone, blocks, fr1,
                                                    "B", tag="arm1")
    Ks = [k for k, _, _ in pz]
    align = []
    for z, (K, axes, _) in enumerate(pz):
        Q = orthonormal(fr1["Mz"][0][z])
        for k in range(K):
            align.append(float(np.linalg.norm(Q.T @ axes[0][:, k])))
    res["arm1"] = {"K_true": 3, "K_found": Ks,
                   "min_subspace_alignment": float(min(align)) if align else 0.0,
                   "classes": cls, "frac_present": frac.tolist()}
    # arm 4: adequacy closure on the arm-1 field (zones as cells)
    # the ceiling is the closure the PLANTED local frame achieves on the same
    # split; the found axes must reach >= 0.9 of it (the absolute gain is a
    # property of the generator's private/noise share, not of the instrument)
    gains, ceils = [], []
    for z, (K, axes, _) in enumerate(pz):
        Qg = orthonormal(fr1["Mg"][0])
        Ql = local_frame(axes[0][:, :K], Qg)
        Qt = local_frame(fr1["Mz"][0][z], Qg)
        Xz = views[0][zone == z]
        gains.append(closure_skill(Xz, Qg, Ql, np.random.default_rng(3 + z))["closure"])
        ceils.append(closure_skill(Xz, Qg, Qt, np.random.default_rng(3 + z))["closure"])
    res["arm4"] = {"closure_per_zone": gains, "closure_ceiling_per_zone": ceils,
                   "closure_median": float(np.median(gains)),
                   "closure_ratio_to_planted": float(np.median(gains) /
                                                     max(np.median(ceils), 1e-12))}
    log(f"arm1 K {Ks} align {res['arm1']['min_subspace_alignment']:.3f} "
        f"classes {cls}; arm4 closure median {np.median(gains):.3f} "
        f"(planted ceiling {np.median(ceils):.3f}) ({time.time() - t0:.0f}s)")
    # arm 2: one extra shared latent everywhere, withheld from the frame
    views, zone, blocks, fr2 = gen_local_field(seed=5, k_extra=1)
    pz2, A2, owner2, frac2, cls2, _ = _battery_field(views, zone, blocks, fr2,
                                                     "B", tag="arm2")
    res["arm2"] = {"K_found": [k for k, _, _ in pz2],
                   "classes": cls2, "frac_present": frac2.tolist(),
                   "n_global_missed_per_zone": [
                       sum(1 for o, c in zip(owner2, cls2)
                           if o == z and c == "global-missed")
                       for z in range(4)]}
    log(f"arm2 K {res['arm2']['K_found']} global-missed/zone "
        f"{res['arm2']['n_global_missed_per_zone']} ({time.time() - t0:.0f}s)")
    # arm 3: negative control — global-only field
    views, zone, blocks, fr3 = gen_local_field(seed=7, k_loc=0)
    pz3, _, _, _, _, _ = _battery_field(views, zone, blocks, fr3, "B", tag="arm3")
    res["arm3"] = {"K_found_global_only": [k for k, _, _ in pz3]}
    log(f"arm3 K {res['arm3']['K_found_global_only']} ({time.time() - t0:.0f}s)")
    # arm 5: POWER at the rung sizes (measured floor, not a gate)
    power = {}
    for rung, n_zone, B in (("A", 400, 10), ("B", 3000, 20)):
        views, zone, blocks, fr5 = gen_local_field(
            n_zones=2, n_zone=n_zone, B=B, dims=(256, 256, 128), seed=11)
        pz5, _, _, _, _, _ = _battery_field(views, zone, blocks, fr5, rung,
                                            tag=f"arm5-{rung}")
        power[rung] = {"n": n_zone, "K_true": 3, "K_found": [k for k, _, _ in pz5]}
        log(f"arm5 rung {rung} n={n_zone}: K {power[rung]['K_found']} "
            f"({time.time() - t0:.0f}s)")
    res["arm5_power"] = power
    gates = {
        "dimension_exact": all(k == 3 for k in Ks),
        "axes_in_planted_subspace": res["arm1"]["min_subspace_alignment"] >= 0.9,
        "all_zone_specific": bool(cls) and all(c == "zone-specific" for c in cls),
        "shared_local_global_missed": all(
            n >= 1 for n in res["arm2"]["n_global_missed_per_zone"]),
        "negative_control_zero": all(k == 0 for k in res["arm3"]["K_found_global_only"]),
        "closure_reaches_planted": res["arm4"]["closure_ratio_to_planted"] >= 0.9
        and res["arm4"]["closure_median"] > 0,
    }
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']} ({time.time() - t0:.0f}s)")
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    if res["verdict"] == "PASS":
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", "module_sha1": _sha(),
                       "s32_sha1": hashlib.sha1(
                           open(S.__file__, "rb").read()).hexdigest()}, f)
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    rec = json.load(open(MARKER))
    return (rec.get("module_sha1") == _sha() and rec.get("s32_sha1") ==
            hashlib.sha1(open(S.__file__, "rb").read()).hexdigest())


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
def _zone_lattice(Z):
    e0 = np.unique(np.round(Z.e.to_numpy() - Z.gx.to_numpy() * SITE_M, 3))
    n0 = np.unique(np.round(Z.n.to_numpy() - Z.gy.to_numpy() * SITE_M, 3))
    assert len(e0) == 1 and len(n0) == 1, "site lattice is not regular"
    return float(e0[0]), float(n0[0])


def _site_key(gx, gy):
    return gx.astype(np.int64) * 100000 + gy.astype(np.int64)


def rank_zones(vf_dir, iio):
    """Ladder persistence over K=20..48 + cross-backbone best-Jaccard."""
    import pandas as pd
    Z = pd.read_parquet(os.path.join(vf_dir, "dimzones_assignment.parquet"))
    F = pd.read_parquet(os.path.join(vf_dir, "zones_fullk.parquet"))
    F = Z[["site_id"]].merge(F, on="site_id", how="left")
    z48 = Z.zone_z_joint_k48.to_numpy()
    keys = _site_key(Z.gx.to_numpy(), Z.gy.to_numpy())
    others = {}
    # the tie-break badge compares the 7B zones with the OTHER backbones' own zone schemes —
    # a fixed pair, independent of the frame's views (vitl_v2 has no variety field)
    for v in ("aim_v2", "vjepa2_v2"):
        p = os.path.join(iio.out_dir(v), "variety_field", iio.native_tag(v),
                         "dimzones_assignment.parquet")
        if os.path.exists(p):
            Zo = pd.read_parquet(p)
            ko = _site_key(Zo.gx.to_numpy(), Zo.gy.to_numpy())
            others[v] = {z: set(ko[Zo.zone_z_joint_k48.to_numpy() == z])
                         for z in np.unique(Zo.zone_z_joint_k48)}
    recs = []
    for z in np.unique(z48):
        m = z48 == z
        S_ = set(keys[m])
        intact = []
        for K in range(20, 49):
            col = f"zone_z_joint_k{K}"
            if col not in F:
                continue
            lab = F[col].to_numpy()
            lz = np.unique(lab[m])
            intact.append(len(lz) == 1 and int((lab == lz[0]).sum()) == int(m.sum()))
        rec = {"zone": int(z), "n_sites": int(m.sum()),
               "persistence": float(np.mean(intact)) if intact else float("nan")}
        js = []
        for v, zs in others.items():
            j = max((len(S_ & so) / len(S_ | so) for so in zs.values()), default=0.0)
            rec[f"xb_jaccard_{v}"] = float(j)
            js.append(j)
        rec["xb_jaccard_mean"] = float(np.mean(js)) if js else float("nan")
        rec["stable"] = bool(rec["persistence"] >= 0.5)
        recs.append(rec)
    R = pd.DataFrame(recs).sort_values(["persistence", "xb_jaccard_mean"],
                                       ascending=False).reset_index(drop=True)
    R["rank"] = np.arange(1, len(R) + 1)
    return R, Z


def assemble(iio, FP, Z):
    """Kept ∩ confident 7B rows with zone + 500 m block ids + partner row ids."""
    import pandas as pd
    t0 = time.time()
    mask, prov = FP.train_selector(VARIANTS[0])
    import s38_environment_axes as S38          # partner rows (alignment parquet / ViT-L gather)
    partner = S38.partners(VARIANTS)
    keep = mask.copy()
    for v in VARIANTS[1:]:
        keep &= partner[v] >= 0
    rows = np.flatnonzero(keep)
    xy = iio.lv95(VARIANTS[0])[rows]
    e0, n0 = _zone_lattice(Z)
    gx = np.round((xy[:, 0] - e0) / SITE_M).astype(np.int64)
    gy = np.round((xy[:, 1] - n0) / SITE_M).astype(np.int64)
    zmap = pd.Series(Z.zone_z_joint_k48.to_numpy(),
                     index=_site_key(Z.gx.to_numpy(), Z.gy.to_numpy()))
    zone = zmap.reindex(_site_key(gx, gy)).to_numpy()
    ok = np.isfinite(zone)
    rows, xy, zone = rows[ok], xy[ok], zone[ok].astype(np.int64)
    blk = (np.floor(xy[:, 0] / BLOCK_M).astype(np.int64) * 1000000
           + np.floor(xy[:, 1] / BLOCK_M).astype(np.int64))
    log(f"assembled {len(rows):,} kept+confident+assigned rows "
        f"({int(mask.sum()):,} selector-kept) ({time.time() - t0:.0f}s)")
    return {"rows": rows, "zone": zone, "blk": blk, "partner": partner,
            "selector": {k: prov[k] for k in ("n_kept", "n_manifest")
                         if k in prov}}


def draw_zone(ctx, z, rung, rng):
    """Matched draw: n_blocks blocks × B frames; None if the zone lacks blocks."""
    nb, B, _, _ = RUNGS[rung]
    m = ctx["zone"] == z
    rows, blk = ctx["rows"][m], ctx["blk"][m]
    ub, inv, cnt = np.unique(blk, return_inverse=True, return_counts=True)
    elig = np.flatnonzero(cnt >= B)
    if len(elig) < nb:
        return None, int(len(elig))
    chosen = rng.choice(elig, size=nb, replace=False)
    out_rows, out_blk = [], []
    for bi, b in enumerate(chosen):
        r = rows[inv == b]
        out_rows.append(rng.choice(r, size=B, replace=False))
        out_blk.append(np.full(B, bi, np.int64))
    return (np.concatenate(out_rows), np.concatenate(out_blk)), int(len(elig))


def load_views(iio, ctx, rows7, Qg):
    """Residualized views (float32) for the drawn 7B rows, uid-joined partners."""
    import s38_environment_axes as S38
    views = []
    for v in VARIANTS:
        ridx = rows7 if v == VARIANTS[0] else ctx["partner"][v][rows7]
        X = S38.load_view(v, ridx)
        views.append(residualize(X, Qg[v]))
    return views


def run_derive(a):
    import pandas as pd
    sys.path.insert(0, os.path.join(HERE, "interrogation"))
    from interrogation import io as iio
    from interrogation import sae_fitpath as FP
    anchor = VARIANTS[0]
    frame = getattr(a, "frame", "F3")
    ax_dir = os.path.join(iio.out_dir(anchor), "axis_discovery")   # B14 anchor rows (both frames)
    if frame == "FD":                       # DINO track (env-axes prereg Amendment 2)
        VARIANTS[:] = ["7b_v2", "vitl_v2"]
        fd = os.path.join(iio.out_dir(anchor), "env_axes", "FD")
        fd_rep = os.path.join(fd, "discovery_report.json")
        if not os.path.exists(fd_rep):
            log("REFUSED: --frame FD needs the FD global frame (s38 derive --frame FD)"); return 2
        k_glob = int(json.load(open(fd_rep))["K"])
        out = os.path.join(iio.out_dir(anchor), "local_axes_FD")
        Qg = {v: orthonormal(np.load(os.path.join(fd, f"axes_{v}.npy"))[:, :k_glob])
              for v in VARIANTS}
        log(f"frame FD: variants {VARIANTS}, global span K={k_glob} from {fd}")
    else:
        out = os.path.join(iio.out_dir(anchor), "local_axes")
        Qg = {v: orthonormal(np.load(os.path.join(ax_dir, f"axes_{v}.npy"))[:, :K_GLOBAL])
              for v in VARIANTS}
        k_glob = K_GLOBAL
    cache = os.path.join(out, "_cache")
    os.makedirs(cache, exist_ok=True)
    vf_dir = os.path.join(iio.out_dir(anchor), "variety_field", iio.native_tag(anchor))
    R, Z = rank_zones(vf_dir, iio)
    R.to_parquet(os.path.join(out, "zones_ranked.parquet"), index=False)
    log(f"{len(R)} zones ranked; stable (persistence>=0.5): {int(R.stable.sum())}")
    ctx = assemble(iio, FP, Z)
    rungs = a.rungs
    zones = R.zone.tolist() if not a.zones else a.zones

    # ---- discovery per zone × rung (checkpointed per cell) ----
    summary = []
    for rung in rungs:
        for z in zones:
            zd = os.path.join(out, f"zone_{z:02d}", f"rung_{rung}")
            rep_p = os.path.join(zd, "discovery_report.json")
            rng = np.random.default_rng(SEED + 1000 * z + ord(rung))
            drawn, n_elig = draw_zone(ctx, z, rung, rng)
            if drawn is None:
                summary.append({"zone": z, "rung": rung, "eligible": False,
                                "n_blocks_available": n_elig})
                log(f"zone {z} rung {rung}: EXCLUDED ({n_elig} blocks available "
                    f"< {RUNGS[rung][0]} required)")
                continue
            rows7, blocks = drawn
            if os.path.exists(rep_p):
                rep = json.load(open(rep_p))
            else:
                t0 = time.time()
                os.makedirs(zd, exist_ok=True)
                views = load_views(iio, ctx, rows7, Qg)
                for v, X in zip(VARIANTS, views):
                    np.save(os.path.join(cache, f"z{z:02d}_{rung}_{v}.npy"), X)
                np.save(os.path.join(zd, "rows_7b.npy"), rows7)
                np.save(os.path.join(zd, "blocks.npy"), blocks)
                K, axes, rep = discover_zone(views, blocks, rung,
                                             SEED + 1000 * z + ord(rung),
                                             progress=a.progress)
                for v, ax in zip(VARIANTS, axes):
                    np.save(os.path.join(zd, f"axes_{v}.npy"), ax)
                rep.update({"zone": int(z), "rung": rung, "variants": VARIANTS,
                            "n_blocks_available": n_elig,
                            "n_blocks": int(RUNGS[rung][0]),
                            "frames_per_block": int(RUNGS[rung][1]),
                            "marker_sha1": json.load(open(MARKER))["module_sha1"],
                            "seconds": time.time() - t0})
                with open(rep_p, "w") as f:
                    json.dump(rep, f, indent=1, default=float)
                del views
                log(f"zone {z} rung {rung}: K_local={K} (K@0.7 {rep['K_at_cos07']}, "
                    f"rank {rep['rank_selected']}, {time.time() - t0:.0f}s)")
            summary.append({"zone": z, "rung": rung, "eligible": True,
                            "n_blocks_available": n_elig, "n": rep["n"],
                            "K": rep["K"], "K_at_cos07": rep["K_at_cos07"],
                            "K_curve": json.dumps(rep["K_curve"]),
                            "rank_selected": rep["rank_selected"],
                            "ceiling_reached": rep["ceiling_reached"]})
    SM = pd.DataFrame(summary)
    for c, d in [("n", 0), ("K", 0), ("K_at_cos07", 0), ("K_curve", "{}"),
                 ("rank_selected", 0), ("ceiling_reached", False)]:
        if c not in SM.columns:      # no zone eligible in any requested rung
            SM[c] = d
    SM = SM.merge(R, on="zone", how="left")

    # ---- test 1: not-global classification, within each rung at matched n ----
    cls_recs = []
    for rung in rungs:
        zs = [s["zone"] for s in summary if s["rung"] == rung and s["eligible"]]
        A, owner, kidx = [[] for _ in VARIANTS], [], []
        for z in zs:
            zd = os.path.join(out, f"zone_{z:02d}", f"rung_{rung}")
            K = json.load(open(os.path.join(zd, "discovery_report.json")))["K"]
            for vi, v in enumerate(VARIANTS):
                A[vi].append(np.load(os.path.join(zd, f"axes_{v}.npy"))[:, :K])
            owner += [z] * K
            kidx += list(range(K))
        if not owner:
            continue
        A = [np.hstack(a) for a in A]
        present = np.zeros((len(zs), len(owner)), bool)
        minpair = np.zeros((len(zs), len(owner)), np.float32)
        for zi, z in enumerate(zs):
            Xs = [np.load(os.path.join(cache, f"z{z:02d}_{rung}_{v}.npy"),
                          mmap_mode="r") for v in VARIANTS]
            mp = min_pair_corr([np.asarray(X) @ a for X, a in zip(Xs, A)])
            minpair[zi] = mp
            present[zi] = mp >= PAIR_FLOOR
        zpos = {z: i for i, z in enumerate(zs)}
        fr, cls = classify(present, np.asarray([zpos[o] for o in owner]))
        for j, (o, k) in enumerate(zip(owner, kidx)):
            cls_recs.append({"rung": rung, "zone": int(o), "k": int(k),
                             "frac_present_other_zones": float(fr[j]),
                             "class": cls[j],
                             "minpair_home": float(minpair[zpos[o], j]),
                             "n_other_zones": len(zs) - 1})
        log(f"rung {rung}: {len(owner)} local axes over {len(zs)} zones — "
            f"{pd.Series(cls).value_counts().to_dict()}")
    CL = pd.DataFrame(cls_recs)
    CL.to_parquet(os.path.join(out, "axis_classes.parquet"), index=False)

    # shipped axes per zone = highest eligible rung
    shipped = {}
    for z in zones:
        el = [s for s in summary if s["zone"] == z and s["eligible"]]
        if el:
            shipped[z] = max(el, key=lambda s: "ABC".index(s["rung"]))["rung"]

    # ---- test 3: nuisance badging (7B projections within the zone) ----
    man = iio.manifest_cols(("source", "capture_date", "is_ugc"), anchor)
    src_all = man["source"].fillna("_na").astype(str).to_numpy()
    month_all = pd.to_datetime(man["capture_date"], errors="coerce").dt.month
    month_all = month_all.fillna(0).astype(int).to_numpy()
    ugc_all = man["is_ugc"].fillna(False).astype(bool).to_numpy()
    del man
    nz_recs = []
    for z, rung in shipped.items():
        zd = os.path.join(out, f"zone_{z:02d}", f"rung_{rung}")
        K = json.load(open(os.path.join(zd, "discovery_report.json")))["K"]
        if K == 0:
            continue
        rows7 = np.load(os.path.join(zd, "rows_7b.npy"))
        X = np.load(os.path.join(cache, f"z{z:02d}_{rung}_{anchor}.npy"))
        t = X @ np.load(os.path.join(zd, f"axes_{anchor}.npy"))[:, :K]
        e_src = eta2(t, src_all[rows7]); e_mon = eta2(t, month_all[rows7])
        e_ugc = eta2(t, ugc_all[rows7])
        for k in range(K):
            nz_recs.append({"zone": int(z), "rung": rung, "k": k,
                            "eta2_source": float(e_src[k]),
                            "eta2_month": float(e_mon[k]),
                            "eta2_ugc": float(e_ugc[k]),
                            "nuisance_suspect": bool(max(e_src[k], e_mon[k],
                                                         e_ugc[k]) >= ETA_BAR)})
    NZ = pd.DataFrame(nz_recs)
    NZ.to_parquet(os.path.join(out, "nuisance_badges.parquet"), index=False)

    # ---- test 2: B14 adequacy closure on the B14 cells ----
    rows_b = np.load(os.path.join(ax_dir, "sample_rows_anchor.npy"))
    xy = iio.lv95(anchor)[rows_b]
    bx = np.floor(xy[:, 0] / 5000).astype(np.int64)
    by = np.floor(xy[:, 1] / 5000).astype(np.int64)
    keys = {}
    for t_, (p, q) in enumerate(zip(bx, by)):
        keys.setdefault((int(p), int(q)), []).append(t_)
    cells = {c: np.asarray(v) for c, v in keys.items() if len(v) >= 2 * N_MATCH}
    e0, n0 = _zone_lattice(Z)
    zmap = pd.Series(Z.zone_z_joint_k48.to_numpy(),
                     index=_site_key(Z.gx.to_numpy(), Z.gy.to_numpy()))
    rng = np.random.default_rng(SEED)
    cl_recs = []
    for c, v in cells.items():
        ce, cn = c[0] * 5000 + 2500, c[1] * 5000 + 2500
        key = int(np.round((ce - e0) / SITE_M)) * 100000 + int(np.round((cn - n0) / SITE_M))
        zc = zmap.get(key, np.nan)
        take = rng.choice(v, size=2 * N_MATCH, replace=False)
        X = iio.load_rows(anchor, np.sort(rows_b[take]))
        if np.isfinite(zc) and int(zc) in shipped:
            z = int(zc); rung = shipped[z]
            zd = os.path.join(out, f"zone_{z:02d}", f"rung_{rung}")
            K = json.load(open(os.path.join(zd, "discovery_report.json")))["K"]
            Ql = local_frame(np.load(os.path.join(zd, f"axes_{anchor}.npy"))[:, :K],
                             Qg[anchor])
        else:
            z, rung, Ql = -1, "", np.zeros((X.shape[1], 0))
        r = closure_skill(X, Qg[anchor], Ql, rng)
        cl_recs.append({"bx": c[0], "by": c[1], "easting": ce, "northing": cn,
                        "zone": z, "rung": rung, **r})
    CLO = pd.DataFrame(cl_recs)
    CLO.to_parquet(os.path.join(out, "adequacy_closure.parquet"), index=False)
    with_loc = CLO[CLO.k_local > 0]
    log(f"closure: {len(CLO)} cells, {len(with_loc)} with local axes; "
        f"median closure {with_loc.closure.median() if len(with_loc) else float('nan'):.3f}")

    # ---- summary + report ----
    SM["shipped"] = [shipped.get(z) == r for z, r in zip(SM.zone, SM.rung)]
    SM.to_parquet(os.path.join(out, "local_axes_summary.parquet"), index=False)
    rep = {"prereg": "v2/local_axis_discovery_prereg.md", "seed": SEED,
           "K_global": k_glob, "frame": frame, "rungs": {k: list(v[:2]) for k, v in RUNGS.items()},
           "n_zones": int(len(R)), "n_stable": int(R.stable.sum()),
           "selector": ctx["selector"], "marker_sha1": json.load(open(MARKER)),
           "per_rung": {}, "classes": CL["class"].value_counts().to_dict() if len(CL) else {},
           "nuisance_suspect": int(NZ.nuisance_suspect.sum()) if len(NZ) else 0,
           "closure": {"n_cells": int(len(CLO)), "n_cells_with_local": int(len(with_loc)),
                       "median": float(with_loc.closure.median()) if len(with_loc) else None,
                       "q10": float(with_loc.closure.quantile(.1)) if len(with_loc) else None,
                       "q90": float(with_loc.closure.quantile(.9)) if len(with_loc) else None}}
    for rung in rungs:
        s = SM[(SM.rung == rung) & SM.eligible]
        rep["per_rung"][rung] = {
            "n_zones_eligible": int(len(s)),
            "n_zones_excluded": int((SM.rung == rung).sum() - len(s)),
            "K_local": {int(z): int(k) for z, k in zip(s.zone, s.K)},
            "K_median": float(s.K.median()) if len(s) else None,
            "K_at_cos07_median": float(s.K_at_cos07.median()) if len(s) else None}
    with open(os.path.join(out, "local_axes_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    lines = ["# v2 local axis discovery — report",
             f"\nregions: 7B joint zones K=48 ({len(R)} zones, {int(R.stable.sum())} "
             f"stable); global frame K={k_glob} ({frame}); seed {SEED}",
             "\n| rank | zone | sites | persistence | xb-Jaccard | " +
             " | ".join(f"K@{r} (n)" for r in rungs) + " | classes (shipped) |",
             "|---|---|---|---|---|" + "---|" * len(rungs) + "---|"]
    for _, r in R.iterrows():
        z = int(r.zone)
        ks = []
        for rung in rungs:
            s = SM[(SM.zone == z) & (SM.rung == rung)]
            ks.append("—" if not len(s) or not s.eligible.iloc[0] else
                      f"{int(s.K.iloc[0])} ({int(s.n.iloc[0]):,})")
        cz = CL[(CL.zone == z) & (CL.rung == shipped.get(z, ""))]
        cs = cz["class"].value_counts().to_dict() if len(cz) else {}
        lines.append(f"| {int(r['rank'])} | {z} | {int(r.n_sites)} | {r.persistence:.2f} "
                     f"| {r.xb_jaccard_mean:.2f} | " + " | ".join(ks) + f" | {cs} |")
    lines.append(f"\nclasses (all rungs): {rep['classes']}; nuisance-suspect axes: "
                 f"{rep['nuisance_suspect']}; closure: {rep['closure']}")
    with open(os.path.join(out, "local_axes_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"DONE — wrote {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "derive"])
    ap.add_argument("--rungs", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--zones", type=int, nargs="*", default=[])
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--frame", choices=["F3", "FD"], default="F3")
    a = ap.parse_args()
    if a.cmd == "battery":
        return run_battery()
    if not marker_valid():
        log("REFUSED: no valid LOCAL_AXIS_BATTERY_CERTIFIED.marker — run battery")
        return 1
    return run_derive(a)


if __name__ == "__main__":
    raise SystemExit(main())
