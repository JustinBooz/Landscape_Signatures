#!/usr/bin/env python
"""s37b — channel-B name VALIDATION by split-half reproducibility under a shuffled-atom null
(Amendment 3 of `v2/region_term_scoring_prereg.md`, 2026-09-15; user: "fix source 2").

The Amendment-2 significance bar is void (RESULTS §8c): it compares an atom's mean term score with RANDOM region
sets of the same size, but an atom's regions are selected for co-activation and are far more alike than random
regions, so every term clears the bar. This instrument makes NO parametric claim about the mean. The Amendment-2
RANKING (per-modality centering, hub-corrected z) is kept unchanged; a name is VALIDATED when that ranking is
reproduced by two disjoint halves of the atom's regions, split by capture sequence (source | day | camera; frames
without a day at frame level — the s44 key), beyond what halves of DIFFERENT atoms reproduce (shuffled-atom null).

Per live atom (>= MIN_REGIONS fit-sample regions; its top TOP_REGIONS regions by activation, as channel B):
  c            = centered cosine of every region to every term, computed ONCE per atom (hub-corrected z per set)
  halves A / B = capture-sequence-hash halves (each >= MIN_HALF regions, else `underpowered`: not validated)
  leader stat  = max(rank in B of A's top term, rank in A of B's top term)  (ranks censored at 200; small = reproduced)
  overlap      = |top-K(A) ∩ top-K(B)| (reported), top1_agree, Spearman over the union of the two top-200 lists
  null         = leader stat of (A of atom i, B of atom j) for N_NULL random j in the same half-size stratum
  bar          = 5th percentile of the null leader stat within the stratum (alpha 0.05 per atom)
  validated    = leader stat < K and leader stat < bar; validated_terms = top-K(A) ∩ top-K(B) (the leaders included)
  hub_rate_t   = share of all halves in which term t is top-K (a badge on validated terms, never a gate)
  seed check   = for atoms with a co-firing partner in seed 1 / 2 (`atoms.parquet`), overlap of the seed-0 full
                 ranking with the partner's full ranking on ITS top regions (same fit sample); same shuffled null
Battery (synthetic, before first real-data use): planted atoms (regions = term vector + noise + hub) are validated
with their term recovered; null atoms (random regions) validate at <= 5 %; a hub term present in every top-K is
absorbed by the null bar.
Usage: python s37b_channel_b_validation.py battery | run [--device cpu] [--top-regions 2000] [--k 10] [--threads 8]
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s37_region_terms as S37            # noqa: E402  (OUT, SAE_OUT, AXES_OUT, MANIFEST, _center, _primary_cfg, vocab_sha)
import s44_content_regions as S44         # noqa: E402  (_parse_day — the capture-sequence key)

OUT = S37.OUT


def primary_cfg():
    """The dictionary config: S36_TAG when set, else the newest budget tag whose fit codes and atom table exist (conv,
    e80, e40, e20 in that order) — never the untagged 2-epoch fit (2026-09-15: an untagged call resolved to the
    2-epoch dictionary silently). s36's TAG is read at import, so the name is built here explicitly."""
    import s36_region_sae as S36
    tag = os.environ.get("S36_TAG", "")
    if not tag:
        for t in ("conv", "e80", "e40", "e20"):
            d = os.path.join(S37.SAE_OUT, f"lattice8_vitl_m32768_k64_s0_{t}")
            if os.path.exists(os.path.join(d, "fit_codes.npz")) and os.path.exists(os.path.join(d, "atoms.parquet")):
                tag = t; break
        if not tag:
            raise SystemExit("[s37] REFUSE: no tagged dictionary with fit_codes + atoms found and S36_TAG unset")
        os.environ["S36_TAG"] = tag
    S36.TAG = tag
    name = f"lattice8_vitl_m32768_k64_s0_{tag}"
    if not os.path.exists(os.path.join(S37.SAE_OUT, name, "fit_codes.npz")):
        raise SystemExit(f"[s37] REFUSE: dictionary {name} has no fit_codes.npz")
    return name
MIN_REGIONS, MIN_HALF, TOP_REGIONS, K, N_NULL, SEED = 50, 25, 2000, 10, 5, 20260915
SFX = os.environ.get("S37B_OUT_SUFFIX", "")                          # e.g. "_random" for the random-dictionary baseline run
MARKER = os.path.join(OUT, f"CHANNEL_B_VALIDATION_DONE{SFX}.marker")
BATTERY = os.path.join(OUT, "s37b_battery.json")


def log(m):
    print(f"[s37b {time.strftime('%H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12]


def file_sha(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------------------------------------
# core statistic
# ----------------------------------------------------------------------------------------------------------------
def rank_sets(c, w, m_t, s_t, rows_a, rows_b, k, top=200):
    """c: (n, V) centered cosines of the atom's regions; w: (n,) activation weights. Returns the top-`top` term
    orders for the full set, half A and half B (hub-corrected z; the ranking within a set is monotone in
    (mean − m_t)/s_t, n_eff only scales it), plus the sets' effective n."""
    import torch
    out = {}
    for name, rows in (("full", None), ("A", rows_a), ("B", rows_b)):
        cs = c if rows is None else c[rows]
        ws = w if rows is None else w[rows]
        if cs.shape[0] == 0:
            out[name] = (None, 0.0); continue
        ws = ws / ws.sum()
        mean_c = (cs * ws[:, None]).sum(0)
        n_eff = float(1.0 / (ws * ws).sum())
        z = (mean_c - m_t) / (s_t / np.sqrt(n_eff))
        order = torch.argsort(z, descending=True)[:top].cpu().numpy()
        out[name] = (order, n_eff)
    return out


def overlap(a, b, k):
    return int(len(set(a[:k].tolist()) & set(b[:k].tolist())))


CENSOR = 200


def rank_in(order, t):
    w = np.flatnonzero(order == t)
    return int(w[0]) if w.size else CENSOR


def leader_stat(a, b):
    """How far each half's top term falls in the other half's ranking (max of the two; 0 = both leaders agree)."""
    return max(rank_in(b, a[0]), rank_in(a, b[0]))


def spearman_union(a, b):
    u = np.union1d(a, b)
    ra = {t: i for i, t in enumerate(a)}; rb = {t: i for i, t in enumerate(b)}
    x = np.array([ra.get(t, len(a)) for t in u], float); y = np.array([rb.get(t, len(b)) for t in u], float)
    if x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def strata_bars(obs_n, null_pairs, q=0.05, n_strata=8):
    """Null leader-stat bar per half-size stratum (quantiles of min(n_A, n_B)); null_pairs: (n_min, stat). Low q: a
    real atom must beat the best 5 % of shuffled pairs."""
    nn = np.asarray([p[0] for p in null_pairs], float); ov = np.asarray([p[1] for p in null_pairs], float)
    edges = np.quantile(np.log(np.maximum(obs_n, 1)), np.linspace(0, 1, n_strata + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    s_null = np.clip(np.searchsorted(edges, np.log(np.maximum(nn, 1)), side="right") - 1, 0, n_strata - 1)
    bars = np.array([np.quantile(ov[s_null == s], q) if (s_null == s).sum() >= 20 else np.quantile(ov, q) for s in range(n_strata)])
    return edges, bars


def stratum_of(n, edges):
    return int(np.clip(np.searchsorted(edges, np.log(max(n, 1)), side="right") - 1, 0, len(edges) - 2))


# ----------------------------------------------------------------------------------------------------------------
# halves by capture sequence
# ----------------------------------------------------------------------------------------------------------------
def sequence_halves(frames):
    """Per fit-sample frame: capture-sequence code and its hash half (0/1) — source | day | camera make|model;
    frames without a day (google month-only, NaT) carry their own key (frame-level split)."""
    # the gather's `uid` is the source uid, not the manifest image_uid: join on (embedding stem, row) as s35 does
    man = pd.read_parquet(S37.MANIFEST, columns=["embedding_file", "row_index_in_file", "capture_date", "camera_make", "camera_model"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    man = man.set_index(["stem", "row_index_in_file"]).reindex(pd.MultiIndex.from_arrays([frames.stem, frames.row]))
    if man.index.duplicated().any() or man.isna().all(axis=1).mean() > 0.01:
        raise SystemExit(f"[s37b] REFUSE: manifest join failed ({man.isna().all(axis=1).mean():.1%} frames unmatched)")
    day = S44._parse_day(man.capture_date.fillna("").astype(str).reset_index(drop=True))
    has = day.notna() & (day.astype(str) != "None") & (day.astype(str) != "NaT")
    cam = man.camera_make.fillna("?").astype(str).to_numpy() + "|" + man.camera_model.fillna("?").astype(str).to_numpy()
    src = frames.source.fillna("?").astype(str).to_numpy(); dstr = day.fillna("?").astype(str).to_numpy()   # fillna BEFORE astype (pandas keeps NaN as float)
    key = np.where(has.to_numpy(), src + "|" + dstr + "|" + cam,
                   "row|" + pd.Series(np.arange(len(frames))).astype(str).to_numpy())
    codes, uniq = pd.factorize(pd.Series(key))
    h = np.asarray([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) & 1 for u in uniq], np.int8)
    return codes, h[codes], int(has.sum()), len(uniq)


# ----------------------------------------------------------------------------------------------------------------
# battery
# ----------------------------------------------------------------------------------------------------------------
def run_battery(device="cpu"):
    import torch
    rng = np.random.default_rng(SEED)
    D, V, n_planted, n_null, n_reg = 64, 300, 40, 40, 200
    T = rng.standard_normal((V, D)).astype(np.float32); T /= np.linalg.norm(T, axis=1, keepdims=True)
    hub = rng.standard_normal(D).astype(np.float32); hub /= np.linalg.norm(hub)
    lam = rng.uniform(0.0, 3.0, size=(V, 1)).astype(np.float32)                  # term-specific hub loading
    Th = T + lam * hub; Th /= np.linalg.norm(Th, axis=1, keepdims=True)
    Tp = torch.from_numpy(Th); mu_txt = Tp.mean(0); Tc = Tp - mu_txt; Tc = Tc / Tc.norm(dim=1, keepdim=True)

    def regions(direction, n, sig=1.2):
        X = direction[None, :] + sig * rng.standard_normal((n, D)).astype(np.float32) + 2.0 * hub[None, :]
        return X.astype(np.float32)
    ref = regions(np.zeros(D, np.float32), 5000, sig=1.0)
    Xr = torch.from_numpy(ref); Xr = Xr / Xr.norm(dim=1, keepdim=True); mu_img = Xr.mean(0)
    Xr = Xr - mu_img; Xr = Xr / Xr.norm(dim=1, keepdim=True); cr = Xr @ Tc.T
    m_t, s_t = cr.mean(0), cr.std(0).clamp_min(1e-6)
    which = rng.integers(0, V, n_planted)
    atoms = [("planted", int(t), regions(T[t], n_reg)) for t in which] + \
            [("null", -1, regions(rng.standard_normal(D).astype(np.float32) * 0.0, n_reg)) for _ in range(n_null)]
    recs, null_pairs, ranks = [], [], []
    for kind, t, X in atoms:
        c = S37._center(X, mu_img, device) @ Tc.T.to(device)
        w = torch.ones(X.shape[0], device=device)
        half = rng.integers(0, 2, X.shape[0]); ra = np.flatnonzero(half == 0); rb = np.flatnonzero(half == 1)
        r = rank_sets(c, w, m_t.to(device), s_t.to(device), torch.from_numpy(ra), torch.from_numpy(rb), K)
        ranks.append(r); recs.append({"kind": kind, "term": t, "top1_full": int(r["full"][0][0]),
                                      "overlap": overlap(r["A"][0], r["B"][0], K), "stat": leader_stat(r["A"][0], r["B"][0]),
                                      "n_min": min(len(ra), len(rb))})
    n_at = len(atoms)
    for i in range(n_at):
        for j in rng.choice([x for x in range(n_at) if x != i], N_NULL, replace=False):
            null_pairs.append((recs[i]["n_min"], leader_stat(ranks[i]["A"][0], ranks[j]["B"][0])))
    edges, bars = strata_bars(np.array([r["n_min"] for r in recs]), null_pairs)
    df = pd.DataFrame(recs); df["bar"] = [bars[stratum_of(n, edges)] for n in df.n_min]
    df["validated"] = (df.stat < K) & (df.stat < df.bar)
    pl = df[df.kind == "planted"]; nl = df[df.kind == "null"]
    hub_term = int(np.argmax(lam[:, 0]))
    hub_rate = float(np.mean([hub_term in set(r["A"][0][:K].tolist()) for r in ranks] + [hub_term in set(r["B"][0][:K].tolist()) for r in ranks]))
    lead_first = [(ranks[i]["full"][0][0] == r["term"]) for i, r in enumerate(recs) if r["kind"] == "planted"]   # the leader of the full ranking is the planted term
    res = {"planted_validated": float(pl.validated.mean()), "planted_top1_recovered": float((pl.top1_full == pl.term).mean()),
           "planted_leader_is_rank1": float(np.mean(lead_first)),
           "null_validated": float(nl.validated.mean()), "null_bar_median": float(np.median(bars)),
           "planted_stat_median": float(pl.stat.median()), "null_stat_median": float(nl.stat.median()),
           "planted_overlap_median": float(pl.overlap.median()), "null_overlap_median": float(nl.overlap.median()),
           "hub_term_top_k_rate": hub_rate}
    gates = {"planted_validated": res["planted_validated"] >= 0.95, "planted_top1": res["planted_top1_recovered"] >= 0.95,
             "null_validated": res["null_validated"] <= 0.05, "bar_separates": res["planted_stat_median"] < res["null_bar_median"]}
    ok = all(gates.values())
    os.makedirs(OUT, exist_ok=True)
    json.dump({"pass": ok, "gates": gates, "results": res, "code_sha": code_sha(), "when": time.strftime("%F %H:%M")},
              open(BATTERY, "w"), indent=2)
    log(f"battery {'PASS' if ok else 'FAIL'}: {json.dumps(res)}")
    return 0 if ok else 3


def battery_ok():
    if not os.path.exists(BATTERY):
        return False
    b = json.load(open(BATTERY))
    return bool(b.get("pass")) and b.get("code_sha") == code_sha()


# ----------------------------------------------------------------------------------------------------------------
# real data
# ----------------------------------------------------------------------------------------------------------------
def cmd_run(a):
    import torch
    from scipy import sparse
    torch.set_num_threads(a.threads)
    if not battery_ok():
        raise SystemExit("[s37b] REFUSE: battery not passed for this code sha — run `battery` first")
    voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet")); vs = S37.vocab_sha(voc)
    mp = json.load(open(os.path.join(OUT, "text_patch_matrix_meta.json")))
    if mp.get("vocab_sha1") != vs:
        raise SystemExit("[s37b] REFUSE: text_patch_matrix vocab sha mismatch (F17 rule)")
    ref = np.load(os.path.join(OUT, "channel_b_reference.npz"))
    dev = a.device
    Tp = torch.from_numpy(np.load(os.path.join(OUT, "text_patch_matrix.npy")).astype(np.float32)).to(dev)
    Tp = Tp / Tp.norm(dim=1, keepdim=True).clamp_min(1e-6)
    Tc = Tp - torch.from_numpy(ref["mu_txt"]).to(dev); Tc = Tc / Tc.norm(dim=1, keepdim=True).clamp_min(1e-6); TcT = Tc.T.contiguous()
    mu_img = torch.from_numpy(ref["mu_img"]).to(dev); m_t = torch.from_numpy(ref["m_t"]).to(dev); s_t = torch.from_numpy(ref["s_t"]).to(dev)
    cfg = os.path.join(S37.SAE_OUT, primary_cfg())
    Xf = np.load(os.path.join(S37.AXES_OUT, "gather", "fit8_aligned.npy"), mmap_mode="r")
    frames = pd.read_parquet(os.path.join(S37.AXES_OUT, "gather", "frames.parquet"), columns=["uid", "stem", "row", "source"])
    seq, hbit, n_dated, n_seq = sequence_halves(frames)
    log(f"fit sample: {len(frames):,} frames, {n_seq:,} capture sequences ({n_dated:,} dated frames); vocabulary {len(voc):,} terms; device {dev}")
    A = sparse.load_npz(os.path.join(cfg, "fit_codes.npz")).tocsc()
    live = np.flatnonzero(np.diff(A.indptr) >= a.min_regions)
    atoms_tab = pd.read_parquet(os.path.join(cfg, "atoms.parquet")).set_index("atom")

    def top_rows(col_csc, at):
        col = col_csc.getcol(at); rows, vals = col.indices, col.data
        o = np.argsort(-vals)[: a.top_regions]; top, w = rows[o], vals[o]
        srt = np.argsort(top); return top[srt], w[srt]

    def score(top, w):
        c = S37._center(Xf[top], mu_img, dev) @ TcT
        return c, torch.from_numpy(np.asarray(w, np.float32)).to(dev)

    recs, ranks, t0 = [], {}, time.time()
    for i, at in enumerate(live):
        top, w = top_rows(A, int(at))
        fr = top // S37.CELLS; hb = hbit[fr]
        ra = torch.from_numpy(np.flatnonzero(hb == 0)); rb = torch.from_numpy(np.flatnonzero(hb == 1))
        c, wt = score(top, w)
        r = rank_sets(c, wt, m_t, s_t, ra, rb, a.k)
        ranks[int(at)] = r
        rec = {"atom": int(at), "n_regions": int(len(top)), "n_frames": int(len(np.unique(fr))), "n_sequences": int(len(np.unique(seq[fr]))),
               "n_A": int(len(ra)), "n_B": int(len(rb)), "n_min": int(min(len(ra), len(rb)))}
        if rec["n_min"] >= MIN_HALF:
            rec.update({"top1_A": int(r["A"][0][0]), "top1_B": int(r["B"][0][0]), "top1_agree": bool(r["A"][0][0] == r["B"][0][0]),
                        "overlap": overlap(r["A"][0], r["B"][0], a.k), "stat": leader_stat(r["A"][0], r["B"][0]),
                        "spearman_200": spearman_union(r["A"][0], r["B"][0]), "underpowered": False})
        else:
            rec.update({"top1_A": -1, "top1_B": -1, "top1_agree": False, "overlap": -1, "stat": CENSOR, "spearman_200": np.nan, "underpowered": True})
        rec["top_full_ids"] = r["full"][0][:50].tolist()
        recs.append(rec)
        if (i + 1) % 2000 == 0:
            log(f"  atoms {i + 1}/{len(live)}, {(time.time() - t0) / 60:.1f} min")
    df = pd.DataFrame(recs)
    powered = df[~df.underpowered]
    # shuffled-atom null: A of i vs B of j (random j among powered atoms), size-stratified bars
    rng = np.random.default_rng(SEED)
    pa = powered.atom.to_numpy(); null_pairs = []; nmin = dict(zip(df.atom, df.n_min))
    for at in pa:
        for j in rng.choice(pa, N_NULL, replace=False):
            if j == at:
                continue
            null_pairs.append((min(nmin[int(at)], nmin[int(j)]),
                               leader_stat(ranks[int(at)]["A"][0], ranks[int(j)]["B"][0])))
    edges, bars = strata_bars(powered.n_min.to_numpy(), null_pairs)
    df["bar"] = [bars[stratum_of(n, edges)] if not u else np.nan for n, u in zip(df.n_min, df.underpowered)]
    df["validated"] = (~df.underpowered) & (df.stat < a.k) & (df.stat < df.bar.fillna(-1))
    def _in_rank_order(at):                                                  # decision 3b: validated terms in FULL-ranking order (t[0] = the top-ranked validated name)
        both = set(ranks[at]["A"][0][:a.k].tolist()) & set(ranks[at]["B"][0][:a.k].tolist())
        return [int(t) for t in ranks[at]["full"][0] if int(t) in both]
    df["validated_term_ids"] = [_in_rank_order(at) if v else [] for at, v in zip(df.atom, df.validated)]
    # hub rate per term over all powered halves (badge)
    cnt = np.zeros(len(voc), np.int64); n_halves = 0
    for at in pa:
        for h in ("A", "B"):
            cnt[ranks[int(at)][h][0][:a.k]] += 1; n_halves += 1
    hub_rate = cnt / max(n_halves, 1)
    df["validated_terms"] = [[str(voc.term[t]) for t in ids] for ids in df.validated_term_ids]
    df["validated_terms_hub_rate"] = [[float(hub_rate[t]) for t in ids] for ids in df.validated_term_ids]
    df["top_full_terms"] = [[str(voc.term[t]) for t in ids[:20]] for ids in df.top_full_ids]
    # seed check on co-firing partners
    seed_res = {}
    for s in (1, 2):
        pcol = f"cofire_partner_s{s}"
        if pcol not in atoms_tab.columns:
            continue
        cfg_s = cfg.replace("_s0_", f"_s{s}_")
        if not os.path.exists(os.path.join(cfg_s, "fit_codes.npz")):
            continue
        As = sparse.load_npz(os.path.join(cfg_s, "fit_codes.npz")).tocsc(); nz_s = np.diff(As.indptr)
        part = atoms_tab[pcol].reindex(df.atom).fillna(-1).astype(int).to_numpy()
        ov = np.full(len(df), -1, np.int64); cache = {}
        for idx, (at, p) in enumerate(zip(df.atom, part)):
            if p < 0 or nz_s[p] < a.min_regions:
                continue
            if p not in cache:
                tp, wp = top_rows(As, int(p)); c, wt = score(tp, wp)
                cache[p] = rank_sets(c, wt, m_t, s_t, torch.arange(0), torch.arange(0), a.k)["full"][0]
            ov[idx] = leader_stat(ranks[int(at)]["full"][0], cache[p])
        have = np.flatnonzero(ov >= 0)
        null = []
        if len(have) > 1:
            for idx in have:
                for j in rng.choice(have, min(N_NULL, len(have) - 1), replace=False):
                    if j != idx:
                        null.append(leader_stat(ranks[int(df.atom.iloc[idx])]["full"][0], cache[int(part[j])]))
        bar_s = float(np.quantile(null, 0.05)) if null else np.nan
        df[f"seed{s}_stat"] = ov; df[f"seed{s}_reproduced"] = (ov >= 0) & (ov < a.k) & (ov < bar_s)
        seed_res[f"seed{s}"] = {"n_with_partner": int(len(have)), "bar": bar_s, "n_reproduced": int(df[f"seed{s}_reproduced"].sum()),
                                "stat_median": float(np.median(ov[have])) if len(have) else np.nan}
        log(f"seed {s}: {len(have):,} atoms with a partner, leader stat median {seed_res[f'seed{s}']['stat_median']}, bar {bar_s}, reproduced {seed_res[f'seed{s}']['n_reproduced']:,}")
    df.to_parquet(os.path.join(OUT, f"atom_terms_channel_b_validation{SFX}.parquet"), index=False)
    pd.DataFrame({"term_id": np.arange(len(voc)), "term": voc.term, "hub_rate_top_k": hub_rate}).to_parquet(os.path.join(OUT, f"channel_b_term_hub_rate{SFX}.parquet"), index=False)
    # report
    nv = int(df.validated.sum()); npow = int((~df.underpowered).sum())
    core = df[df.atom.isin(atoms_tab.index[atoms_tab.consensus_mutual_best.fillna(False).astype(bool)])] if "consensus_mutual_best" in atoms_tab.columns else df.iloc[0:0]
    stable = df[df.atom.isin(atoms_tab.index[atoms_tab.seed_stable.fillna(False).astype(bool)])] if "seed_stable" in atoms_tab.columns else df.iloc[0:0]
    nuis = atoms_tab.nuisance_suspect.fillna(False).astype(bool) if "nuisance_suspect" in atoms_tab.columns else None
    lines = [f"# Channel B name validation — split-half reproducibility under a shuffled-atom null (Amendment 3, run {time.strftime('%F %H:%M')})", "",
             f"Dictionary `{os.path.basename(cfg)}`; {len(live):,} live atoms (>= {a.min_regions} fit-sample regions; top {a.top_regions} by activation); "
             f"halves by capture sequence ({n_seq:,} sequences over {len(frames):,} frames); K = {a.k}; null = {N_NULL} shuffled partners per atom, size-stratified 95th percentile.", "",
             f"- powered atoms (both halves >= {MIN_HALF} regions): {npow:,} of {len(df):,}; underpowered {int(df.underpowered.sum()):,}",
             f"- **validated atoms (leader stat < K and < null bar): {nv:,}** ({nv / max(npow, 1):.1%} of powered); top-1 agreement {int(powered.top1_agree.sum()):,} ({powered.top1_agree.mean():.1%})",
             f"- leader stat median (powered) {powered.stat.median():.0f} (0 = both leaders agree; censored at {CENSOR}); top-{a.k} overlap median {powered.overlap.median():.0f}; null bars by stratum {np.round(bars, 1).tolist()}",
             f"- validated terms per validated atom: median {df[df.validated].validated_term_ids.map(len).median() if nv else 0:.0f}",
             f"- consensus core: {int(core.validated.sum()):,} of {len(core):,} validated ({core.validated.mean() if len(core) else 0:.1%}); "
             f"permutation-stable core: {int(stable.validated.sum()):,} of {len(stable):,} ({stable.validated.mean() if len(stable) else 0:.1%})"]
    if nuis is not None:
        dn = df[df.atom.isin(nuis.index[nuis])]
        lines.append(f"- nuisance suspects: {int(dn.validated.sum()):,} of {len(dn):,} validated ({dn.validated.mean() if len(dn) else 0:.1%}) — badge carried, not a gate")
    for s, r in seed_res.items():
        lines.append(f"- {s} partner check: {r['n_with_partner']:,} atoms, leader stat median {r['stat_median']:.0f}, bar {r['bar']:.0f}, reproduced {r['n_reproduced']:,}")
    hubs = np.argsort(-hub_rate)[:20]
    lines += ["", "## Hub terms (share of halves with the term in the top-K; a badge on names, never a gate)", ""]
    lines += [f"- {voc.term[t]}: {hub_rate[t]:.1%}" for t in hubs]
    lines += ["", "## Validated names on the consensus core (first 60 by overlap; hub rate in brackets)", ""]
    show = core[core.validated].sort_values(["stat", "overlap"], ascending=[True, False]).head(60) if len(core) else df[df.validated].head(60)
    for r in show.itertuples():
        lines.append(f"- atom a{r.atom} (n {r.n_regions}, seq {r.n_sequences}, stat {r.stat}, overlap {r.overlap}/{a.k}): " +
                     " · ".join(f"{t} [{h:.0%}]" for t, h in zip(r.validated_terms, r.validated_terms_hub_rate)))
    open(os.path.join(OUT, f"channel_b_validation_report{SFX}.md"), "w").write("\n".join(lines) + "\n")
    meta = {"code_sha": code_sha(), "config": os.path.basename(cfg), "fit_codes_sha": file_sha(os.path.join(cfg, "fit_codes.npz")),
            "vocab_sha1": vs, "reference_sha": file_sha(os.path.join(OUT, "channel_b_reference.npz")), "k": a.k, "top_regions": a.top_regions,
            "min_regions": a.min_regions, "min_half": MIN_HALF, "n_null": N_NULL, "n_live": int(len(live)), "n_powered": npow, "n_validated": nv,
            "bars": bars.tolist(), "strata_edges_log_nmin": edges.tolist(), "seed_check": seed_res, "n_sequences": n_seq, "n_dated_frames": n_dated,
            "when": time.strftime("%F %H:%M"), "battery": json.load(open(BATTERY))}
    json.dump(meta, open(os.path.join(OUT, f"channel_b_validation_meta{SFX}.json"), "w"), indent=2)
    open(MARKER, "w").write(json.dumps({"when": meta["when"], "code_sha": meta["code_sha"], "config": meta["config"]}))
    log(f"DONE: {nv:,} validated of {npow:,} powered ({len(df):,} live); report {os.path.join(OUT, 'channel_b_validation_report.md')}")
    return 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery").add_argument("--device", default="cpu")
    p = sub.add_parser("run"); p.add_argument("--device", default="cpu"); p.add_argument("--top-regions", type=int, default=TOP_REGIONS)
    p.add_argument("--min-regions", type=int, default=MIN_REGIONS); p.add_argument("--k", type=int, default=K); p.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    return run_battery(a.device) if a.cmd == "battery" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
