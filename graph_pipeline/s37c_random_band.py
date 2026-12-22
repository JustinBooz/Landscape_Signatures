#!/usr/bin/env python
"""s37c_random_band — IN-POOL random-dictionary crop sets and the matching features for the s37c band.

Built 2026-09-21 with the s37c fix (user: "fix it. that includes filtering/correcting the analysis to discard
generic/junk/capture-nuissance terms"; spec: v2/review_2026-09-21/ s37c fix, results_1_audit F30). The enrichment test
itself lives in s37c_region_crop_terms; this module never imports it (no circular import): it only supplies the crop sets
and the features the band is matched on, computed by ONE function for real atoms and random sets.

select    streams region_sae/lattice8_vitl_m32768_k64_s0_random/fit_codes.npz (CSR 12.8M x 32,768, deflated; indices AND
          activation values; summary.json 2026-09-17 14:02, code_sha 697caf2bcdef) restricted to the store's region rows.
          Per random atom its top store regions by activation, at most SEQ_CAP = 2 per capture sequence (seq_key) and
          N_CROP = 100 (the s37c_region_crop_select rule applied inside the store); atoms with >= MIN_CROP crops are
          eligible; a seeded sample of R = 8,000 (seed 20260921) -> band/random_sets.parquet (random_atom, crop_ids,
          activation) + band/random_sets.meta.json (its sha1).
          REFUSES when the region_row convention differs from s37c_region_crop_select (region_row // 64 == frame_row,
          region_row % 64 == cell == cell_r * 8 + cell_c; 12,800,000 code rows; the random fit read the same
          fit8_aligned.npy; 500 sampled atom crops carry their atom in the conv dictionary's codes), or when the CSR has
          no activation values.
features  per unit and captioner family: n_test_units (distinct capture sequences among the valid ON crops = the number
          of units s37c tests, since 2026-09-21 evening; it replaced n_on_valid); coherence = || mean over the valid ON crops of the unit-normalised
          (fit8_aligned[region_row] / ||.|| - channel_b_reference.npz mu_img) || (the judge1_pilot_maxdf.py:57-65
          recipe); top_sequence_share; ugc_share (source flickr or commons).
match     per real atom the N nearest random sets on the z-scored features (z by the random sets' mean / sd) ->
          band_q05 / q50 / q95, mid-rank band_percentile, band_n_matched, band_extrapolated (a feature of the atom lies
          outside the random sets' range), band_arm.
ARM 'in_pool': the pool is real core atoms' top regions plus the controls, so this band is INTERIM and likely
upward-biased. The registered out-of-pool arm (new crops and captions) needs the user's go and is not built here.
Usage (from graph_pipeline/, CPU; ~1-2 min, < 2 GB): python s37c_random_band.py select [--out DIR]
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VITL = os.path.join(HERE, "outputs_v2_vitl")
RANDOM_CFG = "lattice8_vitl_m32768_k64_s0_random"
CONV_CFG = "lattice8_vitl_m32768_k64_s0_conv"
FIT_CODES = os.path.join(VITL, "region_sae", RANDOM_CFG, "fit_codes.npz")
FIT_SUMMARY = os.path.join(VITL, "region_sae", RANDOM_CFG, "summary.json")
CONV_CODES = os.path.join(VITL, "region_sae", CONV_CFG, "fit_codes.npz")
FIT8 = os.path.join(VITL, "region_axes", "gather", "fit8_aligned.npy")
CHB_REF = os.path.join(VITL, "region_terms", "channel_b_reference.npz")
STORE = os.environ.get("CAPTION_STORE", os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops"))
N_ROWS, CELLS, LATTICE = 12_800_000, 64, 8
N_CROP, SEQ_CAP, MIN_CROP = 100, 2, 30          # = s37c_region_crop_select (the s37c battery asserts it by AST)
R_SETS, SEED_BAND, N_CONV_CHECK = 8000, 20260921, 500
ARM = "in_pool"
UGC_SOURCES = ("flickr", "commons")
FEATURES = ("n_test_units", "coherence", "top_sequence_share", "ugc_share")


def log(m):
    print(f"[s37c-band {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha1_file(path, n=1 << 22):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------ streaming the CSR codes
def _npz_small(z, name):
    with z.open(name) as f:
        return np.lib.format.read_array(f)


def _npy_header(f):
    ver = np.lib.format.read_magic(f)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    return rd(f)                                            # (shape, fortran_order, dtype)


def _npz_gather(z, name, src, chunk=16_000_000):
    """Values of the 1-D .npy member `name` at the ascending positions `src`, in one sequential pass."""
    with z.open(name) as f:
        shape, _, dtype = _npy_header(f)
        out = np.empty(len(src), dtype)
        pos, i, rest = 0, 0, b""
        while i < len(src):
            buf = rest + f.read(chunk * dtype.itemsize)
            if len(buf) < dtype.itemsize:
                break
            cut = len(buf) - len(buf) % dtype.itemsize
            a = np.frombuffer(buf[:cut], dtype); rest = buf[cut:]
            end = pos + len(a)
            j = int(np.searchsorted(src, end, side="left"))
            if j > i:
                out[i:j] = a[src[i:j] - pos]
            i, pos = j, end
    if i < len(src):
        raise SystemExit(f"[s37c-band] REFUSE: {name} ended before position {int(src[i])}")
    return out


def _ranges(st, ln):
    tot = int(ln.sum())
    return np.repeat(st - (np.cumsum(ln) - ln), ln) + np.arange(tot, dtype=np.int64)


def stream_rows(path, rows, want_data=True):
    """rows: ascending unique CSR row ids. Returns (which, cols, vals): `which` indexes `rows`."""
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    fmt = _npz_small(z, "format.npy").item()
    fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
    shape = tuple(int(x) for x in _npz_small(z, "shape.npy"))
    if fmt != "csr":
        raise SystemExit(f"[s37c-band] REFUSE: {path} is {fmt}, not csr")
    if want_data and "data.npy" not in names:
        raise SystemExit(f"[s37c-band] REFUSE: {path} carries no activation values (data.npy)")
    indptr = _npz_small(z, "indptr.npy").astype(np.int64)
    rows = np.asarray(rows, np.int64)
    st, en = indptr[rows], indptr[rows + 1]; ln = en - st
    src = _ranges(st, ln)
    cols = _npz_gather(z, "indices.npy", src).astype(np.int32)
    vals = _npz_gather(z, "data.npy", src).astype(np.float32) if want_data else None
    del src
    which = np.repeat(np.arange(len(rows), dtype=np.int32), ln)
    return which, cols, vals, shape


# ------------------------------------------------------------------------------------------ selection (pure)
def select_sets(crop_of, cols, vals, seq_key, n_crop=N_CROP, seq_cap=SEQ_CAP, min_crop=MIN_CROP):
    """crop_of[i], cols[i], vals[i]: store crop index, random atom, activation of one non-zero code. Per atom: rank by
    activation (desc), keep at most `seq_cap` per capture sequence, then the top `n_crop`. Returns {atom: (crops, acts)}
    for atoms with >= min_crop crops. Deterministic (stable sorts; ties broken by crop index)."""
    crop_of = np.asarray(crop_of, np.int64); cols = np.asarray(cols, np.int64); vals = np.asarray(vals, np.float64)
    seq = np.asarray(seq_key, np.int64)[crop_of]
    o = np.lexsort((crop_of, -vals, seq, cols))                              # atom, sequence, activation desc
    c, s = cols[o], seq[o]
    new = np.r_[True, (c[1:] != c[:-1]) | (s[1:] != s[:-1])]
    start = np.maximum.accumulate(np.where(new, np.arange(len(c)), 0))
    keep = o[(np.arange(len(c)) - start) < seq_cap]
    o2 = keep[np.lexsort((crop_of[keep], -vals[keep], cols[keep]))]           # atom, activation desc
    c2 = cols[o2]
    new2 = np.r_[True, c2[1:] != c2[:-1]]
    start2 = np.maximum.accumulate(np.where(new2, np.arange(len(c2)), 0))
    sel = o2[(np.arange(len(c2)) - start2) < n_crop]
    cs = cols[sel]
    bounds = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
    out = {}
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= min_crop:
            out[int(cs[a])] = (crop_of[sel[a:b]], vals[sel[a:b]].astype(np.float32))
    return out


def check_convention(S, n_code_rows):
    """The region_row convention of s37c_region_crop_select: region_row = frame_row * 64 + cell, cell = cell_r * 8 +
    cell_c, rows of the 12.8M-row fit sample. Returns a list of failures (empty = consistent)."""
    bad = []
    rr = S["region_row"]; fr = S["frame_row"]; cell = S["cell"]
    if not np.array_equal(rr // CELLS, fr):
        bad.append("region_row // 64 != frame_row")
    if not np.array_equal(rr % CELLS, cell):
        bad.append("region_row % 64 != cell")
    if "cell_r" in S and "cell_c" in S and not np.array_equal(S["cell_r"] * LATTICE + S["cell_c"], cell):
        bad.append("cell != cell_r * 8 + cell_c")
    if n_code_rows != N_ROWS or rr.max() >= n_code_rows:
        bad.append(f"code rows {n_code_rows} (expected {N_ROWS}) or region_row out of range")
    return bad


def _read_store_sample(store):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(store, "sample.parquet"),
                      columns=["crop_id", "region_row", "frame_row", "cell", "cell_r", "cell_c", "is_control", "atoms", "seq_key"])
    S = {c: t[c].to_numpy(zero_copy_only=False) for c in ("region_row", "frame_row", "cell", "cell_r", "cell_c", "seq_key")}
    S["crop_id"] = np.asarray(t["crop_id"].to_pylist(), dtype=object)
    S["is_control"] = t["is_control"].to_numpy(zero_copy_only=False).astype(bool)
    import pyarrow.compute as pc
    S["atom_flat"] = pc.list_flatten(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    S["atom_parent"] = pc.list_parent_indices(t["atoms"]).to_numpy(zero_copy_only=False).astype(np.int64)
    return S


def cmd_select(a):
    import pandas as pd
    band_dir = os.path.join(a.out, "band") if a.out else os.path.join(STORE, "terms", "band")
    out = os.path.join(band_dir, "random_sets.parquet")
    if os.path.exists(out):
        log(f"{out} present — skip"); return 0
    os.makedirs(band_dir, exist_ok=True)
    summ = json.load(open(FIT_SUMMARY))
    if os.path.realpath(summ.get("x_path", "")) != os.path.realpath(FIT8):
        raise SystemExit(f"[s37c-band] REFUSE: the random fit read {summ.get('x_path')}, not {FIT8}")
    S = _read_store_sample(STORE)
    order = np.argsort(S["region_row"], kind="stable")
    rows = S["region_row"][order]
    if len(np.unique(rows)) != len(rows):
        raise SystemExit("[s37c-band] REFUSE: region_row is not unique per crop")
    which, cols, vals, shape = stream_rows(FIT_CODES, rows, want_data=True)
    bad = check_convention(S, shape[0])
    if shape[1] != 32768:
        bad.append(f"random dictionary width {shape[1]}")
    if len(vals) == 0 or float(vals.min()) == float(vals.max()):
        bad.append("the CSR carries no activation values (all equal)")
    # the conv dictionary must hold each sampled atom crop's atom in the same row (the convention used by select)
    rng = np.random.default_rng(SEED_BAND)
    pick = rng.choice(len(S["atom_flat"]), min(N_CONV_CHECK, len(S["atom_flat"])), replace=False)
    crop_i = S["atom_parent"][pick]; atom_i = S["atom_flat"][pick]
    rr = S["region_row"][crop_i]; uo = np.unique(rr)
    w2, c2, _, sh2 = stream_rows(CONV_CODES, uo, want_data=False)
    have = set(zip(uo[w2].tolist(), c2.tolist()))
    miss = sum((int(r), int(at)) not in have for r, at in zip(rr, atom_i))
    if miss:
        bad.append(f"{miss}/{len(pick)} sampled atom crops lack their atom in the conv codes at region_row")
    if bad:
        raise SystemExit("[s37c-band] REFUSE: region_row convention mismatch: " + "; ".join(bad))
    crop_of = order[which]
    sets = select_sets(crop_of, cols, vals, S["seq_key"])
    del which, cols, vals, crop_of
    elig = np.array(sorted(sets), np.int64)
    chosen = np.sort(np.random.default_rng(SEED_BAND).choice(elig, min(R_SETS, len(elig)), replace=False))
    df = pd.DataFrame({"random_atom": chosen,
                       "crop_ids": [[str(S["crop_id"][i]) for i in sets[int(r)][0]] for r in chosen],
                       "activation": [sets[int(r)][1].tolist() for r in chosen]})
    df.to_parquet(out, index=False)
    meta = {"sha1": sha1_file(out), "arm": ARM, "random_cfg": RANDOM_CFG, "fit_codes_summary": {k: summ.get(k) for k in ("code_sha", "when", "seed", "n_rows")},
            "store": STORE, "store_sample_sha1": sha1_file(os.path.join(STORE, "sample.parquet")), "n_store_regions": int(len(rows)),
            "n_random_atoms_eligible": int(len(elig)), "R": int(len(chosen)), "seed": SEED_BAND,
            "rule": {"N_CROP": N_CROP, "SEQ_CAP": SEQ_CAP, "MIN_CROP": MIN_CROP}, "convention_checks": "passed",
            "conv_check_n": int(len(pick)), "when": time.strftime("%F %H:%M")}
    json.dump(meta, open(os.path.join(band_dir, "random_sets.meta.json"), "w"), indent=2)
    log(f"random sets: {len(chosen):,} of {len(elig):,} eligible random atoms -> {out}")
    return 0


def load_random_sets(band_dir):
    import pandas as pd
    p = os.path.join(band_dir, "random_sets.parquet"); m = os.path.join(band_dir, "random_sets.meta.json")
    if not (os.path.exists(p) and os.path.exists(m)):
        raise SystemExit(f"[s37c-band] REFUSE: no random sets in {band_dir} (run s37c_random_band.py select)")
    sha = sha1_file(p)
    if json.load(open(m)).get("sha1") != sha:
        raise SystemExit(f"[s37c-band] REFUSE: {p} does not match its meta sha1")
    return pd.read_parquet(p), sha


# ------------------------------------------------------------------------------------------ features (one function)
def center_norm(X, mu):
    X = np.asarray(X, np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    X = X - mu[None, :]
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


class Fit8Reader:
    """Rows of fit8_aligned.npy (12.8M x 1024 float16) by region_row through pread (no mmap), centred and normalised
    exactly as the coherence recipe."""

    def __init__(self, path=FIT8, ref=CHB_REF):
        with open(path, "rb") as f:
            shape, fortran, dtype = _npy_header(f)
            self.off = f.tell()
        if fortran or dtype != np.float16 or shape[0] != N_ROWS:
            raise SystemExit(f"[s37c-band] REFUSE: {path} is {shape} {dtype} fortran={fortran}")
        self.d = int(shape[1]); self.rowbytes = self.d * 2
        self.fd = os.open(path, os.O_RDONLY)
        self.mu = np.load(ref)["mu_img"].astype(np.float32)
        self.path = path

    def __call__(self, region_rows):
        region_rows = np.asarray(region_rows, np.int64)
        X = np.empty((len(region_rows), self.d), np.float32)
        for i in np.argsort(region_rows, kind="stable"):
            X[i] = np.frombuffer(os.pread(self.fd, self.rowbytes, self.off + int(region_rows[i]) * self.rowbytes), np.float16)
        return center_norm(X, self.mu)


def unit_features(units, valid, seq_key, ugc, region_row, reader, chunk=20000):
    """units: list of int arrays (all ON crop indices of each unit); valid: {family: bool per crop}. The SAME function
    serves real atoms and random sets. Returns {family: dict(feature -> array over units)}."""
    fams = list(valid)
    per = {f: [np.asarray(u, np.int64)[valid[f][np.asarray(u, np.int64)]] for u in units] for f in fams}
    allc = [x for f in fams for x in per[f] if len(x)]
    need = np.unique(np.concatenate(allc)) if allc else np.zeros(0, np.int64)
    pos = np.full(len(seq_key), -1, np.int64); pos[need] = np.arange(len(need))
    M = {}
    for f in fams:
        r = [np.full(len(x), i) for i, x in enumerate(per[f]) if len(x)]
        c = [pos[x] for x in per[f] if len(x)]
        w = [np.full(len(x), 1.0 / len(x)) for x in per[f] if len(x)]
        M[f] = sparse.csc_matrix((np.concatenate(w) if w else np.zeros(0), (np.concatenate(r) if r else np.zeros(0, int),
                                  np.concatenate(c) if c else np.zeros(0, int))), shape=(len(units), len(need)))
    acc = {f: None for f in fams}
    for s in range(0, len(need), chunk):
        X = reader(np.asarray(region_row)[need[s:s + chunk]])
        for f in fams:
            part = M[f][:, s:s + chunk] @ X
            acc[f] = part if acc[f] is None else acc[f] + part
    out = {}
    for f in fams:
        n = np.array([len(x) for x in per[f]], np.int64)
        coh = np.linalg.norm(acc[f], axis=1) if acc[f] is not None else np.zeros(len(units))
        coh = np.where(n > 0, coh, np.nan)
        tss = np.full(len(units), np.nan); ugs = np.full(len(units), np.nan); nu = np.zeros(len(units))
        for i, x in enumerate(per[f]):
            if len(x):
                _, cnt = np.unique(np.asarray(seq_key)[x], return_counts=True)
                tss[i] = cnt.max() / len(x); ugs[i] = float(np.asarray(ugc)[x].mean()); nu[i] = len(cnt)
        out[f] = {"n_test_units": nu, "n_on_valid": n.astype(float), "coherence": coh, "top_sequence_share": tss, "ugc_share": ugs}
    return out


def band_match(real_F, real_stat, rand_F, rand_stat, k=50, block=512):
    """real_F (A, d), rand_F (R, d) feature matrices (columns = FEATURES); real_stat (A,), rand_stat (R,). Per real atom
    the k nearest random sets on features z-scored by the random sets' mean / sd (stable tie-break by index).
    Returns dict of arrays: band_q05, band_q50, band_q95, band_percentile (mid-rank), band_n_matched, band_extrapolated."""
    real_F = np.asarray(real_F, np.float64); rand_F = np.asarray(rand_F, np.float64)
    real_stat = np.asarray(real_stat, np.float64); rand_stat = np.asarray(rand_stat, np.float64)
    A = len(real_F); ok = np.isfinite(rand_F).all(1) & np.isfinite(rand_stat)
    rand_F, rand_stat = rand_F[ok], rand_stat[ok]
    res = {k_: np.full(A, np.nan) for k_ in ("band_q05", "band_q50", "band_q95", "band_percentile")}
    res["band_n_matched"] = np.zeros(A, np.int64); res["band_extrapolated"] = np.zeros(A, bool)
    if len(rand_F) == 0 or A == 0:
        return res
    mu = rand_F.mean(0); sd = rand_F.std(0); sd = np.where(sd > 0, sd, 1.0)
    lo, hi = rand_F.min(0), rand_F.max(0)
    Zr = (rand_F - mu) / sd
    kk = min(k, len(Zr))
    for s in range(0, A, block):
        Fq = real_F[s:s + block]; fin = np.isfinite(Fq).all(1)
        Zq = (np.where(np.isfinite(Fq), Fq, 0.0) - mu) / sd
        d = ((Zq[:, None, :] - Zr[None, :, :]) ** 2).sum(2)
        idx = np.argsort(d, axis=1, kind="stable")[:, :kk]
        band = rand_stat[idx]
        x = real_stat[s:s + block]
        q = np.quantile(band, [0.05, 0.5, 0.95], axis=1)
        pct = ((band < x[:, None]).sum(1) + 0.5 * (band == x[:, None]).sum(1)) / kk
        for j, name in enumerate(("band_q05", "band_q50", "band_q95")):
            res[name][s:s + block] = np.where(fin, q[j], np.nan)
        res["band_percentile"][s:s + block] = np.where(fin & np.isfinite(x), pct, np.nan)
        res["band_n_matched"][s:s + block] = np.where(fin, kk, 0)
        res["band_extrapolated"][s:s + block] = fin & ((Fq < lo) | (Fq > hi)).any(1)
    return res


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select").add_argument("--out", default=None)
    a = ap.parse_args()
    return cmd_select(a)


if __name__ == "__main__":
    sys.exit(main())
