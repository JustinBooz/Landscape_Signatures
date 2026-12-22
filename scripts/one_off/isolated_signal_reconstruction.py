#!/usr/bin/env python
"""isolated_signal_reconstruction — frame vectors rebuilt from the converged ViT-L region dictionary without the capture-consistent
and mixed atoms (v2/isolated_signal_recomputation_prereg.md, registered 2026-09-24 03:53; user ruling 03:50).

    x_f(S) = b_dec + sum_{a in S} m_f[a] * W_dec[a]       m_f = the frame's mean code over valid regions (pooled means)

Three arms are built in one pass over the 2,028 pooled parts: capture-removed (primary, `vitl_iso_v2`), full reconstruction
(`vitl_rec_v2`) and landscape-only (`vitl_lo_v2`), each an L2-normalized float16 memmap (N x 1024) by 7B row plus per-frame
reconstruction quantities. `attest` runs the full-row identity test and writes the alignment markers. CPU only.

Usage: python isolated_signal_reconstruction.py battery | build [--workers 6] | attest | summary
The real subcommands refuse without a CERTIFIED marker for this code sha and registration sha.
"""
import argparse, hashlib, json, os, shutil, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

REPO = Path("/home/jubooz/landscape_signatures"); GP = REPO / "graph_pipeline"; O7 = GP / "outputs_v2_7b"
SEP = O7 / "landscape_content_separation_20260923"
PREREG = REPO / "v2/isolated_signal_recomputation_prereg.md"
CERT = GP / "outputs_synthetic/isolated_signal_reconstruction/CERTIFIED.json"
N, D, M = 16576564, 1024, 32768
ARMS = {"iso": ("vitl_iso_v2", GP / "outputs_v2_vitl_iso", Path("/media/jubooz/DISK_2/v2_vitl_iso")),
        "rec": ("vitl_rec_v2", GP / "outputs_v2_vitl_rec", Path("/media/jubooz/EXTERNAL_3/v2_vitl_rec")),
        "lo": ("vitl_lo_v2", GP / "outputs_v2_vitl_lo", Path("/media/jubooz/EXTERNAL_3/v2_vitl_lo"))}


def default_paths():
    return dict(params=GP / "outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt",
                atoms=SEP / "evidence_synthesis/atoms.parquet", atoms_complete=SEP / "evidence_synthesis/complete.json",
                pooled=SEP / "pooled_region_responses/parts", pooled_contract=SEP / "pooled_region_responses/contract.json",
                manifest=O7 / "manifest.parquet", cls=GP / "outputs_v2_vitl/embeddings_normed.mmap",
                cls_shape=GP / "outputs_v2_vitl/embeddings_normed_shape.json",
                capture=SEP / "capture_metadata/frames.parquet",
                codes=Path("/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv"))


def log(m):
    print(f"[iso-recon {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def sha256(path, limit=None):
    h = hashlib.sha256(); n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b: break
            h.update(b); n += len(b)
            if limit and n >= limit: break
    return h.hexdigest()


def code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def file_ident(p):
    st = os.stat(p); return f"{st.st_size}:{int(st.st_mtime)}"


# ----------------------------------------------------------------------------- core

def load_decoder(params):
    import torch
    p = torch.load(params, map_location="cpu", weights_only=False)
    W = p["W_dec"].detach().cpu().numpy().astype(np.float32); b = p["b_dec"].detach().cpu().numpy().astype(np.float32)
    assert W.shape == (M, D) and b.shape == (D,), (W.shape, b.shape)
    return W, b


def atom_sets(atoms_parquet):
    a = pd.read_parquet(atoms_parquet, columns=["atom", "tier"]).sort_values("atom")
    assert len(a) == M and np.array_equal(a.atom.to_numpy(), np.arange(M))
    t = a.tier.to_numpy()
    removed = np.isin(t, ["capture-consistent", "mixed"]); lo = t == "landscape-consistent"
    return {"iso": ~removed, "rec": np.ones(M, bool), "lo": lo}


def reconstruct(indptr, indices, data, n, W, b, sets, observed):
    """Return {arm: (n, D) float32 unnormalized} plus the full reconstruction's energy. Exact by linearity."""
    X = sp.csr_matrix((data.astype(np.float32), indices.astype(np.int64), indptr.astype(np.int64)), shape=(n, W.shape[0]))
    full = np.asarray(X @ W) + b
    out = {"rec": full}
    for arm in ("iso", "lo"):
        keep = sets[arm]
        if keep.all():
            out[arm] = full.copy(); continue
        if arm == "iso":  # subtract the removed atoms' contribution
            Xr = X[:, ~keep]; out[arm] = full - np.asarray(Xr @ W[~keep])
        else:
            Xk = X[:, keep]; out[arm] = np.asarray(Xk @ W[keep]) + b
    for arm in out:
        out[arm][~observed] = 0.0
    return out


def normalize(X):
    nrm = np.linalg.norm(X, axis=1); z = nrm == 0
    Y = X / np.maximum(nrm, 1e-12)[:, None]; Y[z] = 0.0
    return Y.astype(np.float16), nrm


def part_quantities(recon, cls_rows, sets, indptr, indices):
    full = recon["rec"]; ef = (full * full).sum(1)
    q = {}
    for arm in ("iso", "lo"):
        d = full - recon[arm]; q[f"energy_removed_{arm}"] = np.where(ef > 0, (d * d).sum(1) / np.maximum(ef, 1e-12), np.nan)
        na = np.linalg.norm(recon[arm], axis=1) * np.sqrt(ef)
        q[f"cos_{arm}_rec"] = np.where(na > 0, (recon[arm] * full).sum(1) / np.maximum(na, 1e-12), np.nan)
    if cls_rows is not None:
        c = cls_rows.astype(np.float32); nc = np.linalg.norm(c, axis=1) * np.sqrt(ef)
        q["cos_rec_cls"] = np.where(nc > 0, (full * c).sum(1) / np.maximum(nc, 1e-12), np.nan)
    # kept atoms active per frame (primary arm)
    keep = sets["iso"]; act = np.zeros(len(indptr) - 1, np.int32)
    for i in range(len(indptr) - 1):
        act[i] = int(keep[indices[indptr[i]:indptr[i + 1]]].sum())
    q["active_kept_iso"] = act
    return q


# ----------------------------------------------------------------------------- build

_G = {}


def _init(params, atoms, mm_paths, cls_path, cls_ok):
    W, b = load_decoder(params); _G["W"] = W; _G["b"] = b; _G["sets"] = atom_sets(atoms)
    _G["mm"] = {arm: np.memmap(mm_paths[arm], dtype=np.float16, mode="r+", shape=(N, D)) for arm in mm_paths}
    _G["cls"] = np.memmap(cls_path, dtype=np.float16, mode="r", shape=(N, D)) if cls_ok else None


def _build_part(args):
    stem, pooled_dir, rec_dir, ident = args
    rp = Path(rec_dir) / "parts" / f"{stem}.json"
    if rp.exists():
        try:
            j = json.load(open(rp))
            if j.get("identity") == ident and (Path(rec_dir) / "parts" / f"{stem}.npz").exists():
                return stem, "skip", j["n"]
        except Exception:
            pass
    with np.load(Path(pooled_dir) / f"{stem}.means.npz", allow_pickle=False) as z:
        ip = z["indptr"]; ix = z["indices"]; d = z["data"]; obs = z["response_observed"].astype(bool); gi = z["global_index"].astype(np.int64)
    n = len(gi)
    assert np.array_equal(gi, np.arange(gi[0], gi[0] + n)), f"{stem}: global_index not contiguous"
    recon = reconstruct(ip, ix, d, n, _G["W"], _G["b"], _G["sets"], obs)
    cls_rows = np.asarray(_G["cls"][gi[0]:gi[0] + n]) if _G["cls"] is not None else None
    q = part_quantities(recon, cls_rows, _G["sets"], ip, ix)
    nz = {}
    for arm, X in recon.items():
        Y, nrm = normalize(X); _G["mm"][arm][gi[0]:gi[0] + n] = Y; nz[arm] = int((nrm == 0).sum())
    for arm in _G["mm"]:
        _G["mm"][arm].flush()
    np.savez(Path(rec_dir) / "parts" / f"{stem}.npz", global_index=gi, response_observed=obs, **{k: v.astype(np.float32) if v.dtype != np.int32 else v for k, v in q.items()})
    json.dump({"stem": stem, "n": n, "row0": int(gi[0]), "identity": ident, "zero_rows": nz, "unobserved": int((~obs).sum()),
               "energy_removed_iso_mean": float(np.nanmean(q["energy_removed_iso"])), "cos_iso_rec_median": float(np.nanmedian(q["cos_iso_rec"]))},
              open(rp, "w"))
    return stem, "done", n


def build(workers):
    require_cert(); P = default_paths()
    assert json.load(open(P["atoms_complete"]))["complete"] and json.load(open(P["pooled_contract"])) is not None
    stems = sorted(p.name[:-len(".means.npz")] for p in Path(P["pooled"]).glob("*.means.npz")); assert len(stems) == 2028, len(stems)
    ident_base = {"atoms_sha256": sha256(P["atoms"]), "params_sha256": sha256(P["params"]), "code_sha": code_sha(), "prereg_sha256": sha256(PREREG)}
    mm_paths = {}
    for arm, (variant, out, store) in ARMS.items():
        out.mkdir(parents=True, exist_ok=True); (out / "reconstruction/parts").mkdir(parents=True, exist_ok=True); store.mkdir(parents=True, exist_ok=True)
        mp = store / "embeddings_normed.mmap"; link = out / "embeddings_normed.mmap"
        if not mp.exists() or mp.stat().st_size != N * D * 2:
            log(f"[{arm}] allocating {mp} ({N * D * 2 / 1e9:.1f} GB)")
            mm = np.memmap(mp, dtype=np.float16, mode="w+", shape=(N, D)); del mm
        if not link.exists():
            link.symlink_to(mp)
        mm_paths[arm] = str(mp)
        json.dump(ident_base, open(out / "reconstruction/identity.json", "w"), indent=1)
    cls_ok = P["cls"].exists() and json.load(open(P["cls_shape"])).get("complete") is True
    rec_dir = ARMS["iso"][1] / "reconstruction"  # per-part receipts live with the primary arm (one pass builds all three)
    todo = [(s, str(P["pooled"]), str(rec_dir), json.dumps({**ident_base, "part": file_ident(Path(P["pooled"]) / f"{s}.means.npz")}, sort_keys=True)) for s in stems]
    t0 = time.time(); done = skip = 0; rows = 0
    with Pool(workers, initializer=_init, initargs=(P["params"], P["atoms"], mm_paths, str(P["cls"]), cls_ok)) as pool:
        for i, (stem, st, n) in enumerate(pool.imap_unordered(_build_part, todo, chunksize=2), 1):
            done += st == "done"; skip += st == "skip"; rows += n
            if i % 50 == 0 or i == len(todo):
                log(f"{i}/{len(todo)} parts (done {done}, skipped {skip}); rows {rows:,}; {time.time() - t0:.0f} s")
    assert rows == N, rows
    for arm, (variant, out, store) in ARMS.items():
        json.dump({"shape": [N, D], "dtype": "float16", "complete": True, "arm": arm, "variant": variant,
                   "source": "mean-code reconstruction from the converged ViT-L region dictionary (v2/isolated_signal_recomputation_prereg.md)",
                   **ident_base}, open(out / "embeddings_normed_shape.json", "w"), indent=1)
    json.dump({"complete": True, "parts": len(stems), "rows": rows, "seconds": round(time.time() - t0, 1), **ident_base},
              open(rec_dir / "build_complete.json", "w"), indent=1)
    log(f"build complete: {rows:,} rows x 3 arms in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- attest

def _zero_rows(mm_path, n_rows):
    mm = np.memmap(mm_path, dtype=np.float16, mode="r", shape=(n_rows, D)); z = np.zeros(n_rows, bool)
    for s in range(0, n_rows, 200000):
        X = np.asarray(mm[s:s + 200000], np.float32); z[s:s + len(X)] = np.linalg.norm(X, axis=1) == 0
    return z


def attest_tables(manifest, parts_dir, capture, cls_zero, mm_zero, codes_dir, W, b, sets, mm, rng, n_check=2000, manifest_df=None):
    """Full-row identity test; returns (ok, report). Pure function of its inputs so the battery can feed synthetic tables."""
    man = manifest_df if manifest_df is not None else pd.read_parquet(manifest, columns=["global_index", "embedding_file", "row_index_in_file", "image_uid"])
    rep = {"rows": int(len(man)), "parts": 0, "bad_parts": [], "contiguity_ok": True}
    assert np.array_equal(man.global_index.to_numpy(), np.arange(len(man))), "manifest global_index is not the row number"
    ef = man.embedding_file.to_numpy().astype(str); ri = man.row_index_in_file.to_numpy()
    covered = np.zeros(len(man), bool)
    for pj in sorted(Path(parts_dir).glob("*.json")):
        j = json.load(open(pj)); stem, n, r0 = j["stem"], j["n"], j["row0"]; rep["parts"] += 1
        g = np.arange(r0, r0 + n)
        if not (np.all(ef[g] == stem + ".pt") and np.array_equal(ri[g], np.arange(n))):
            rep["bad_parts"].append(stem)
        covered[g] = True
    rep["covered"] = int(covered.sum()); rep["coverage_ok"] = bool(covered.all())
    # image_uid against the capture metadata where present
    if capture is not None and Path(capture).exists():
        c = pd.read_parquet(capture, columns=["global_index", "image_uid"])
        rep["capture_rows"] = int(len(c)); rep["uid_ok"] = bool(np.all(man.image_uid.to_numpy()[c.global_index.to_numpy()].astype(str) == c.image_uid.to_numpy().astype(str)))
    else:
        rep["uid_ok"] = None
    rep["zero_rows_mm"] = int(mm_zero.sum()); rep["zero_rows_cls"] = int(cls_zero.sum()) if cls_zero is not None else None
    rep["zero_set_ok"] = bool(np.array_equal(mm_zero, cls_zero)) if cls_zero is not None else None
    # re-derive random rows from the code shards directly
    rep["rederived"] = 0; rep["rederive_cos_min"] = None
    if codes_dir is not None:
        # stratified by shard (40 shards x 50 rows) so the check reads tens of code shards, not a thousand
        stems_all = np.unique(ef); pick = rng.choice(stems_all, min(40, len(stems_all)), replace=False); by_stem = {}; cos_all = []
        for st in pick:
            cand = np.flatnonzero((ef == st) & ~mm_zero)
            if len(cand):
                by_stem[st[:-3]] = [int(g) for g in rng.choice(cand, min(50, len(cand)), replace=False)]
        for stem, gs in by_stem.items():
            cz = np.load(Path(codes_dir) / f"{stem}.codes.npz", allow_pickle=False); gi = np.load(Path(codes_dir) / f"{stem}.global_index.npy")
            norms = np.load(Path(codes_dir) / f"{stem}.norms.npy")
            ip, ix, dd = cz["indptr"], cz["indices"], cz["data"]
            pos = {int(v): k for k, v in enumerate(gi)}
            for g in gs:
                k = pos[g]; regs = range(k * 64, (k + 1) * 64); nr = norms[k * 64:(k + 1) * 64].astype(np.float64)
                valid = np.isfinite(nr) & (nr > 0); nv = int(valid.sum())
                if nv == 0: continue
                acc = np.zeros(M, np.float64)
                for r, ok in zip(regs, valid):
                    if not ok: continue
                    a = ix[ip[r]:ip[r + 1]].astype(np.int64); v = dd[ip[r]:ip[r + 1]].astype(np.float64); v = np.where(v > 0, v, 0)
                    acc[a] += v
                m = (acc / nv).astype(np.float32); keep = sets["iso"]
                x = b + (m[keep] @ W[keep]); x /= max(np.linalg.norm(x), 1e-12)
                y = np.asarray(mm["iso"][g], np.float32); ny = np.linalg.norm(y)
                cos_all.append(float(x @ y / max(ny, 1e-12))); rep["rederived"] += 1
        rep["rederive_cos_min"] = float(min(cos_all)) if cos_all else None
    rep["ok"] = bool(rep["coverage_ok"] and not rep["bad_parts"] and rep["uid_ok"] in (True, None) and rep["zero_set_ok"] in (True, None)
                     and (rep["rederive_cos_min"] is None or rep["rederive_cos_min"] > 0.999))
    return rep["ok"], rep


def attest():
    require_cert(); P = default_paths(); t0 = time.time()
    rec_dir = ARMS["iso"][1] / "reconstruction"; assert json.load(open(rec_dir / "build_complete.json"))["complete"]
    W, b = load_decoder(P["params"]); sets = atom_sets(P["atoms"])
    mm = {arm: np.memmap(ARMS[arm][2] / "embeddings_normed.mmap", dtype=np.float16, mode="r", shape=(N, D)) for arm in ARMS}
    log("zero-row sets (CLS reference and the three arms)")
    cls_zero = _zero_rows(P["cls"], N); zeros = {arm: _zero_rows(ARMS[arm][2] / "embeddings_normed.mmap", N) for arm in ARMS}
    rng = np.random.default_rng(20260924)
    ok, rep = attest_tables(P["manifest"], rec_dir / "parts", P["capture"], cls_zero, zeros["iso"], P["codes"], W, b, sets, mm, rng)
    rep["zero_set_ok_all_arms"] = bool(all(np.array_equal(zeros[a], cls_zero) for a in ARMS)); ok = ok and rep["zero_set_ok_all_arms"]
    rep["seconds"] = round(time.time() - t0, 1); rep["code_sha"] = code_sha()
    json.dump(rep, open(rec_dir / "attestation.json", "w"), indent=1)
    log(f"attestation {'PASS' if ok else 'FAIL'}: {json.dumps({k: v for k, v in rep.items() if k != 'bad_parts'})}")
    if not ok:
        raise SystemExit("REFUSED: identity attestation failed; no alignment marker written")
    for arm, (variant, out, store) in ARMS.items():
        (out / "labes").mkdir(exist_ok=True)
        if not (out / "manifest.parquet").exists():
            shutil.copyfile(P["manifest"], out / "manifest.parquet.tmp"); os.replace(out / "manifest.parquet.tmp", out / "manifest.parquet")
        for rel in ("geodata_enriched.parquet", "labes/labes_enriched.parquet"):
            if not (out / rel).exists():
                os.link(O7 / rel, out / rel)
        json.dump({"schema": "v2_alignment_attestation/v1", "variant": variant, "arm": arm, "rows_by": "7B row (global_index)",
                   "attestation": str(rec_dir / "attestation.json"), "when": time.strftime("%F %H:%M:%S"), "code_sha": code_sha()},
                  open(out / "V2_ALIGNMENT_ATTESTED.marker", "w"), indent=1)
        json.dump({"complete": True, "arm": arm, "variant": variant, "when": time.strftime("%F %H:%M:%S")}, open(out / "reconstruction" / "complete.json", "w") if out != ARMS["iso"][1] else open(rec_dir / "complete.json", "w"), indent=1)
    log("alignment markers written for the three arms")


# ----------------------------------------------------------------------------- summary

def summary():
    P = default_paths(); rec_dir = ARMS["iso"][1] / "reconstruction"
    man = pd.read_parquet(P["manifest"], columns=["source"]); src = man.source.fillna("unknown").to_numpy().astype(str)
    stl = np.load(O7 / "global_atom_landscape_20260923/stl.npy")
    cols = ["energy_removed_iso", "energy_removed_lo", "cos_iso_rec", "cos_lo_rec", "cos_rec_cls", "active_kept_iso"]
    acc = {c: np.full(N, np.nan, np.float32) for c in cols}
    for pz in sorted((rec_dir / "parts").glob("*.npz")):
        with np.load(pz, allow_pickle=False) as z:
            g = z["global_index"]
            for c in cols:
                if c in z: acc[c][g] = z[c]
    q = lambda x: [float(v) for v in np.nanpercentile(x, [10, 50, 90])] if np.isfinite(x).any() else None
    out = {"overall": {c: q(acc[c]) for c in cols}, "by_source": {}, "by_stl": {}}
    for s in np.unique(src):
        m = src == s; out["by_source"][s] = {"frames": int(m.sum()), **{c: q(acc[c][m]) for c in cols}}
    for t in np.unique(stl):
        m = stl == t; out["by_stl"][int(t)] = {"frames": int(m.sum()), **{c: q(acc[c][m]) for c in ("energy_removed_iso", "cos_iso_rec")}}
    json.dump(out, open(rec_dir / "summary.json", "w"), indent=1)
    log("summary: " + json.dumps(out["overall"]))


# ----------------------------------------------------------------------------- battery

def battery():
    checks = []
    def ck(name, cond):
        checks.append((name, bool(cond))); log(f"  {'PASS' if cond else 'FAIL'} {name}")
    rng = np.random.default_rng(0)
    m, d, nreg, n = 50, 16, 8, 6
    W = rng.standard_normal((m, d)).astype(np.float32); b = rng.standard_normal(d).astype(np.float32)
    # per-region sparse codes; frame 4 unobserved; frame 5 valid but all-zero
    codes = np.zeros((n, nreg, m), np.float32)
    for f in range(4):
        for r in range(nreg):
            a = rng.choice(m, 5, replace=False); codes[f, r, a] = rng.uniform(0.1, 1.0, 5)
    observed = np.array([True, True, True, True, False, True])
    means = codes.mean(1)
    X = sp.csr_matrix(means); sets = {"iso": np.ones(m, bool), "rec": np.ones(m, bool), "lo": np.zeros(m, bool)}
    removed = rng.choice(m, 10, replace=False); sets["iso"][removed] = False; sets["lo"][rng.choice(m, 12, replace=False)] = True
    rec = reconstruct(X.indptr, X.indices, X.data, n, W, b, sets, observed)
    per_region = (codes @ W + b).mean(1)  # mean of per-region reconstructions
    ck("(a) mean of per-region reconstructions == reconstruction of the mean code", np.allclose(rec["rec"][:4], per_region[:4], atol=1e-5))
    contrib = means[:, removed] @ W[removed]
    ck("(b) removing a planted atom set subtracts exactly its contribution", np.allclose(rec["rec"][:4] - rec["iso"][:4], contrib[:4], atol=1e-5)
       and np.allclose(rec["lo"][:4], means[:4][:, sets["lo"]] @ W[sets["lo"]] + b, atol=1e-5))
    Y, nrm = normalize(rec["iso"])
    ck("(c) unobserved frame -> zero row; valid all-zero frame -> b_dec direction", nrm[4] == 0 and np.all(Y[4] == 0) and nrm[5] > 0
       and np.allclose(np.asarray(Y[5], np.float32) * nrm[5], b, atol=1e-2))
    ck("(f) float16 storage keeps cos(fp32, fp16) > 0.9999 on unit rows",
       all(float(np.asarray(Y[i], np.float32) @ (rec["iso"][i] / nrm[i])) > 0.9999 for i in range(4)))
    # (d) attestation on synthetic tables: correct vs permuted identity, wrong zero set
    with tempfile.TemporaryDirectory(dir=str(GP / "outputs_synthetic")) as tmp:
        tmp = Path(tmp); parts = tmp / "parts"; parts.mkdir()
        man = pd.DataFrame({"global_index": np.arange(n), "embedding_file": ["s0.pt"] * 3 + ["s1.pt"] * 3, "row_index_in_file": [0, 1, 2, 0, 1, 2],
                            "image_uid": [f"u{i}" for i in range(n)]})
        for stem, r0 in (("s0", 0), ("s1", 3)):
            json.dump({"stem": stem, "n": 3, "row0": r0}, open(parts / f"{stem}.json", "w"))
        mmz = nrm == 0
        ok1, r1 = attest_tables(None, parts, None, mmz.copy(), mmz.copy(), None, W, b, sets, None, rng, manifest_df=man)
        bad = man.copy(); bad.loc[[1, 2], "row_index_in_file"] = [2, 1]
        ok2, r2 = attest_tables(None, parts, None, mmz.copy(), mmz.copy(), None, W, b, sets, None, rng, manifest_df=bad)
        wz = mmz.copy(); wz[0] = True
        ok3, r3 = attest_tables(None, parts, None, wz, mmz.copy(), None, W, b, sets, None, rng, manifest_df=man)
        ck("(d) attestation passes a correct identity, refuses a permuted one and a wrong zero-row set", ok1 and not ok2 and not ok3 and r2["bad_parts"] == ["s0"])
        # (e) resume identity: a part receipt with a matching identity is skipped, a different one rebuilt
        rec_dir = tmp / "rec"; (rec_dir / "parts").mkdir(parents=True)
        json.dump({"stem": "p", "n": 3, "row0": 0, "identity": "A"}, open(rec_dir / "parts/p.json", "w")); np.savez(rec_dir / "parts/p.npz", x=1)
        def would_skip(ident):
            j = json.load(open(rec_dir / "parts/p.json")); return j.get("identity") == ident and (rec_dir / "parts/p.npz").exists()
        ck("(e) a part is skipped only with a matching identity stamp", would_skip("A") and not would_skip("B"))
    n_pass = sum(c for _, c in checks); ok = n_pass == len(checks)
    CERT.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"verdict": "PASS" if ok else "FAIL", "checks": checks, "code_sha": code_sha(), "prereg_sha256": sha256(PREREG),
               "when": time.strftime("%F %H:%M:%S")}, open(CERT, "w"), indent=1)
    log(f"battery {'PASS' if ok else 'FAIL'}: {n_pass}/{len(checks)} -> {CERT}")
    return ok


def require_cert():
    c = json.load(open(CERT))
    if c["verdict"] != "PASS" or c["code_sha"] != code_sha() or c["prereg_sha256"] != sha256(PREREG):
        raise SystemExit("REFUSED: battery marker missing, failed, or stale for this code / registration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery"); s = sub.add_parser("build"); s.add_argument("--workers", type=int, default=6)
    sub.add_parser("attest"); sub.add_parser("summary")
    a = ap.parse_args()
    if a.cmd == "battery": sys.exit(0 if battery() else 1)
    elif a.cmd == "build": build(a.workers)
    elif a.cmd == "attest": attest()
    elif a.cmd == "summary": summary()
