"""Apply the channel-B hygiene amendment (reg. 3 Amendment 2, user 2026-09-06 17:40) to s37_region_terms.py
and the tagged primary-config lookup. Run ONLY when no s37 unit is active (the battery marker pins the module)."""
import os, re, sys
P = "/home/jubooz/landscape_signatures/graph_pipeline/s37_region_terms.py"
s = open(P).read()
assert "channel_b_reference" not in s, "already patched"

# --- tagged primary config (Amendment 3 of reg. 2) -------------------------------------------------
old = '''    sm = json.load(open(os.path.join(SAE_OUT, "lattice8_vitl_m32768_k64_s0", "score_meta.json")))'''
new = '''    sm = json.load(open(os.path.join(SAE_OUT, _primary_cfg(), "score_meta.json")))'''
assert s.count(old) == 1; s = s.replace(old, new, 1)
old = '''def _caption_frame_rows():'''
new = '''def _primary_cfg():
    """The reg.-2 primary config directory (follows S36_TAG, e.g. the 20-epoch refit `_e20`)."""
    import s36_region_sae as S36
    return S36.cfg_name(8, "vitl", 32768, 64, 0)


def _caption_frame_rows():'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

# --- channel B core (centering + hub-corrected reference + maxT bar) ------------------------------
old = '''def cmd_channel_b(a):'''
new = '''def _center(X, mu, device):
    """L2-normalise rows, remove the modality mean mu (a normalised-token mean), re-normalise."""
    import torch
    xb = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
    xb = xb / xb.norm(dim=1, keepdim=True).clamp_min(1e-6) - mu
    return xb / xb.norm(dim=1, keepdim=True).clamp_min(1e-6)


def channel_b_reference(Xf, Tc, device, n_ref=200000, n_perm=100, n_cond=2000, seed=SEED):
    """Amendment 2 (2026-09-06): the image-side modality mean mu_img over n_ref random fit-sample
    regions; per-term reference mean m_t / sd s_t of the centered cosine over those regions (the
    hub correction: a term that is close to everything is scored against its own baseline); and the
    maxT null over terms of the standardised mean for random region sets of size n_cond (n_perm draws)
    -> the per-condition family-wise bar (alpha 0.05). The standardised statistic is scale-free in n,
    so the bar is applied to conditions of other sizes too (reported)."""
    import torch
    rng = np.random.default_rng(seed)
    N = Xf.shape[0]
    ref = np.sort(rng.choice(N, min(n_ref, N), replace=False))
    Xr = torch.from_numpy(np.ascontiguousarray(Xf[ref], dtype=np.float32)).to(device)
    Xr = Xr / Xr.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mu_img = Xr.mean(0)
    Xr = Xr - mu_img; Xr = Xr / Xr.norm(dim=1, keepdim=True).clamp_min(1e-6)
    V = Tc.shape[0]
    sums = torch.zeros(V, dtype=torch.float64, device=device); sq = torch.zeros_like(sums)
    for s0 in range(0, len(ref), 16384):
        c = Xr[s0:s0 + 16384] @ Tc.T
        sums += c.sum(0).double(); sq += (c * c).sum(0).double()
    m_t = (sums / len(ref)); s_t = torch.sqrt(torch.clamp(sq / len(ref) - m_t * m_t, min=1e-12))
    m_t = m_t.float(); s_t = s_t.float()
    null = np.empty(n_perm)
    for p in range(n_perm):
        sel = torch.from_numpy(rng.choice(len(ref), n_cond, replace=False)).to(device)
        c = (Xr[sel] @ Tc.T).mean(0)
        null[p] = float(((c - m_t) / (s_t / np.sqrt(n_cond))).abs().max())
    return mu_img, m_t, s_t, null


def channel_b_condition(Xt, w, Tc, mu_img, m_t, s_t, device):
    """One condition (atom or pole): weighted mean centered cosine over its regions per term, and the
    hub-corrected z = (mean - m_t) / (s_t / sqrt(n_eff)) with the Kish effective n of the weights."""
    import torch
    xb = _center(Xt, mu_img, device)
    wt = torch.from_numpy(np.asarray(w, np.float32)).to(device); wt = wt / wt.sum()
    c = xb @ Tc.T
    mean_c = (c * wt[:, None]).sum(0)
    n_eff = float(1.0 / (wt * wt).sum())
    z = (mean_c - m_t) / (s_t / np.sqrt(n_eff))
    return z, mean_c


def cmd_channel_b(a):'''
assert s.count(old) == 1; s = s.replace(old, new, 1)

# --- cmd_channel_b body ------------------------------------------------------------------------------
i0 = s.index("def cmd_channel_b(a):"); i1 = s.index("def cmd_agree(a):")
body = '''def cmd_channel_b(a):
    """DINO.txt region x term scoring (Amendment 2: per-modality centering + hub-corrected reference +
    maxT bar): per-atom / per-pole z-rankings from the fit-sample regions (top-activating), and per-region
    top-3 hub-corrected terms corpus-wide."""
    import shutil
    import torch
    import pandas as pd
    from scipy import sparse
    import dinotxt_bridge as DB
    import extract_vitl_patch_stream as X
    _refuse(need=(os.path.join(SAE_OUT, "REGION_SAE_DONE.marker"),))
    voc = pd.read_parquet(os.path.join(OUT, "vocabulary.parquet"))
    tp = os.path.join(OUT, "text_patch_matrix.npy")
    if not os.path.exists(tp):
        model, tok, _prov = DB._model()
        terms = list(voc.term); parts = []
        for i in range(0, len(terms), 500):                 # block-wise: embed_texts keeps a block's 80x templates on the GPU
            _Tf, Tp_b = DB.embed_texts(model, tok, terms[i:i + 500], chunk=256)
            parts.append(np.asarray(Tp_b, np.float32).astype(np.float16)); del _Tf, Tp_b; torch.cuda.empty_cache()
        np.save(tp, np.concatenate(parts))
        del model
        torch.cuda.empty_cache()
    Tp = torch.from_numpy(np.load(tp).astype(np.float32)).to(a.device)          # (V, 1024) normed
    Tp = Tp / Tp.norm(dim=1, keepdim=True).clamp_min(1e-6)
    mu_txt = Tp.mean(0)
    Tc = Tp - mu_txt; Tc = Tc / Tc.norm(dim=1, keepdim=True).clamp_min(1e-6)     # centered text vectors
    cfg = os.path.join(SAE_OUT, _primary_cfg())
    A = sparse.load_npz(os.path.join(cfg, "fit_codes.npz")).tocsc()
    Xf = np.load(os.path.join(AXES_OUT, "gather", "fit8_aligned.npy"), mmap_mode="r")
    t0 = time.time()
    mu_img, m_t, s_t, null = channel_b_reference(Xf, Tc, a.device, n_cond=a.top_regions)
    bar = float(np.quantile(null, 0.95))
    np.savez(os.path.join(OUT, "channel_b_reference.npz"), mu_img=mu_img.cpu().numpy(), mu_txt=mu_txt.cpu().numpy(),
             m_t=m_t.cpu().numpy(), s_t=s_t.cpu().numpy(), null_max_abs_z=null, bar=bar)
    log(f"channel B reference: {len(voc):,} terms; hub baseline m_t median {float(m_t.median()):.4f} "
        f"(max {float(m_t.max()):.4f}), s_t median {float(s_t.median()):.4f}; maxT bar (n {a.top_regions}, 100 draws) {bar:.2f}; "
        f"{(time.time() - t0) / 60:.1f} min")
    live = np.flatnonzero(np.diff(A.indptr) >= a.min_regions)
    rank_a, prof, recs = {}, {}, []
    t0 = time.time()
    for i, at in enumerate(live):
        col = A.getcol(at)
        rows, vals = col.indices, col.data
        o = np.argsort(-vals)[: a.top_regions]; top, w = rows[o], vals[o]
        srt = np.argsort(top); top, w = top[srt], w[srt]                     # rows sorted for the memmap; weights aligned
        z, mean_c = channel_b_condition(Xf[top], w, Tc, mu_img, m_t, s_t, a.device)
        zc = z.cpu().numpy(); order = np.argsort(-zc)
        rank_a[int(at)] = order[:200].tolist()
        prof[int(at)] = mean_c.cpu().numpy().astype(np.float16)
        sig = np.flatnonzero(zc >= bar)
        recs.append({"atom": int(at), "n_regions": int(len(top)), "ranked_term_ids": order[:200].tolist(),
                     "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": zc[order[:50]].tolist(),
                     "n_sig": int(sig.size), "sig_terms": [str(voc.term[j]) for j in sig[np.argsort(-zc[sig])]]})
        if (i + 1) % 2000 == 0:
            log(f"  atoms {i + 1}/{len(live)}, {(time.time() - t0) / 60:.1f} min")
    pd.DataFrame(recs).to_parquet(os.path.join(OUT, "atom_terms_channel_b.parquet"), index=False)
    np.save(os.path.join(OUT, "atom_term_profile_channel_b.npy"), np.stack([prof[k] for k in rank_a]) if prof else np.zeros((0, len(voc)), np.float16))
    # per pole: top-decile regions of each 8x8 axis (fit sample scores), unweighted
    pole = []
    for variant in ("raw", "centered"):
        fs = os.path.join(AXES_OUT, f"lattice8/{variant}/fit_scores.npy")
        if not os.path.exists(fs):
            continue
        S = np.load(fs, mmap_mode="r")
        for k in range(S.shape[1]):
            for sign, name in ((1, "+"), (-1, "-")):
                v = sign * S[:, k].astype(np.float32)
                top = np.sort(np.argsort(-v)[: a.top_regions])
                z, mean_c = channel_b_condition(Xf[top], np.ones(len(top), np.float32), Tc, mu_img, m_t, s_t, a.device)
                zc = z.cpu().numpy(); order = np.argsort(-zc); sig = np.flatnonzero(zc >= bar)
                pole.append({"variant": variant, "axis": k, "pole": name, "ranked_term_ids": order[:200].tolist(),
                             "ranked_terms": [str(voc.term[j]) for j in order[:50]], "z_top": zc[order[:50]].tolist(),
                             "n_sig": int(sig.size), "sig_terms": [str(voc.term[j]) for j in sig[np.argsort(-zc[sig])]]})
    pd.DataFrame(pole).to_parquet(os.path.join(OUT, "axis_pole_terms_channel_b.parquet"), index=False)
    # per region top-3 hub-corrected terms corpus-wide (z per single region; persisted; resumable per shard)
    if a.regions:
        root = X.pick_root()
        sd = os.path.join(root, "region_top3_terms_c" + SFX); os.makedirs(sd, exist_ok=True)
        link = os.path.join(OUT, "region_top3_terms")
        old_sd = os.path.join(root, "region_top3_terms" + SFX)
        if os.path.isdir(old_sd):                                            # the provisional (uncentered) pass: superseded
            log(f"removing the provisional per-region terms {old_sd}")
            shutil.rmtree(old_sd)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(sd, link)
        vidx = X.load_index()
        stems = sorted(vidx) if not a.max_stems else sorted(vidx)[:a.max_stems]
        for i, st in enumerate(stems):
            outp = os.path.join(sd, st + ".top3.npz")
            if os.path.exists(outp):
                continue
            sh = torch.load(os.path.join(vidx[st], st + X.PATCH_SUFFIX), map_location="cpu", weights_only=False)
            T = X.dequantize_np(sh["q"].numpy(), sh["scale"].numpy()).reshape(-1, 1024)
            idx = np.empty((len(T), 3), np.int16); val = np.empty((len(T), 3), np.float16)
            for s0 in range(0, len(T), 16384):
                xb = _center(T[s0:s0 + 16384], mu_img, a.device)
                zb = (xb @ Tc.T - m_t) / s_t
                v_, i_ = torch.topk(zb, 3, dim=1)
                idx[s0:s0 + 16384] = i_.cpu().numpy(); val[s0:s0 + 16384] = v_.cpu().numpy()
            np.savez(outp, idx=idx, val=val)
            if (i + 1) % 50 == 0:
                log(f"  regions {i + 1}/{len(stems)} shards")
    aud = o_audit(__file__, emitted_terms=[str(voc.term[j]) for v in rank_a.values() for j in v[:50]], vocabulary=list(voc.term))
    json.dump({"n_atoms": len(rank_a), "n_poles": len(pole), "top_regions": a.top_regions, "o_audit": aud,
               "ranking_statistic": "hub-corrected z of the activation-weighted mean CENTERED cosine (per-modality mean "
                                    "removed on both sides) vs the per-term reference over 200k random fit-sample regions; "
                                    "family-wise bar = 95th percentile of the max-|z| null over 100 random region sets "
                                    "(Amendment 2, user 2026-09-06 17:40)",
               "bar": bar, "n_sig_atoms": int(sum(r["n_sig"] > 0 for r in recs)), "n_sig_poles": int(sum(p["n_sig"] > 0 for p in pole)),
               "provisional": False, "config": _primary_cfg(),
               "partial": PARTIAL, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(OUT, "channel_b_meta.json"), "w"), indent=1)
    log(f"channel B DONE: {len(rank_a)} atoms ({sum(r['n_sig'] > 0 for r in recs)} with terms above the bar), "
        f"{len(pole)} poles ({sum(p['n_sig'] > 0 for p in pole)}); Ø audit {aud}")
    return 0


'''
s = s[:i0] + body + s[i1:]

# --- battery gate (c): planted recovery THROUGH the amended core, under a shared hub component -------
old = '''    Rg /= np.linalg.norm(Rg, axis=1, keepdims=True)
    top = (Rg @ T.T).argmax(1)
    res["c_channel_b_top1"] = float((top == which).mean())
    gates["c_channel_b_top1"] = res["c_channel_b_top1"] >= 0.95'''
new = '''    Rg /= np.linalg.norm(Rg, axis=1, keepdims=True)
    top = (Rg @ T.T).argmax(1)
    res["c_channel_b_top1"] = float((top == which).mean())
    gates["c_channel_b_top1"] = res["c_channel_b_top1"] >= 0.95
    # (c2) the amended core: a shared hub direction is added to every term and region (modality gap +
    # hubness); raw cosine then ranks the hub-nearest term first, the centered hub-corrected z must
    # still recover the planted term as top-1 and put it above the family-wise bar.
    import torch as _torch
    dev = "cuda" if _torch.cuda.is_available() else "cpu"
    h = rng.standard_normal(d).astype(np.float32); h /= np.linalg.norm(h)
    lam = rng.uniform(0.0, 3.0, size=(V, 1)).astype(np.float32)        # term-specific hub loading -> hub terms
    Th = T + lam * h; Th /= np.linalg.norm(Th, axis=1, keepdims=True)
    Rh = Rg + 1.5 * h; Rh /= np.linalg.norm(Rh, axis=1, keepdims=True)
    Tt = _torch.from_numpy(Th).to(dev); mu_txt = Tt.mean(0); Tc = Tt - mu_txt; Tc = Tc / Tc.norm(dim=1, keepdim=True)
    mu_img, m_t, s_t, null = channel_b_reference(Rh, Tc, dev, n_ref=2000, n_perm=50, n_cond=20, seed=SEED)
    bar = float(np.quantile(null, 0.95))
    hits = above = 0; n_cond = 40
    for j in range(n_cond):
        t_ = int(which[j]); sel = np.flatnonzero(which == t_)
        if sel.size < 1:
            continue
        z, _ = channel_b_condition(Rh[sel], np.ones(sel.size, np.float32), Tc, mu_img, m_t, s_t, dev)
        zc = z.cpu().numpy(); hits += int(zc.argmax() == t_); above += int(zc[t_] >= bar)
    raw_top1 = float(((Rh @ Th.T).argmax(1) == which).mean())
    res["c2_channel_b_hub"] = {"raw_cosine_top1_under_hub": raw_top1, "centered_z_top1": hits / n_cond,
                               "planted_above_bar": above / n_cond, "bar": bar}
    gates["c2_centered_top1"] = hits / n_cond >= 0.95
    gates["c2_hub_matters"] = raw_top1 < hits / n_cond                     # the raw ranking is hub-dominated
    gates["c2_planted_above_bar"] = above / n_cond >= 0.9'''
assert s.count(old) == 1; s = s.replace(old, new, 1)
open(P, "w").write(s)
print("patched", P)
