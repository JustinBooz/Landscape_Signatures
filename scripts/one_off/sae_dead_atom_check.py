#!/usr/bin/env python
"""sae_dead_atom_check — why do the AIM and V-JEPA2 scene dictionaries use so few of their atoms? (CPU, descriptive)

User 2026-09-21 ~19:58: "yes" to "run the CPU check on the dead atoms". Converged scene dictionaries (m 32768 / k 64,
seed 0) keep ~27,700 live atoms on 7B and ~26,700 on ViT-L but ~2,250 on V-JEPA2 and ~1,070 on AIM (held-out eval),
with the AuxK dead-atom loss active in all four. The August reading (`v2/design_sae_crossmodel.md` §8c) was
"representational compressibility, not a training pathology"; it was never measured directly. This check measures it.
It characterises; it does not gate.

Per backbone, on N rows drawn uniformly (fixed seed) from the SAME 5-km spatial-block held-out split the seed-0 fit was
evaluated on (sae_fitpath.train_selector + spatial_split(seed=0)), L2-normed rows exactly as the fit reads them:
  inputs    mean-direction share ||mu||^2 (rows are unit norm, so this is the share of energy in the common direction);
            the centred covariance spectrum: participation ratio PR = (sum l)^2 / sum l^2, and the number of principal
            directions holding 50 / 80 / 90 / 95 / 99 % of the centred variance; the linear (PCA) reconstruction error
            with r = 64, 256, 1024, r = the live-atom count, as a fraction of centred variance (in-sample);
  dictionary  the seed-0 checkpoint (COOLED where it exists; AIM is read at its current epoch), encoded exactly as the
            fit's eval does (ReLU pre-acts, exact top-64 per row): error on these rows (fraction of centred variance);
            live atoms (fires >= 1 and >= 10 times in N rows); firing-frequency quantiles among live atoms;
  residual  x - x_hat: its PR, and the share of residual variance in its top 64 / 256 principal directions against the
            isotropic share (64 / d, 256 / d). Concentration near 1 = the residual looks like unstructured noise;
            many times above 1 = structure is left that more atoms could have captured;
  dead atoms  (never in any row's top 64 here) how far each came from firing: max over rows of (its pre-activation minus
            that row's 64th-largest), reported as quantiles relative to the median 64th-largest value; the share that is
            ReLU-dead (pre-activation <= 0 on every row); and the largest cosine of each dead decoder direction to any
            live decoder direction (dead atoms that duplicate live ones vs. atoms pointing elsewhere).
Readings (stated in advance, descriptive): compressibility predicts a concentrated input spectrum and a near-isotropic
residual (nothing structured left for the dead atoms); a training pathology predicts a structured residual left
unexplained while tens of thousands of atoms sit dead. 7B and ViT-L are the controls with healthy vocabularies.

Outputs: graph_pipeline/outputs_v2_7b/interrogation/sae_dead_atom_check.json (all numbers) and
v2/review_2026-09-21/dead_atom_check.md. Usage (repo root): python scripts/one_off/sae_dead_atom_check.py [--n 100000]
[--variants 7b_v2,vitl_v2,aim_v2,vjepa2_v2] | --selftest
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
TAGS = {"7b_v2": "native4096conv", "aim_v2": "native4096conv", "vjepa2_v2": "native1664conv", "vitl_v2": "native1024conv"}
OUT_JSON = os.path.join(REPO, "graph_pipeline/outputs_v2_7b/interrogation/sae_dead_atom_check.json")
OUT_MD = os.path.join(REPO, "v2/review_2026-09-21/dead_atom_check.md")
K = 64
QS = (0.5, 0.8, 0.9, 0.95, 0.99)


def log(m):
    print(f"[dead-atom {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def spectrum_stats(lam: np.ndarray, d: int) -> dict:
    lam = np.clip(np.sort(lam)[::-1], 0, None); tot = lam.sum(); cs = np.cumsum(lam) / tot
    return {"pr": float(tot ** 2 / (lam ** 2).sum()),
            "n_dirs_for": {str(q): int(np.searchsorted(cs, q) + 1) for q in QS},
            "top64_share": float(cs[min(63, d - 1)]), "top256_share": float(cs[min(255, d - 1)]),
            "top64_vs_isotropic": float(cs[min(63, d - 1)] / min(1.0, 64 / d)),
            "top256_vs_isotropic": float(cs[min(255, d - 1)] / min(1.0, 256 / d)),
            "pca_err_at": lambda r: float(1 - cs[min(r, d) - 1])}


def cov_eig(X: np.ndarray, mu: np.ndarray, bs: int = 16384) -> np.ndarray:
    d = X.shape[1]; C = np.zeros((d, d), np.float64)
    for s in range(0, len(X), bs):
        B = (X[s:s + bs] - mu).astype(np.float64); C += B.T @ B
    return np.linalg.eigvalsh(C / len(X))


def check(variant: str, n: int, seed: int = 0) -> dict:
    import torch
    from interrogation import io as iio, sae_fitpath as FP, sae as S
    t0 = time.time(); tag = TAGS[variant]; d_out = os.path.join(iio.out_dir(variant), "interrogation")
    stem = os.path.join(d_out, f"sae_{tag}_m32768_k64")
    ck = torch.load(stem + "_ckpt.pt", map_location="cpu", weights_only=False)
    cooled = open(stem + "_COOLED").read().strip() if os.path.exists(stem + "_COOLED") else None
    p = {kk: ck["params"][kk].float() for kk in ("W_enc", "b_enc", "W_dec", "b_dec")}; p["_meta"] = {"k": K}
    m, d = p["W_dec"].shape
    mask, _ = FP.train_selector(variant)
    _, eval_idx = FP.spatial_split(variant, mask, seed=0)
    idx = np.sort(np.random.default_rng(seed).choice(eval_idx, size=min(n, len(eval_idx)), replace=False))
    X = iio.load_rows(variant, idx)                                   # float32, L2-normed as the fit reads them
    mu = X.mean(0); mean_share = float(mu @ mu)
    log(f"{variant}: {len(idx):,} held-out rows of {len(eval_idx):,}, d {d}, ckpt epoch {ck['epoch']} (COOLED {cooled})")
    ss_in = spectrum_stats(cov_eig(X, mu), d); tot_c = float(((X - mu) ** 2).sum())
    counts = torch.zeros(m, dtype=torch.int64); err = 0.0
    R = np.empty_like(X); kth_all = []
    maxmargin = torch.full((m,), -float("inf")); maxpre = torch.zeros(m)
    bs = 2048
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.from_numpy(X[s:s + bs])
            pre = torch.relu((xb - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
            vals, ii = torch.topk(pre, K, dim=1)
            z = torch.zeros_like(pre); z.scatter_(1, ii, vals)
            xh = z @ p["W_dec"] + p["b_dec"]
            r = (xb - xh); R[s:s + bs] = r.numpy(); err += float((r ** 2).sum())
            counts += torch.bincount(ii[vals > 0].flatten(), minlength=m)
            kth = vals[:, -1:]; kth_all.append(kth.squeeze(1).numpy())
            maxmargin = torch.maximum(maxmargin, (pre - kth).max(0).values)
            maxpre = torch.maximum(maxpre, pre.max(0).values)
    kth_all = np.concatenate(kth_all); kth_med = float(np.median(kth_all))
    c = counts.numpy(); live1 = c >= 1; live10 = c >= 10; n_live = int(live1.sum())
    freq = c[live1] / len(X)
    rmu = R.mean(0); ss_res = spectrum_stats(cov_eig(R, rmu), d)
    dead = ~live1; pd_ = maxpre.numpy()[dead]; relu_dead = float((pd_ <= 0).mean()) if dead.any() else 0.0
    mm = maxmargin.numpy()[dead][pd_ > 0]                            # margin only for dead atoms that ever pre-activate
    Wd = p["W_dec"] / p["W_dec"].norm(dim=1, keepdim=True).clamp_min(1e-8)
    if dead.any() and live1.any():
        Wl = Wd[torch.from_numpy(live1)]; Wdead = Wd[torch.from_numpy(dead)]; best = []
        for s in range(0, len(Wdead), 4096):
            best.append((Wdead[s:s + 4096] @ Wl.T).max(1).values.numpy())
        best = np.concatenate(best)
    else:
        best = np.array([])
    q = lambda a, qs=(0.05, 0.25, 0.5, 0.75, 0.95): {str(x): float(np.quantile(a, x)) for x in qs} if len(a) else {}
    out = {"variant": variant, "tag": tag, "d": d, "m": m, "ckpt_epoch": int(ck["epoch"]), "cooled_epoch": cooled,
           "n_rows": int(len(idx)), "n_eval_pool": int(len(eval_idx)), "row_seed": seed,
           "inputs": {"mean_direction_share": mean_share, "pr": ss_in["pr"], "n_dirs_for": ss_in["n_dirs_for"],
                      "pca_err_at": {str(r): ss_in["pca_err_at"](r) for r in (64, 256, 1024, max(n_live, 1))}},
           "dictionary": {"err_frac_centred": err / tot_c, "live_ge1": n_live, "live_ge10": int(live10.sum()),
                          "dead": int(dead.sum()), "live_firing_freq_q": q(freq, (0.05, 0.5, 0.95, 0.99)),
                          "median_kth_preact": kth_med},
           "residual": {"pr": ss_res["pr"], "n_dirs_for": ss_res["n_dirs_for"],
                        "top64_share": ss_res["top64_share"], "top64_vs_isotropic": ss_res["top64_vs_isotropic"],
                        "top256_share": ss_res["top256_share"], "top256_vs_isotropic": ss_res["top256_vs_isotropic"]},
           "dead_atoms": {"relu_dead_share": relu_dead,
                          "n_dead_preactivating": int(len(mm)), "max_margin_over_median_kth_q": q(mm / max(kth_med, 1e-12)),
                          "max_cos_to_live_decoder_q": q(best),
                          "share_duplicating_live_cos_ge_0.9": float((best >= 0.9).mean()) if len(best) else None},
           "wall_s": round(time.time() - t0, 1)}
    log(f"{variant}: live {n_live:,} / dead {int(dead.sum()):,}; err {out['dictionary']['err_frac_centred']:.4f}; "
        f"input PR {ss_in['pr']:.1f}, 95% in {ss_in['n_dirs_for']['0.95']} dirs; residual top-64 x{ss_res['top64_vs_isotropic']:.2f} "
        f"of isotropic ({out['wall_s']} s)")
    return out


def selftest():
    rng = np.random.default_rng(0); d = 256
    iso = rng.standard_normal((20000, d)); s = spectrum_stats(cov_eig(iso, iso.mean(0)), d)
    assert 0.8 * d < s["pr"] <= d and 0.8 < s["top64_vs_isotropic"] < 1.3, s["pr"]
    low = rng.standard_normal((20000, 8)) @ rng.standard_normal((8, d)) + 0.01 * rng.standard_normal((20000, d))
    s2 = spectrum_stats(cov_eig(low, low.mean(0)), d)
    assert s2["pr"] < 8.5 and s2["n_dirs_for"]["0.95"] <= 8 and s2["top64_vs_isotropic"] > 3, (s2["pr"], s2["n_dirs_for"])
    print("selftest PASS: isotropic PR %.1f (d %d), rank-8 PR %.2f, 95%% in %d dirs" % (s["pr"], d, s2["pr"], s2["n_dirs_for"]["0.95"]))


def report(res: list[dict]) -> str:
    L = ["# Dead-atom check — converged scene dictionaries (seed 0), 2026-09-21", "",
         "Descriptive (user 2026-09-21 ~19:58: \"yes\" to the CPU check). Script `scripts/one_off/sae_dead_atom_check.py`; "
         "numbers `graph_pipeline/outputs_v2_7b/interrogation/sae_dead_atom_check.json`. Rows: a uniform sample of the "
         "5-km spatial-block held-out split each fit was evaluated on. Errors are fractions of the centred variance.", "",
         "| | " + " | ".join(r["variant"] for r in res) + " |", "|---|" + "---|" * len(res)]
    row = lambda name, f: L.append(f"| {name} | " + " | ".join(f(r) for r in res) + " |")
    row("embedding width d", lambda r: f"{r['d']:,}")
    row("checkpoint epoch (cooled?)", lambda r: f"{r['ckpt_epoch']} ({'yes' if r['cooled_epoch'] else 'no, still fitting'})")
    row("rows", lambda r: f"{r['n_rows']:,}")
    row("share of energy in the common direction", lambda r: f"{r['inputs']['mean_direction_share']:.3f}")
    row("input participation ratio", lambda r: f"{r['inputs']['pr']:.1f}")
    for qq in ("0.9", "0.95", "0.99"):
        row(f"directions holding {float(qq):.0%} of the variance", lambda r, qq=qq: f"{r['inputs']['n_dirs_for'][qq]:,}")
    row("PCA error at 64 / 256 / 1024 directions", lambda r: " / ".join(f"{r['inputs']['pca_err_at'][k]:.3f}" for k in ("64", "256", "1024")))
    row("live atoms (>= 1 fire / >= 10)", lambda r: f"{r['dictionary']['live_ge1']:,} / {r['dictionary']['live_ge10']:,}")
    row("PCA error at as many directions as live atoms", lambda r: f"{r['inputs']['pca_err_at'][str(max(r['dictionary']['live_ge1'], 1))]:.3f}")
    row("dictionary error (k 64)", lambda r: f"{r['dictionary']['err_frac_centred']:.4f}")
    row("residual participation ratio", lambda r: f"{r['residual']['pr']:.1f}")
    row("residual: top-64 directions vs isotropic share", lambda r: f"{r['residual']['top64_vs_isotropic']:.2f}x")
    row("residual: top-256 directions vs isotropic share", lambda r: f"{r['residual']['top256_vs_isotropic']:.2f}x")
    row("dead atoms that never pre-activate (ReLU-dead)", lambda r: f"{r['dead_atoms']['relu_dead_share']:.1%}")
    row("dead atoms that pre-activate: best margin to firing, median (x median 64th pre-act)", lambda r: f"{r['dead_atoms']['max_margin_over_median_kth_q'].get('0.5', float('nan')):.2f}")
    row("dead atoms: median cosine to nearest live atom", lambda r: f"{r['dead_atoms']['max_cos_to_live_decoder_q'].get('0.5', float('nan')):.2f}")
    row("dead atoms duplicating a live atom (cos >= 0.9)", lambda r: "n/a" if r['dead_atoms']['share_duplicating_live_cos_ge_0.9'] is None else f"{r['dead_atoms']['share_duplicating_live_cos_ge_0.9']:.1%}")
    L += ["", "Readings stated in advance: compressibility predicts a concentrated input spectrum and a residual close to "
          "isotropic (top-64 near 1x); a training pathology predicts a structured residual (top-64 many times isotropic) "
          "left unexplained while most atoms sit dead. 7B and ViT-L are the controls."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--variants", default="7b_v2,vitl_v2,aim_v2,vjepa2_v2"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest()
    if a.selftest:
        sys.exit(0)
    import torch; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    res = [check(v, a.n) for v in a.variants.split(",")]
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump({"when": time.strftime("%F %H:%M"), "n": a.n, "results": res}, open(OUT_JSON, "w"), indent=1)
    open(OUT_MD, "w").write(report(res))
    log(f"wrote {OUT_JSON} and {OUT_MD}")
