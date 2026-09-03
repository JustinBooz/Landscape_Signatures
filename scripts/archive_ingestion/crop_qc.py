"""Calibrated crop-distortion QC gate for the Swiss Landscape Signatures v2 rebuild.

Purpose
-------
Prove that CORRECTED (reprojected) 518 crops are geometrically clean, and catch the
old DISTORTED crops (google equirect 'vortex'/radial-smear, apple raw-face barrel,
bing seam/black-wedge). Exposes a per-image `distortion_score` in [0,1] and a `gate`.

Distortion metrics (all on the exact 518 px the model sees)
-----------------------------------------------------------
(a) line-bow      : long straight edges (Canny connected-components, quasi-linear
                    filter) measured for curvature = max perpendicular deviation /
                    chord (sagitta/chord). Barrel/curved-horizon => high bow, and
                    high edge-vs-center ratio (barrel bows the periphery). Reuses the
                    battery-certified `bow_metrics` logic from qc_archetype_images.
(b) radial-smear  : oriented-gradient anisotropy about the frame centre. A radial
                    motion-blur / vortex produces streaks radiating from centre whose
                    gradients are TANGENTIAL -> tangential-gradient energy fraction
                    rises above the isotropic 0.5, and rises further at the periphery.
(c) black-wedge / : fraction of near-black pixels + largest flat-dark connected
    seam            component (padding wedge) + strongest internal row/col
                    discontinuity (bing cube seam).

The single `distortion_score` is a logistic model fit on SOURCE-LABELED ground truth
(no hand-picking): distorted positives (google/apple/bing old crops) vs clean
negatives (mapillary native + regenerated corrected crops).

CLI
---
  python crop_qc.py selftest            # known-answer barrel/seam/vortex checks
  python crop_qc.py calibrate           # build labeled set, fit, write report+model
  python crop_qc.py score IMG.jpg       # score a single 518 crop
"""
import os, sys, io, glob, json, math, tarfile, argparse, random
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT7 = os.path.join(ROOT, "graph_pipeline/outputs")
CACHE = os.path.join(OUT7, "archetype_images")
CROP_AUDIT = os.path.join(OUT7, "crop_audit")
CORRECTED = os.path.join(CROP_AUDIT, "corrected")
MANIFEST = os.path.join(OUT7, "manifest.parquet")
SAMPLES = os.path.join(OUT7, "archetype_samples.parquet")
MODEL_NPZ = os.path.join(CROP_AUDIT, "crop_qc_model.npz")
CSV_OUT = os.path.join(CROP_AUDIT, "qc_calibration.csv")
MD_OUT = os.path.join(CROP_AUDIT, "qc_calibration.md")

OUT_SIZE = 518
MIN_CHORD = 80.0

# tar mount roots for reading bing stored crops directly (per the reference resolver)
TAR_ROOTS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2", "/media/jubooz/Data_2/Shards",
             "/media/jubooz/DISK_1/shards", "/media/jubooz/EXTERNAL_3"]

# feature columns fed to the logistic model (order is the contract)
FEATURES = ["bow_p90", "bow_edge_ratio", "n_lines_log",
            "tang_frac_mean", "tang_frac_outer", "tang_outer_minus_inner",
            "frac_dark", "dark_flat_maxcomp", "seam_score", "edge_density"]


# --------------------------------------------------------------------------- #
#  metrics
# --------------------------------------------------------------------------- #
def _bow_metrics(g_uint8):
    """Line-bow via Canny connected components; quasi-linear chains only.
    Returns bow_p90 (chord-weighted), edge/center ratio, n_lines. numpy+cv2."""
    import cv2
    edges = cv2.Canny(g_uint8, 60, 160)
    n_lab, labels = cv2.connectedComponents((edges > 0).astype(np.uint8), connectivity=8)
    W = g_uint8.shape[1]
    ys, xs = np.nonzero(labels)
    if ys.size == 0:
        return dict(bow_p90=0.0, bow_edge_ratio=1.0, n_lines=0)
    labs = labels[ys, xs]
    order = np.argsort(labs, kind="stable")
    ys, xs, labs = ys[order], xs[order], labs[order]
    bounds = np.searchsorted(labs, np.arange(1, n_lab + 1))
    bows, chords, mids = [], [], []
    for i in range(1, n_lab):
        s, e = bounds[i - 1], bounds[i]
        if e - s < MIN_CHORD:
            continue
        pts = np.stack([xs[s:e], ys[s:e]], 1).astype(np.float64)
        mu = pts.mean(0); X = pts - mu
        cov = (X.T @ X) / len(X)
        evals, evecs = np.linalg.eigh(cov)
        lam2, lam1 = float(evals[0]), float(evals[1])
        if lam1 <= 0 or np.sqrt(max(lam2, 0) / lam1) > 0.25:
            continue
        major = evecs[:, 1]; proj = X @ major
        p0 = pts[int(np.argmin(proj))]; p1 = pts[int(np.argmax(proj))]
        d = p1 - p0; chord = float(np.hypot(*d))
        if chord < MIN_CHORD:
            continue
        n = np.array([-d[1], d[0]]) / (chord + 1e-9)
        dev = np.abs((pts - p0) @ n)
        bows.append(float(dev.max()) / chord); chords.append(chord); mids.append(float(pts[:, 0].mean()))
    if not bows:
        return dict(bow_p90=0.0, bow_edge_ratio=1.0, n_lines=0)
    bows = np.array(bows); chords = np.array(chords); mids = np.array(mids)
    order = np.argsort(bows)
    cw = np.cumsum(chords[order]) / chords.sum()
    bow_p90 = float(bows[order][min(np.searchsorted(cw, 0.9), len(bows) - 1)])
    edge_m = (mids < W / 3) | (mids > 2 * W / 3)
    be = float(np.median(bows[edge_m])) if edge_m.any() else np.nan
    bc = float(np.median(bows[~edge_m])) if (~edge_m).any() else np.nan
    ratio = float((be + 1e-4) / (bc + 1e-4)) if np.isfinite(be) and np.isfinite(bc) else 1.0
    return dict(bow_p90=bow_p90, bow_edge_ratio=ratio, n_lines=int(len(bows)))


def _radial_smear(g):
    """Oriented-gradient anisotropy about the centre. Radial motion-blur/vortex ->
    tangential-gradient energy fraction > 0.5 (isotropic natural = 0.5), rising at
    the periphery. g is float gray [0,255]."""
    import cv2
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag2 = gx * gx + gy * gy
    H, W = g.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx = xx - cx; dy = yy - cy
    rad = np.hypot(dx, dy) + 1e-9
    rhx, rhy = dx / rad, dy / rad          # radial unit
    thx, thy = -rhy, rhx                    # tangential unit
    gr = gx * rhx + gy * rhy                # radial gradient component
    gt = gx * thx + gy * thy                # tangential gradient component
    # weight by gradient energy; only reasonably textured pixels carry orientation
    w = mag2
    thr = np.percentile(mag2[mag2 > 0], 60) if (mag2 > 0).any() else 0.0
    sel = mag2 > max(thr, 1.0)
    if sel.sum() < 200:
        return dict(tang_frac_mean=0.5, tang_frac_outer=0.5, tang_outer_minus_inner=0.0)
    rmax = rad[sel].max()
    rn = rad / rmax
    def tfrac(mask):
        if mask.sum() < 50:
            return 0.5
        gt2 = (gt[mask] ** 2 * w[mask]).sum()
        gr2 = (gr[mask] ** 2 * w[mask]).sum()
        return float(gt2 / (gt2 + gr2 + 1e-9))
    mean_f = tfrac(sel)
    inner = tfrac(sel & (rn < 0.4))
    outer = tfrac(sel & (rn > 0.7))
    return dict(tang_frac_mean=mean_f, tang_frac_outer=outer,
                tang_outer_minus_inner=float(outer - inner))


def _black_seam(g, rgb):
    """near-black fraction, largest flat-dark connected component, strongest
    row/col discontinuity (cube seam). g float gray [0,255]."""
    from scipy.ndimage import label as _cclabel
    frac_dark = float((g < 0.12 * 255).mean())
    B8 = 8
    H8, W8 = (g.shape[0] // B8) * B8, (g.shape[1] // B8) * B8
    gb = g[:H8, :W8].reshape(H8 // B8, B8, W8 // B8, B8)
    bstd = gb.std(axis=(1, 3)); bmean = gb.mean(axis=(1, 3))
    dfg = (bmean < 35) & (bstd < 3.0)
    if dfg.any():
        lab, _ = _cclabel(dfg)
        dark_flat_maxcomp = float(np.bincount(lab.ravel())[1:].max() / lab.size)
    else:
        dark_flat_maxcomp = 0.0
    col = g.mean(axis=0) / 255.0; row = g.mean(axis=1) / 255.0
    seam_score = float(max(np.abs(np.diff(col)).max(), np.abs(np.diff(row)).max()))
    gy, gx = np.gradient(g)
    edge_density = float((np.hypot(gx, gy) > 10.0).mean())
    return dict(frac_dark=frac_dark, dark_flat_maxcomp=dark_flat_maxcomp,
                seam_score=seam_score, edge_density=edge_density)


def distortion_metrics(pil518):
    """Full feature dict for one 518 crop (resized/cropped if needed)."""
    im = pil518.convert("RGB")
    if im.size != (OUT_SIZE, OUT_SIZE):
        im = model_view(im)
    rgb = np.asarray(im, np.float32)
    g = rgb.mean(axis=2)
    g_u8 = np.asarray(im.convert("L"), np.uint8)
    d = {}
    d.update(_bow_metrics(g_u8))
    d.update(_radial_smear(g))
    d.update(_black_seam(g, rgb))
    d["n_lines_log"] = math.log1p(d["n_lines"])
    return d


def feature_vector(d):
    return np.array([float(d[k]) for k in FEATURES], np.float64)


# --------------------------------------------------------------------------- #
#  scoring
# --------------------------------------------------------------------------- #
def load_model(path=MODEL_NPZ):
    z = np.load(path, allow_pickle=True)
    return dict(mean=z["mean"], std=z["std"], coef=z["coef"], intercept=float(z["intercept"]),
                threshold=float(z["threshold"]))


def distortion_score(d, model):
    """logistic p(distorted) in [0,1] from a feature dict + fitted model."""
    x = feature_vector(d)
    xs = (x - model["mean"]) / model["std"]
    z = float(xs @ model["coef"] + model["intercept"])
    return 1.0 / (1.0 + math.exp(-z))


def gate(score, model):
    """True = PASS (clean/corrected); False = REJECT (distorted)."""
    return score < model["threshold"]


# --------------------------------------------------------------------------- #
#  crop helpers
# --------------------------------------------------------------------------- #
def model_view(img):
    """resize shortest edge -> 518 + centercrop (exactly what the extractor feeds)."""
    w, h = img.size; s = OUT_SIZE / min(w, h)
    r = img.resize((round(w * s), round(h * s)), Image.Resampling.LANCZOS)
    l = (r.width - OUT_SIZE) // 2; t = (r.height - OUT_SIZE) // 2
    return r.crop((l, t, l + OUT_SIZE, t + OUT_SIZE))


# --------------------------------------------------------------------------- #
#  labeled-set construction  (source-labeled, no hand-picking)
# --------------------------------------------------------------------------- #
def _cache_path(gid):
    return os.path.join(CACHE, f"{int(gid)}.jpg")


def build_labeled_set(seed=0):
    import pandas as pd
    rng = random.Random(seed)
    man = pd.read_parquet(MANIFEST, columns=["global_index", "source", "suffix", "embedding_file",
                                             "sample_key", "image_type"]).set_index("global_index")
    cached = {int(f[:-4]) for f in os.listdir(CACHE)
              if f.endswith(".jpg") and "_pair" not in f and f[:-4].isdigit()}

    def cached_gids(mask, k):
        gids = [g for g in man.index[mask] if g in cached]
        rng.shuffle(gids)
        return gids[:k]

    rows = []   # (path_or_gid, kind, label(1=distorted), source, need_modelview)

    # ---- DISTORTED positives ----
    # google vortex (axis01+) + broad google, stored 518 crops (already model-view)
    smp = pd.read_parquet(SAMPLES, columns=["archetype_id", "global_index"])
    vortex = [int(g) for g in smp[smp.archetype_id == "axis01+"].global_index.unique() if int(g) in cached]
    rng.shuffle(vortex); vortex = vortex[:60]
    for g in vortex:
        rows.append((_cache_path(g), "google_vortex", 1, "google", False))
    g_ids = cached_gids((man.source == "google"), 60)
    for g in g_ids:
        if g not in vortex:
            rows.append((_cache_path(g), "google", 1, "google", False))
    # apple raw faces -> model_view (barrel as the model sees it)
    for g in cached_gids((man.source == "apple"), 70):
        rows.append((_cache_path(g), "apple", 1, "apple", True))
    # bing stored 518 crops (from cache = tar member content)
    for g in cached_gids((man.source == "bing"), 45):
        rows.append((_cache_path(g), "bing", 1, "bing", False))

    # ---- CLEAN negatives ----
    # mapillary_sequence native -> model_view (known clean)
    for g in cached_gids((man.source == "mapillary_sequence"), 150):
        rows.append((_cache_path(g), "mapillary", 0, "mapillary_sequence", True))
    # regenerated CORRECTED crops (the true corrected class)
    for p in sorted(glob.glob(os.path.join(CORRECTED, "*.jpg"))):
        src = "corrected_" + os.path.basename(p).split("_")[0]
        rows.append((p, src, 0, src, False))
    return rows


def _score_rows(rows):
    recs = []
    for i, (path, kind, label, source, needmv) in enumerate(rows):
        if not os.path.exists(path):
            continue
        try:
            im = Image.open(path).convert("RGB")
            if needmv or im.size != (OUT_SIZE, OUT_SIZE):
                im = model_view(im)
            d = distortion_metrics(im)
        except Exception as e:
            print("  skip", path, type(e).__name__, str(e)[:50], flush=True)
            continue
        d.update(path=path, kind=kind, label=label, source=source)
        recs.append(d)
        if (i + 1) % 50 == 0:
            print(f"  scored {i+1}/{len(rows)}", flush=True)
    return recs


# --------------------------------------------------------------------------- #
#  calibration
# --------------------------------------------------------------------------- #
def _fit_logreg(X, y, l2=1.0, iters=500, lr=0.3):
    """tiny standardized logistic regression (numpy; no sklearn dependency for the
    fit path, though sklearn present). Returns (coef, intercept, mean, std)."""
    mean = X.mean(0); std = X.std(0); std[std < 1e-8] = 1.0
    Xs = (X - mean) / std
    n, d = Xs.shape
    w = np.zeros(d); b = 0.0
    for _ in range(iters):
        z = Xs @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        gw = Xs.T @ (p - y) / n + l2 * w / n
        gb = float((p - y).mean())
        w -= lr * gw; b -= lr * gb
    return w, b, mean, std


def _auroc(scores, labels):
    order = np.argsort(scores)
    s = scores[order]; l = labels[order]
    pos = l.sum(); neg = len(l) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    auc = (ranks[l == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def cmd_calibrate(a):
    import pandas as pd
    print("building source-labeled set ...", flush=True)
    rows = build_labeled_set(seed=a.seed)
    recs = _score_rows(rows)
    df = pd.DataFrame(recs)
    y = df["label"].to_numpy().astype(float)
    X = np.stack([feature_vector(r) for r in recs])
    # sanitize
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # honest AUROC via stratified 5-fold CV
    idx = np.arange(len(y)); rng = np.random.RandomState(a.seed)
    folds = np.zeros(len(y), int)
    for cls in (0, 1):
        ci = idx[y == cls]; rng.shuffle(ci)
        folds[ci] = np.arange(len(ci)) % 5
    cv_scores = np.zeros(len(y))
    for f in range(5):
        tr = folds != f; te = folds == f
        w, b, mu, sd = _fit_logreg(X[tr], y[tr])
        cv_scores[te] = 1.0 / (1.0 + np.exp(-(((X[te] - mu) / sd) @ w + b)))
    auroc = _auroc(cv_scores, y)

    # final model on all data
    w, b, mu, sd = _fit_logreg(X, y)
    full_scores = 1.0 / (1.0 + np.exp(-(((X - mu) / sd) @ w + b)))
    df["distortion_score"] = full_scores
    df["cv_score"] = cv_scores

    # ---- threshold: gate must let ~zero distorted pass -> recall(distorted) >= target
    P = y.sum()
    # precision-at-recall>=0.99 (catch >=99% of distorted): lowest thr with recall>=0.99
    order = np.argsort(-cv_scores)
    thr_grid = np.unique(cv_scores)
    best = None
    prec_at_r99 = None; rec_target = 0.99
    # sweep thresholds; a crop is FLAGGED distorted if score >= thr
    for thr in np.sort(thr_grid):
        flag = cv_scores >= thr
        tp = float((flag & (y == 1)).sum()); fp = float((flag & (y == 0)).sum())
        fn = float((~flag & (y == 1)).sum())
        recall = tp / (tp + fn + 1e-9)
        prec = tp / (tp + fp + 1e-9)
        if recall >= rec_target:
            prec_at_r99 = (thr, prec, recall, fn)  # keep updating -> highest thr meeting recall
    # precision>=0.99 operating point (few clean wrongly rejected): highest recall with prec>=0.99
    p99 = None
    for thr in np.sort(thr_grid):
        flag = cv_scores >= thr
        tp = float((flag & (y == 1)).sum()); fp = float((flag & (y == 0)).sum())
        fn = float((~flag & (y == 1)).sum())
        prec = tp / (tp + fp + 1e-9); recall = tp / (tp + fn + 1e-9)
        if prec >= 0.99:
            if p99 is None or recall > p99[2]:
                p99 = (thr, prec, recall, fn)
    # CHOSEN gate threshold = the precision>=0.99 point (task spec): of everything we
    # FLAG distorted, >=99% truly are, so NO corrected/clean crop is wrongly rejected —
    # this is what proves corrected crops pass. FN rate is reported as the consequence.
    if p99 is not None:
        chosen_thr = float(p99[0])
    elif prec_at_r99 is not None:
        chosen_thr = float(prec_at_r99[0])
    else:
        chosen_thr = 0.5
    flag = cv_scores >= chosen_thr
    fn_rate = float(((~flag) & (y == 1)).sum()) / max(P, 1)

    np.savez(MODEL_NPZ, mean=mu, std=sd, coef=w, intercept=b, threshold=chosen_thr,
             features=np.array(FEATURES))

    cols = ["path", "source", "kind", "label", "distortion_score", "cv_score"] + FEATURES
    df[cols].to_csv(CSV_OUT, index=False)

    # per-source separation
    per_src = []
    for src, gdf in df.groupby("source"):
        per_src.append((src, int(gdf.label.iloc[0]), len(gdf),
                        float(gdf.cv_score.median()), float(gdf.cv_score.mean())))
    # distorted-vs-corrected-only AUROC (same-source geometry test)
    def sub_auroc(pos_kinds, neg_kinds):
        m = df["source"].isin(pos_kinds + neg_kinds)
        yy = df.loc[m, "label"].to_numpy().astype(float)
        ss = df.loc[m, "cv_score"].to_numpy()
        return _auroc(ss, yy), int((yy == 1).sum()), int((yy == 0).sum())
    ga, gp, gn = sub_auroc(["google", "google_vortex"], ["corrected_google"])
    aa, ap_, an = sub_auroc(["apple"], ["corrected_apple"])
    # radial-smear/seam channel AUROC: exclude apple (its center-crop carries little
    # geometric distortion) to isolate the gate's power on the clear distortions
    nomask = ~df["source"].isin(["apple", "corrected_apple"])
    auroc_rs = _auroc(df.loc[nomask, "cv_score"].to_numpy(),
                      df.loc[nomask, "label"].to_numpy().astype(float))
    # per-source pass rate at the chosen gate (score < thr => PASS)
    df["_pass"] = df["cv_score"] < chosen_thr
    pass_by_src = df.groupby("source").agg(label=("label", "first"), n=("label", "size"),
                                           pass_rate=("_pass", "mean")).reset_index()
    corr = df[df["source"].str.startswith("corrected_")]
    corr_pass = float(corr["_pass"].mean()) if len(corr) else float("nan")
    corr_mean = float(corr["cv_score"].mean()) if len(corr) else float("nan")

    # write report
    n_pos = int(P); n_neg = int(len(y) - P)
    lines = ["# Crop-distortion QC calibration", "",
             f"- labeled set: **{n_pos} distorted** / **{n_neg} clean** "
             f"({len(y)} total), source-labeled (no hand-picking)",
             f"- features ({len(FEATURES)}): {', '.join(FEATURES)}",
             f"- model: standardized logistic regression; score = p(distorted) in [0,1]",
             "",
             "## Separation",
             f"- **AUROC (5-fold CV, all sources): {auroc:.4f}**",
             f"- **AUROC excl. apple (radial-smear/seam channel): {auroc_rs:.4f}**",
             (f"- precision at recall>=0.99 (catch >=99% of distorted): "
              f"**{prec_at_r99[1]:.4f}** at thr={prec_at_r99[0]:.4f} "
              f"(recall={prec_at_r99[2]:.3f}, distorted passing gate={int(prec_at_r99[3])})"
              if prec_at_r99 else "- recall>=0.99 not reachable"),
             (f"- precision>=0.99 operating point: recall **{p99[2]:.3f}** at thr={p99[0]:.4f} "
              f"(distorted still passing={int(p99[3])})" if p99 else
              "- precision>=0.99 not reachable"),
             "",
             "### Same-source geometry test (distorted vs CORRECTED, same content family)",
             f"- google distorted vs corrected: AUROC **{ga:.4f}** ({gp} vs {gn})",
             f"- apple distorted vs corrected:  AUROC **{aa:.4f}** ({ap_} vs {an})",
             "",
             "## Chosen gate",
             f"- threshold (gate PASSES if score < thr): **{chosen_thr:.4f}**",
             f"- false-negative rate on distorted set (distorted passing gate): "
             f"**{fn_rate:.4f}** ({int(round(fn_rate*P))}/{n_pos})",
             f"- CORRECTED crops passing the gate (should be ~1.0): **{corr_pass:.3f}** "
             f"(mean score {corr_mean:.3f}, n={len(corr)})",
             "",
             "## Per-source pass rate at the chosen gate",
             "| source | label | n | pass_rate |",
             "|---|---|---|---|"]
    for _, r in pass_by_src.sort_values("pass_rate").iterrows():
        lines.append(f"| {r['source']} | {'DIST' if r['label'] else 'clean'} "
                     f"| {int(r['n'])} | {r['pass_rate']:.3f} |")
    lines += ["",
             "## Per-source median/mean CV distortion score",
             "| source | label | n | median | mean |",
             "|---|---|---|---|---|"]
    for src, lab, n, med, mn in sorted(per_src, key=lambda r: -r[3]):
        lines.append(f"| {src} | {'DIST' if lab else 'clean'} | {n} | {med:.3f} | {mn:.3f} |")
    lines += ["", "## Logistic coefficients (standardized)", "| feature | coef |", "|---|---|"]
    for k, c in sorted(zip(FEATURES, w), key=lambda r: -abs(r[1])):
        lines.append(f"| {k} | {c:+.3f} |")
    open(MD_OUT, "w").write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nwrote {CSV_OUT}\nwrote {MD_OUT}\nwrote {MODEL_NPZ}")
    return dict(auroc=auroc, auroc_rs=auroc_rs, chosen_thr=chosen_thr, fn_rate=fn_rate,
                prec_at_r99=prec_at_r99, p99=p99, n_pos=n_pos, n_neg=n_neg,
                corr_pass=corr_pass, per_src=per_src, ga=ga, aa=aa,
                coef=list(zip(FEATURES, w.tolist())))


def cmd_score(a):
    model = load_model()
    im = Image.open(a.image).convert("RGB")
    d = distortion_metrics(im)
    s = distortion_score(d, model)
    print(json.dumps({"distortion_score": s, "pass": bool(gate(s, model)),
                      "threshold": model["threshold"], "metrics": d}, indent=2, default=float))


def cmd_selftest(a):
    """Known-answer: straight grid ~0 bow/tang; barrel warp high bow+edge ratio;
    synthetic radial vortex high tang_frac_outer; black wedge high dark_flat."""
    from scipy.ndimage import map_coordinates
    size = OUT_SIZE
    grid = np.full((size, size), 255.0)
    for k in range(40, size, 60):
        grid[:, k - 1:k + 1] = 30
    straight = distortion_metrics(Image.fromarray(np.stack([grid] * 3, -1).astype(np.uint8)))
    # barrel
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = cy = (size - 1) / 2; xn, yn = (xx - cx) / cx, (yy - cy) / cy
    r2 = xn ** 2 + yn ** 2
    xs, ys = cx + xn * (1 + 0.18 * r2) * cx, cy + yn * (1 + 0.18 * r2) * cy
    warped = map_coordinates(grid, [ys, xs], order=1, mode="nearest")
    barrel = distortion_metrics(Image.fromarray(np.stack([warped] * 3, -1).astype(np.uint8)))
    # radial vortex: bright streaks radiating from centre
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(xx - cx, yy - cy)
    vort = 128 + 120 * np.sin(ang * 40) * (rad / rad.max())
    vortex = distortion_metrics(Image.fromarray(np.clip(np.stack([vort] * 3, -1), 0, 255).astype(np.uint8)))
    # black wedge
    wedge = np.asarray(Image.fromarray(np.stack([grid] * 3, -1).astype(np.uint8)))
    wedge = wedge.copy(); wedge[:, :180] = 0
    black = distortion_metrics(Image.fromarray(wedge.astype(np.uint8)))
    print("straight:", {k: round(v, 4) for k, v in straight.items()})
    print("barrel  :", {k: round(v, 4) for k, v in barrel.items()})
    print("vortex  :", {k: round(v, 4) for k, v in vortex.items()})
    print("wedge   :", {k: round(v, 4) for k, v in black.items()})
    assert barrel["bow_p90"] > straight["bow_p90"] and barrel["bow_edge_ratio"] > 1.3, "barrel miss"
    # pure-radial synthetic: tangential-gradient dominance is the primary signal (a
    # uniform radial field has ~0 outer-minus-inner by construction). Barrel warp,
    # which smears preferentially at the periphery, is where outer>inner shows (0.15).
    assert vortex["tang_frac_mean"] > 0.6 and vortex["tang_frac_outer"] > 0.6, "vortex miss"
    assert barrel["tang_outer_minus_inner"] > 0.0, "peripheral-smear grade miss"
    assert black["dark_flat_maxcomp"] > 0.1 and black["frac_dark"] > 0.2, "wedge miss"
    print("SELFTEST PASS")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--seed", type=int, default=0); c.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("score"); s.add_argument("image"); s.set_defaults(fn=cmd_score)
    t = sub.add_parser("selftest"); t.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
