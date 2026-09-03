#!/usr/bin/env python
"""interrogation.leace — closed-form LEACE concept erasure (Tier-1 #2).

LEast-squares Concept Erasure (Belrose et al. 2023), closed form: whiten, project out
the (rank-r) span of the whitened class means, color back. Guarantees no LINEAR probe
can recover the concept from the erased embeddings, with the minimal (Mahalanobis)
edit. Two deliverables:

(a) **Amenability**: the whitened class-mean singular-value spectrum + post-erasure
    linear-probe accuracy at each rank r — how DISTRIBUTED a concept is (rank needed to
    erase it).
(b) **Erased-mmap emitter**: <outputs>/reduced_{tag}.mmap + reduced_{tag}_shape.json,
    tag default `leace{D}no{concept}` — a REDUCTION-TAG artifact, so `make_axis_atlas`
    and `s07g` re-run on it via REDUCTION_TAG (the re-run hook): does the provider-
    vortex axis collapse after linear provider erasure? Run v1 (before) and v2 (after);
    this is also the linear baseline the phase-6 GRL adversary must beat.

Scale guards: the eraser is fit on the registered 1M-row seeded sample (class means +
covariance stream in float64); the emit pass streams the full mmap (~113 GB output at
7.2M x 4096 fp16) — free disk is CHECKED before writing (raise, never a torn mmap).
Erased rows are re-L2-normalized by default (the downstream native contract is a unit
sphere); --no-renorm keeps raw residuals (recorded in the sidecar either way).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:
    from . import io as iio
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore

FIT_SAMPLE = 1_000_000   # the registered fit-sample size (INTERROGATION_METHODS.md)
EIG_FLOOR = 1e-6


# ---------------------------------------------------------------------------
# Closed form
# ---------------------------------------------------------------------------
def fit_leace(X: np.ndarray, labels: np.ndarray, rank: int | None = None) -> dict:
    """Fit the LEACE eraser from a sample. Returns dict with mu (D,), A (D,D) such
    that x' = x − (x − mu) @ A, plus the whitened class-mean spectrum (amenability).

    labels: integer class ids (>=0; negative = ignored)."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    keep = labels >= 0
    X, labels = X[keep], labels[keep]
    classes = np.unique(labels)
    G = len(classes)
    if G < 2:
        raise ValueError(f"LEACE needs >=2 classes, got {G}")
    n, D = X.shape
    mu = X.mean(0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / n + EIG_FLOOR * np.eye(D)
    w, V = np.linalg.eigh(cov)
    w = np.maximum(w, EIG_FLOOR)
    W_half = (V * np.sqrt(w)) @ V.T          # cov^{1/2}
    W_half_inv = (V / np.sqrt(w)) @ V.T      # cov^{-1/2}
    # whitened class means (rows)
    M = np.stack([X[labels == g].mean(0) - mu for g in classes])
    Mw = M @ W_half_inv                      # (G, D)
    U_svd, S, _ = np.linalg.svd(Mw.T, full_matrices=False)  # D x G
    r_max = int((S > 1e-9 * S.max()).sum()) if S.max() > 0 else 0
    r = min(rank or (G - 1), r_max)
    U = U_svd[:, :r]                         # (D, r)
    P = U @ U.T
    A = W_half_inv @ P @ W_half              # x' = x - (x-mu) @ A  (row vectors)
    return {"mu": mu, "A": A, "classes": classes, "rank": r,
            "singular_values": S, "rank_available": r_max,
            "W_half": W_half, "W_half_inv": W_half_inv, "Mw": Mw}


def erase(X: np.ndarray, eraser: dict, renorm: bool = True) -> np.ndarray:
    Xp = np.asarray(X, dtype=np.float64)
    Xp = Xp - (Xp - eraser["mu"]) @ eraser["A"]
    if renorm:
        Xp /= np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12)
    return Xp


def amenability_curve(X: np.ndarray, labels: np.ndarray, max_rank: int | None = None,
                      probe_c: float = 1.0, seed: int = 0) -> list:
    """Post-erasure linear-probe accuracy at ranks 0..max_rank (0 = no erasure).
    The rank where accuracy hits chance = how distributed the concept is."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    labels = np.asarray(labels)
    keep = labels >= 0
    Xk, yk = np.asarray(X)[keep], labels[keep]
    G = len(np.unique(yk))
    max_rank = max_rank if max_rank is not None else G - 1
    chance = max(np.bincount(yk).max() / len(yk), 1.0 / G)
    out = []
    for r in range(0, max_rank + 1):
        Xr = Xk if r == 0 else erase(Xk, fit_leace(Xk, yk, rank=r), renorm=False)
        Xtr, Xte, ytr, yte = train_test_split(Xr, yk, test_size=0.3, random_state=seed,
                                              stratify=yk)
        clf = LogisticRegression(max_iter=2000, C=probe_c).fit(Xtr, ytr)
        acc = float(clf.score(Xte, yte))
        out.append({"rank": r, "probe_acc": acc, "chance": float(chance),
                    "above_chance": acc - float(chance)})
    return out


# ---------------------------------------------------------------------------
# Full-corpus fit + emit
# ---------------------------------------------------------------------------
def _concept_labels(variant: str, concept: str) -> np.ndarray:
    """Integer labels for the erasure concept. 'provider' (registered first target) =
    manifest source categories; extendable via manifest columns."""
    if concept == "provider":
        src = iio.source_labels(variant)
        import pandas as pd
        cat = pd.Categorical(pd.Series(src))
        return np.asarray(cat.codes, dtype=np.int64)
    df = iio.manifest_cols([concept], variant)
    import pandas as pd
    return np.asarray(pd.Categorical(df[concept]).codes, dtype=np.int64)


def fit_full(args) -> int:
    variant = args.variant
    emb = iio.embeddings_mmap(variant)
    n, D = emb.shape
    labels = _concept_labels(variant, args.concept)
    if len(labels) != n:
        raise RuntimeError(f"labels {len(labels)} != rows {n}")
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n, size=min(args.fit_sample, n), replace=False))
    print(f"[leace] fitting on {len(idx):,} rows ({variant}, concept={args.concept})",
          flush=True)
    X = np.asarray(emb[idx], dtype=np.float32)
    er = fit_leace(X, labels[idx], rank=args.rank or None)
    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    ep = os.path.join(d, f"leace_{args.concept}_{iio.native_tag(variant)}.npz")
    np.savez(ep, mu=er["mu"], A=er["A"], rank=er["rank"],
             singular_values=er["singular_values"],
             classes=np.asarray(er["classes"]).astype(str),
             fit_sample=len(idx), seed=args.seed, concept=args.concept,
             variant=variant)
    meta = {"eraser": ep, "rank": int(er["rank"]),
            "singular_values": er["singular_values"].tolist(),
            "concept": args.concept, "variant": variant}
    if args.amenability:
        sub = rng.choice(len(idx), size=min(40_000, len(idx)), replace=False)
        meta["amenability"] = amenability_curve(X[sub], labels[idx][sub])
    with open(os.path.splitext(ep)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[leace] wrote {ep} (rank {er['rank']}, "
          f"sv {np.round(er['singular_values'], 3).tolist()})", flush=True)
    return 0


def emit(args) -> int:
    variant = args.variant
    tag = args.tag or f"leace{iio.native_dim(variant)}no{args.concept}"
    if tag.startswith(("native", "pca")):
        raise ValueError(f"tag {tag!r} collides with the native/pca path routing in "
                         f"config.reduced_embeddings_path — pick a leace* tag")
    emb = iio.embeddings_mmap(variant)
    n, D = emb.shape
    d = os.path.join(iio.out_dir(variant), "interrogation")
    ep = args.eraser or os.path.join(d, f"leace_{args.concept}_{iio.native_tag(variant)}.npz")
    z = np.load(ep, allow_pickle=False)
    if str(z["variant"]) != variant:
        raise RuntimeError(f"eraser was fit on {z['variant']}, target is {variant}")
    mu = z["mu"].astype(np.float64)
    A = z["A"].astype(np.float64)
    out_dir = iio.out_dir(variant)
    out_mmap = os.path.join(out_dir, f"reduced_{tag}.mmap")
    out_shape = os.path.join(out_dir, f"reduced_{tag}_shape.json")
    need = n * D * 2
    st = os.statvfs(out_dir)
    free = st.f_bavail * st.f_frsize
    if free < need * 1.05:
        raise RuntimeError(
            f"not enough free disk for the erased mmap: need ~{need/1e9:.0f} GB "
            f"(+5%), have {free/1e9:.0f} GB free at {out_dir} — clear space first "
            f"(the B11 ~113 GB guard)")
    print(f"[leace] emitting {out_mmap} ({n:,} x {D}, ~{need/1e9:.0f} GB)", flush=True)
    out = np.memmap(out_mmap, dtype=np.float16, mode="w+", shape=(n, D))
    Af = A.astype(np.float32)
    muf = mu.astype(np.float32)
    chunk = args.chunk
    for s in range(0, n, chunk):
        Xb = np.asarray(emb[s:s + chunk], dtype=np.float32)
        Xp = Xb - (Xb - muf) @ Af
        if not args.no_renorm:
            Xp /= np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12)
        out[s:s + chunk] = Xp.astype(np.float16)
        if (s // chunk) % 20 == 0:
            print(f"[leace]   {min(s+chunk, n):,}/{n:,}", flush=True)
    out.flush()
    with open(out_shape, "w") as f:
        json.dump({"shape": [int(n), int(D)], "dtype": "float16", "complete": True,
                   "leace": {"concept": args.concept, "eraser": ep,
                             "rank": int(z["rank"]),
                             "renormalized": not args.no_renorm}}, f, indent=1)
    print(f"[leace] DONE. Re-run the consumers on the erased space via the "
          f"REDUCTION_TAG hook, e.g.:\n"
          f"  LANDSCAPE_VARIANT={variant} REDUCTION_TAG={tag} python s07g_clusterability.py "
          f"--gap-nulls 12 --gap-null manifold --gap-readout modes --gap-ensemble-verdict\n"
          f"  LANDSCAPE_VARIANT={variant} REDUCTION_TAG={tag} python make_axis_atlas.py ...",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def _selftest() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    print("[selftest] leace.py")
    rng = np.random.default_rng(0)
    n, D, G = 6000, 24, 3
    y = rng.integers(0, G, n)
    means = np.zeros((G, D))
    means[0, 0], means[1, 1], means[2, 2] = 1.5, 1.5, 1.5   # 2-d whitened mean subspace
    signal = rng.standard_normal(n)                          # an UNRELATED signal
    X = rng.standard_normal((n, D)) + means[y]
    X[:, 5] += signal                                        # orthogonal-ish carrier
    er = fit_leace(X, y)
    assert er["rank"] == G - 1 and er["A"].shape == (D, D)
    Xp = erase(X, er, renorm=False)

    def probe_acc(Xa):
        Xtr, Xte, ytr, yte = train_test_split(Xa, y, test_size=0.3, random_state=0,
                                              stratify=y)
        return LogisticRegression(max_iter=2000).fit(Xtr, ytr).score(Xte, yte)

    acc0, acc1 = probe_acc(X), probe_acc(Xp)
    chance = 1.0 / G
    assert acc0 > 0.7, f"pre-erasure probe should read the planted classes: {acc0}"
    assert abs(acc1 - chance) < 0.05, f"post-LEACE probe must be at chance: {acc1}"
    # unrelated signal survives
    corr = np.corrcoef(Xp[:, 5], signal)[0, 1]
    assert corr > 0.6, f"unrelated signal destroyed by erasure: corr={corr}"
    # minimal edit: mean displacement is small relative to data norm
    assert np.linalg.norm(Xp - X) / np.linalg.norm(X) < 0.5

    # amenability: rank-1 leaves signal, rank-2 kills it (3 classes => 2-d mean span)
    curve = amenability_curve(X, y, max_rank=2)
    assert curve[0]["probe_acc"] > 0.7
    assert curve[1]["probe_acc"] > chance + 0.05, curve[1]
    assert abs(curve[2]["probe_acc"] - chance) < 0.06, curve[2]

    # renorm path yields unit rows
    Xr = erase(X, er, renorm=True)
    assert np.allclose(np.linalg.norm(Xr, axis=1), 1.0, atol=1e-9)

    # streamed emit == direct (chunked application, fp16 quantization)
    Xf16 = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float16)
    Af, muf = er["A"].astype(np.float32), er["mu"].astype(np.float32)
    outs = []
    for s in range(0, n, 700):
        Xb = np.asarray(Xf16[s:s + 700], dtype=np.float32)
        Xp_b = Xb - (Xb - muf) @ Af
        Xp_b /= np.maximum(np.linalg.norm(Xp_b, axis=1, keepdims=True), 1e-12)
        outs.append(Xp_b.astype(np.float16))
    streamed = np.concatenate(outs)
    Xb = np.asarray(Xf16, dtype=np.float32)
    direct = Xb - (Xb - muf) @ Af
    direct /= np.maximum(np.linalg.norm(direct, axis=1, keepdims=True), 1e-12)
    dev = np.abs(streamed.astype(np.float32) - direct).max()
    assert dev < 2e-3, dev

    # tag guard (checked BEFORE any artifact is touched)
    try:
        class _A:  # minimal args stub
            variant, tag, concept, eraser = "7b", "native4096", "provider", None
            no_renorm, chunk = False, 1000
        emit(_A)
        raise AssertionError("native* tag collision did not raise")
    except ValueError as e:
        assert "collides" in str(e), e
    print(f"[selftest] leace.py OK (probe {acc0:.2f} -> {acc1:.2f} @ chance "
          f"{chance:.2f}; signal corr {corr:.2f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("fit", help="fit the eraser on the registered 1M sample")
    f.add_argument("--variant", default="7b")
    f.add_argument("--concept", default="provider")
    f.add_argument("--rank", type=int, default=0, help="0 = full rank (G-1)")
    f.add_argument("--fit-sample", type=int, default=FIT_SAMPLE)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--amenability", action="store_true",
                   help="also compute the rank-vs-probe amenability curve (slower)")
    f.set_defaults(func=fit_full)
    e = sub.add_parser("emit", help="stream the erased mmap (~113 GB at 7B scale)")
    e.add_argument("--variant", default="7b")
    e.add_argument("--concept", default="provider")
    e.add_argument("--eraser", default=None)
    e.add_argument("--tag", default=None, help="default leace{D}no{concept}")
    e.add_argument("--no-renorm", action="store_true")
    e.add_argument("--chunk", type=int, default=200_000)
    e.set_defaults(func=emit)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if not getattr(args, "func", None):
        ap.error("choose fit / emit or --selftest")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
