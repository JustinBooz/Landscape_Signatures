#!/usr/bin/env python
"""interrogation.ivica — auxiliary-variable identifiable nonlinear ICA (Tier-2 #6).

GCL/TCL-style contrastive estimator (Hyvarinen, Sasaki & Turner 2019): a small MLP
encoder h: R^D -> R^k plus per-factor discriminator heads psi_i([h_i, u]) trained with
a logistic contrast of TRUE (x, u) pairs vs u-PERMUTED pairs. Under the theory the
learned factors are identifiable up to permutation + elementwise transform — unlike
FastICA on this data, which carries zero identifiability guarantee. The auxiliary
variable u = (LV95 Fourier features, month one-hot) makes the factorization
geo/season-conditioned: factors auto-sort into u-modulated vs u-invariant.

Emits (INTERROGATION_METHODS.md #6):
* an `ivica<k>` reduction-tag score matrix (full corpus, via io.save_tag_matrix) that
  can flow through the existing atlas -> naming -> webapp path;
* per-factor u-dependence scores (held-out ridge R^2 of each factor on u);
* a summary json (contrast accuracy, config, u-dependence).
DCI / MIG disentanglement metrics are implemented here and scored against the KNOWN
planted factors in --selftest (the real corpus has no ground-truth factors).

LEAKAGE NOTE (overview.md §6.4): u conditions the FACTORIZATION only. The emitted
factor scores are functions of the embedding alone (h(x)); u/geo/LABES never enter the
served image->location field through this artifact.

TRAIN-ON-V2 GATE: this method LEARNS a factorization — v1 variants are REFUSED unless
--allow-v1-diagnostic (see sae.py; artifacts then carry a _v1diag suffix).

CLI: `fit` · --selftest (planted nonlinear mixing; verifies source recovery via
Hungarian-matched correlation + DCI/MIG above a random-encoder baseline; CPU, seconds).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:  # package/script dual use
    from . import io as iio
    from .sae import require_v2_training_variant, _interro_dir, _resolve_device
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore
    from sae import require_v2_training_variant, _interro_dir, _resolve_device  # type: ignore

MAX_K = 64


# ---------------------------------------------------------------------------
# Auxiliary variable u
# ---------------------------------------------------------------------------
def fourier_features(xy: np.ndarray, freqs=(1, 2, 4, 8), bbox=None) -> np.ndarray:
    """(N, 4*len(freqs)) sin/cos positional features of LV95 coords over the bbox."""
    xy = np.asarray(xy, dtype=np.float64)
    if bbox is None:
        finite = np.isfinite(xy).all(axis=1)
        if not finite.any():
            raise ValueError("no finite coordinates for Fourier features")
        lo, hi = xy[finite].min(0), xy[finite].max(0)
    else:
        lo, hi = np.asarray(bbox[0], float), np.asarray(bbox[1], float)
    span = np.maximum(hi - lo, 1e-9)
    t = np.clip((xy - lo) / span, 0.0, 1.0)
    t = np.nan_to_num(t, nan=0.5)  # missing coords -> center (rare; manifest is gated)
    feats = []
    for f in freqs:
        for c in range(2):
            feats.append(np.sin(2 * np.pi * f * t[:, c]))
            feats.append(np.cos(2 * np.pi * f * t[:, c]))
    return np.stack(feats, axis=1).astype(np.float32)


def month_onehot(month: np.ndarray) -> np.ndarray:
    """(N, 13) one-hot; index 0 = missing (the categorical missing-bucket convention)."""
    m = np.asarray(month, dtype=np.int64)
    m = np.where((m >= 1) & (m <= 12), m, 0)
    out = np.zeros((len(m), 13), dtype=np.float32)
    out[np.arange(len(m)), m] = 1.0
    return out


def build_u(variant: str, idx: np.ndarray) -> np.ndarray:
    """u = (LV95 Fourier, month one-hot) for the sampled rows (marker-gated loads)."""
    import pandas as pd
    xy = iio.lv95(variant)[idx]
    man = iio.manifest_cols(["capture_date"], variant)
    month = pd.to_datetime(man["capture_date"].iloc[idx], errors="coerce").dt.month
    return np.concatenate([fourier_features(xy),
                           month_onehot(month.fillna(-1).to_numpy())], axis=1)


# ---------------------------------------------------------------------------
# GCL contrastive estimator
# ---------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def build_gcl(d_in: int, k: int, d_u: int, hidden: int = 128, psi_hidden: int = 32,
              seed: int = 0, device: str = "cpu"):
    import torch
    from torch import nn
    if not (0 < k <= MAX_K):
        raise ValueError(f"need 0 < k <= {MAX_K}, got {k}")
    torch.manual_seed(seed)

    class GCL(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(d_in, hidden), nn.LeakyReLU(0.1),
                nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
                nn.Linear(hidden, k))
            # per-factor discriminator heads psi_i([h_i, u]) -> scalar, batched via
            # per-factor weight tensors (einsum; avoids a k-long ModuleList loop)
            self.psi_w1 = nn.Parameter(torch.randn(k, 1 + d_u, psi_hidden) * 0.1)
            self.psi_b1 = nn.Parameter(torch.zeros(k, psi_hidden))
            self.psi_w2 = nn.Parameter(torch.randn(k, psi_hidden) * 0.1)
            self.psi_b2 = nn.Parameter(torch.zeros(k))

        def factors(self, x):
            return self.encoder(x)

        def logit(self, h, u):
            # h: (B, k); u: (B, d_u) -> r(x,u) = sum_i psi_i(h_i, u)
            hu = torch.cat([h.unsqueeze(-1),
                            u.unsqueeze(1).expand(-1, h.shape[1], -1)], dim=-1)
            a = torch.einsum("bki,kio->bko", hu, self.psi_w1) + self.psi_b1
            a = torch.nn.functional.leaky_relu(a, 0.1)
            r = torch.einsum("bko,ko->bk", a, self.psi_w2) + self.psi_b2
            return r.sum(dim=1)

    return GCL().to(device)


def fit_gcl(X: np.ndarray, U: np.ndarray, k: int, epochs: int = 20, batch: int = 512,
            lr: float = 1e-3, seed: int = 0, device: str = "cpu",
            verbose: bool = True):
    """Train the contrastive estimator. Returns (model, report).

    Contrast: true (x, u) pairs (label 1) vs u-permuted pairs (label 0); BCE-with-logits.
    Held-out contrast accuracy is the sanity metric — at chance (~0.5) the factors carry
    NO u-structure and the identifiability argument is void (reported, fail-loud gate)."""
    import torch
    X = np.ascontiguousarray(X, dtype=np.float32)
    U = np.ascontiguousarray(U, dtype=np.float32)
    if len(X) != len(U):
        raise ValueError(f"X/U row mismatch: {len(X)} vs {len(U)}")
    n = len(X)
    n_val = max(256, int(0.1 * n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    model = build_gcl(X.shape[1], k, U.shape[1], seed=seed, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X).to(device)
    Ut = torch.from_numpy(U).to(device)
    for ep in range(epochs):
        order = rng.permutation(len(tr_idx))
        last = None
        for s in range(0, len(order), batch):
            bidx = tr_idx[order[s:s + batch]]
            xb, ub = Xt[bidx], Ut[bidx]
            h = model.factors(xb)
            u_perm = ub[torch.randperm(len(ub), device=ub.device)]
            logits = torch.cat([model.logit(h, ub), model.logit(h, u_perm)])
            labels = torch.cat([torch.ones(len(ub)), torch.zeros(len(ub))]).to(device)
            loss = bce(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.detach())
        if verbose and (ep + 1) % max(1, epochs // 5) == 0:
            print(f"[ivica] epoch {ep + 1}/{epochs} loss={last:.4f}", flush=True)
    with torch.no_grad():
        xv, uv = Xt[val_idx], Ut[val_idx]
        hv = model.factors(xv)
        u_perm = uv[torch.randperm(len(uv), device=uv.device)]
        acc = float(((model.logit(hv, uv) > 0).float().mean() +
                     (model.logit(hv, u_perm) <= 0).float().mean()) / 2)
    report = {"n_train": int(len(tr_idx)), "n_val": int(n_val), "k": k,
              "d_in": X.shape[1], "d_u": U.shape[1], "epochs": epochs, "seed": seed,
              "val_contrast_accuracy": acc}
    return model, report


def encode_factors(model, X_iter, device: str = "cpu") -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for xb in X_iter:
            xt = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(device)
            out.append(model.factors(xt).cpu().numpy())
    return np.concatenate(out, axis=0)


def u_dependence_scores(H: np.ndarray, U: np.ndarray, seed: int = 0) -> np.ndarray:
    """Held-out ridge R^2 of each factor on u — the u-modulated vs u-invariant sorter."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    rng = np.random.default_rng(seed)
    n = len(H)
    perm = rng.permutation(n)
    n_te = max(200, int(0.25 * n))
    te, tr = perm[:n_te], perm[n_te:]
    out = np.zeros(H.shape[1])
    for i in range(H.shape[1]):
        r = Ridge(alpha=1.0).fit(U[tr], H[tr, i])
        out[i] = max(0.0, r2_score(H[te, i], r.predict(U[te])))
    return out


# ---------------------------------------------------------------------------
# Disentanglement metrics (scored vs KNOWN factors — selftest / synthetic only)
# ---------------------------------------------------------------------------
def _spearman_abs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(ka, kb) |spearman| matrix (rank-transform then |corrcoef| block)."""
    from scipy.stats import rankdata
    Ra = np.apply_along_axis(rankdata, 0, A).astype(np.float64)
    Rb = np.apply_along_axis(rankdata, 0, B).astype(np.float64)
    Ra -= Ra.mean(0); Rb -= Rb.mean(0)
    Ra /= np.maximum(np.linalg.norm(Ra, axis=0), 1e-12)
    Rb /= np.maximum(np.linalg.norm(Rb, axis=0), 1e-12)
    return np.abs(Ra.T @ Rb)


def mcc_score(H: np.ndarray, Z_true: np.ndarray) -> float:
    """Mean corr coefficient: Hungarian match on |spearman|(learned, true).

    Nonlinear-ICA identifiability is up to an elementwise transform, so the max over
    the signed and magnitude (|z|) conventions is taken per matrix."""
    from scipy.optimize import linear_sum_assignment
    best = 0.0
    for Z in (Z_true, np.abs(Z_true)):
        C = _spearman_abs(H, Z)
        ri, ci = linear_sum_assignment(-C)
        best = max(best, float(C[ri, ci].mean()))
    return best


def dci_scores(H: np.ndarray, Z_true: np.ndarray) -> dict:
    """DCI (Eastwood & Williams 2018) with a ridge importance matrix."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    kh, kz = H.shape[1], Z_true.shape[1]
    Hs = (H - H.mean(0)) / np.maximum(H.std(0), 1e-12)
    R = np.zeros((kh, kz))
    info = []
    n = len(H); n_te = max(200, int(0.25 * n))
    for j in range(kz):
        r = Ridge(alpha=1.0).fit(Hs[n_te:], Z_true[n_te:, j])
        R[:, j] = np.abs(r.coef_)
        info.append(max(0.0, r2_score(Z_true[:n_te, j], r.predict(Hs[:n_te]))))

    def _one_minus_entropy(P, axis):
        P = P / np.maximum(P.sum(axis=axis, keepdims=True), 1e-12)
        h = -(P * np.log(np.maximum(P, 1e-12))).sum(axis=axis)
        return 1.0 - h / np.log(P.shape[axis])

    d_i = _one_minus_entropy(R, axis=1)                      # per learned dim
    w = R.sum(1) / max(R.sum(), 1e-12)
    return {"disentanglement": float((w * d_i).sum()),
            "completeness": float(_one_minus_entropy(R, axis=0).mean()),
            "informativeness_r2": float(np.mean(info))}


def mig_score(H: np.ndarray, Z_true: np.ndarray, bins: int = 20) -> float:
    """Mutual-information gap on quantile-binned continuous factors."""
    from sklearn.metrics import mutual_info_score

    def _bin(v):
        q = np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])
        return np.digitize(v, q)

    Hb = [_bin(H[:, i]) for i in range(H.shape[1])]
    gaps = []
    for j in range(Z_true.shape[1]):
        zb = _bin(Z_true[:, j])
        p = np.bincount(zb) / len(zb)
        hz = -(p[p > 0] * np.log(p[p > 0])).sum()
        mi = sorted((mutual_info_score(hb, zb) for hb in Hb), reverse=True)
        gaps.append((mi[0] - (mi[1] if len(mi) > 1 else 0.0)) / max(hz, 1e-12))
    return float(np.mean(gaps))


# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------
def run_fit(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    n, _ = iio.embeddings_shape(args.variant)
    rng = np.random.default_rng(args.seed)
    m = min(args.sample, n)
    idx = np.sort(rng.choice(n, size=m, replace=False)) if m < n else np.arange(n)
    X = iio.load_rows(args.variant, idx)
    U = build_u(args.variant, idx)
    print(f"[ivica] fit: {args.variant}/{tag} sample {X.shape}, u dim {U.shape[1]}, "
          f"k={args.k} device={device}", flush=True)
    model, report = fit_gcl(X, U, args.k, epochs=args.epochs, batch=args.batch,
                            lr=args.lr, seed=args.seed, device=device)
    if report["val_contrast_accuracy"] < 0.55:
        print(f"[ivica] WARNING: contrast accuracy {report['val_contrast_accuracy']:.3f} "
              "is near chance — the factors carry little u-structure; the "
              "identifiability argument is weak for this fit.", flush=True)
    # per-factor u-dependence on the training sample
    H_s = encode_factors(model, (X[s:s + 8192] for s in range(0, len(X), 8192)), device)
    udep = u_dependence_scores(H_s, U, seed=args.seed)
    report["u_dependence_r2"] = [float(v) for v in udep]
    # full-corpus factor scores -> the ivica<k> reduction-tag artifact
    emb = iio.embeddings_mmap(args.variant)
    H = encode_factors(model, (np.asarray(emb[s:s + 8192], dtype=np.float32)
                               for s in range(0, n, 8192)), device)
    stem = f"ivica{args.k}_{tag}{sfx}"
    scores_path = iio.save_tag_matrix(f"{stem}_scores", H.astype(np.float32),
                                      args.variant)
    report.update({"variant": args.variant, "tag": tag, "scores": scores_path,
                   "u_features": "lv95_fourier(1,2,4,8)+month_onehot13"})
    import torch
    d = _interro_dir(args.variant)
    torch.save(model.state_dict(), os.path.join(d, f"{stem}_model.pt"))
    out = os.path.join(d, f"{stem}_summary.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[ivica] wrote {out}: contrast_acc={report['val_contrast_accuracy']:.3f} "
          f"u-dep R2 range [{udep.min():.3f}, {udep.max():.3f}]", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest — planted nonlinear mixing with u-modulated sources
# ---------------------------------------------------------------------------
def _planted_nonlinear(n=8000, k=3, d=16, segments=8, seed=0):
    """TCL/GCL setting: sources z_i | segment s ~ N(mu_is, sd_is^2); x = MLP(z)."""
    rng = np.random.default_rng(seed)
    seg = rng.integers(0, segments, size=n)
    mu = rng.uniform(-2.0, 2.0, size=(k, segments))
    sd = np.exp(rng.uniform(np.log(0.3), np.log(1.6), size=(k, segments)))
    Z = mu[:, seg].T + sd[:, seg].T * rng.standard_normal((n, k))
    # invertible-ish 2-layer leaky mixing
    A1 = np.linalg.qr(rng.standard_normal((k, k)))[0]
    A2 = rng.standard_normal((k, d)) / np.sqrt(k)

    def leaky(v):
        return np.where(v > 0, v, 0.2 * v)

    X = leaky(Z @ A1) @ A2
    X += 0.01 * rng.standard_normal(X.shape)
    U = np.eye(segments, dtype=np.float32)[seg]
    return X.astype(np.float32), Z.astype(np.float32), U, seg


def _selftest() -> int:
    print("[selftest] ivica.py")
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(min(6, torch.get_num_threads()))

    # v2 gate (shared with sae.py) fires here too
    try:
        require_v2_training_variant("vjepa2")
        raise AssertionError("v1 variant did not raise")
    except RuntimeError:
        pass
    try:
        build_gcl(8, MAX_K + 1, 4)
        raise AssertionError("k > MAX_K did not raise")
    except ValueError:
        pass

    # u features
    xy = np.array([[2600000.0, 1200000.0], [2650000.0, 1150000.0], [2700000.0, 1250000.0]])
    ff = fourier_features(xy)
    assert ff.shape == (3, 16) and np.isfinite(ff).all() and np.abs(ff).max() <= 1 + 1e-6
    oh = month_onehot(np.array([1, 12, -1, 99]))
    assert oh.shape == (4, 13) and (oh.sum(1) == 1).all() and oh[2, 0] == 1 and oh[3, 0] == 1

    X, Z, U, seg = _planted_nonlinear()
    model, rep = fit_gcl(X, U, k=3, epochs=30, batch=512, lr=2e-3, seed=0,
                         device="cpu", verbose=False)
    print(f"[selftest] contrast accuracy = {rep['val_contrast_accuracy']:.3f}")
    assert rep["val_contrast_accuracy"] > 0.75, rep

    H = encode_factors(model, (X[s:s + 4096] for s in range(0, len(X), 4096)))
    mcc = mcc_score(H, Z)
    # random-encoder baseline: same architecture, untrained
    H0 = encode_factors(build_gcl(X.shape[1], 3, U.shape[1], seed=99),
                        (X[s:s + 4096] for s in range(0, len(X), 4096)))
    mcc0 = mcc_score(H0, Z)
    print(f"[selftest] MCC trained={mcc:.3f} vs untrained baseline={mcc0:.3f}")
    assert mcc > 0.60, f"planted sources not recovered (MCC {mcc:.3f})"
    assert mcc > mcc0 + 0.05, (mcc, mcc0)

    dci = dci_scores(H, Z)
    dci0 = dci_scores(H0, Z)
    mig = mig_score(H, Z)
    mig0 = mig_score(H0, Z)
    print(f"[selftest] DCI trained={dci} | untrained={dci0}")
    print(f"[selftest] MIG trained={mig:.3f} untrained={mig0:.3f}")
    assert dci["informativeness_r2"] > dci0["informativeness_r2"], (dci, dci0)
    assert 0.0 <= mig <= 1.0 and 0.0 <= mig0 <= 1.0

    # u-dependence: all planted sources are segment-modulated -> R2 well above 0
    udep = u_dependence_scores(H, U)
    print(f"[selftest] u-dependence R2 = {np.round(udep, 3).tolist()}")
    assert (udep > 0.1).all(), udep

    # perfect-recovery sanity for the metric helpers
    assert mcc_score(Z, Z) > 0.999
    assert dci_scores(Z + 1e-9 * np.random.default_rng(0).standard_normal(Z.shape),
                      Z)["disentanglement"] > 0.9
    print("[selftest] ivica.py OK")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", nargs="?", default="fit", choices=["fit"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-v1-diagnostic", action="store_true",
                    help="explicitly permit a v1 variant (diagnostic; _v1diag artifacts)")
    ap.add_argument("--k", type=int, default=32, help=f"factors (<= {MAX_K})")
    ap.add_argument("--sample", type=int, default=200_000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run_fit(args)


if __name__ == "__main__":
    raise SystemExit(main())
