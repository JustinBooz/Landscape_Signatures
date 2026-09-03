#!/usr/bin/env python
"""interrogation.sae — TopK sparse-autoencoder concept dictionary (Tier-2 #5).

A TopK SAE (Gao et al. 2024) trained on the frozen L2-normed embedding mmap: codes
z = TopK(ReLU(W_enc (x - b_dec) + b_enc)) with exactly k active features, decoder
x_hat = z @ W_dec + b_dec with unit-norm atoms. Emits the concept-dictionary artifacts
(INTERROGATION_METHODS.md #5): [N x dict] CSR codes + [dict x D] decoder atoms saved
under <outputs>/interrogation/ via the io.save_tag_matrix conventions, so the atoms can
flow through the existing naming path (caption_archetypes / pole_terms / QC with the
atom as the sampling unit).

Failure-mode gates (SAEBench-informed, measured not assumed):
* dead-feature tracking + resampling (a feature with zero activations over the tracking
  window is re-initialized toward the worst-reconstructed inputs); final dead fraction
  is reported and the summary flags dead_frac > 0.05;
* Hungarian cross-seed stability: decoder-atom cosine matching (scipy
  linear_sum_assignment) across two seeds — unstable atoms are not a vocabulary;
* optional Matryoshka nesting (--matryoshka): the recon loss is averaged over nested
  dictionary prefixes so early atoms carry a coarse->fine hierarchy.

TRAIN-ON-V2 GATE (the INTERROGATION_METHODS.md hard rule): this method LEARNS a
vocabulary from the embeddings. Trained on v1's distorted vectors it would bake the
axis-01 vortex + capture-source artifacts into the atoms. v1 variants are REFUSED
unless --allow-v1-diagnostic (artifacts then carry a _v1diag suffix and must never
feed v2 interpretation).

CLI: `fit` (train + full-data CSR codes) · `stability` (two-seed Hungarian match) ·
--selftest (synthetic low-rank planted sparse dictionary, CPU, seconds).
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
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore


# ---------------------------------------------------------------------------
# v2 training gate (shared wording across the Tier-2/3 modules)
# ---------------------------------------------------------------------------
def require_v2_training_variant(variant: str, allow_v1_diagnostic: bool = False) -> str:
    """Refuse to LEARN a vocabulary on v1 embeddings (INTERROGATION_METHODS.md hard rule).

    Returns the artifact-name suffix: '' for v2/synthetic, '_v1diag' for an explicitly
    acknowledged v1 diagnostic run."""
    if variant.endswith("_v2") or variant == "synthetic":
        return ""
    if allow_v1_diagnostic:
        print(f"[sae] WARNING: training on v1 variant {variant!r} in DIAGNOSTIC mode "
              "(--allow-v1-diagnostic). The learned vocabulary is contaminated by the v1 "
              "crop/source artifacts (axis-01 vortex class); artifacts carry a _v1diag "
              "suffix and must NEVER feed v2 interpretation.", flush=True)
        return "_v1diag"
    raise RuntimeError(
        f"variant {variant!r} is a v1 variant — this method TRAINS a vocabulary on the "
        "embeddings and is gated to the v2 corrected corpus (v2/INTERROGATION_METHODS.md: "
        "trained on v1's distorted vectors it would bake the axis-01 vortex + source "
        "artifacts into the atoms). Use a *_v2 variant, or pass --allow-v1-diagnostic "
        "for an explicitly-labeled diagnostic run.")


def _interro_dir(variant: str) -> str:
    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def build_sae(d_in: int, dict_size: int, k: int, seed: int = 0, device: str = "cpu"):
    """TopK SAE parameter dict (plain tensors — no nn.Module needed at this size)."""
    torch = _torch()
    if not (0 < k <= dict_size):
        raise ValueError(f"need 0 < k ({k}) <= dict_size ({dict_size})")
    g = torch.Generator(device="cpu").manual_seed(seed)
    W_dec = torch.randn(dict_size, d_in, generator=g)
    W_dec /= W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
    p = {
        "W_enc": (W_dec.T.clone()).to(device).requires_grad_(True),   # tied init
        "b_enc": torch.zeros(dict_size, device=device, requires_grad=True),
        "W_dec": W_dec.to(device).requires_grad_(True),
        "b_dec": torch.zeros(d_in, device=device, requires_grad=True),
    }
    p["_meta"] = {"d_in": d_in, "dict_size": dict_size, "k": k, "seed": seed,
                  "device": device}
    return p


def sae_encode(p, x, k: int | None = None):
    """(B, dict) sparse code tensor: ReLU pre-acts, exact-k TopK per row."""
    torch = _torch()
    k = k or p["_meta"]["k"]
    pre = torch.relu((x - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
    vals, idx = torch.topk(pre, k, dim=1)
    z = torch.zeros_like(pre)
    z.scatter_(1, idx, vals)
    return z


def sae_decode(p, z):
    return z @ p["W_dec"] + p["b_dec"]


def _renorm_decoder(p):
    torch = _torch()
    with torch.no_grad():
        p["W_dec"] /= p["W_dec"].norm(dim=1, keepdim=True).clamp_min(1e-8)


def _matryoshka_prefixes(dict_size: int) -> list[int]:
    out = []
    m = dict_size
    while m >= 8 and len(out) < 3:
        m //= 2
        out.append(m)
    return sorted(out) + [dict_size]


def fit_sae(X: np.ndarray, dict_size: int, k: int, epochs: int = 5, batch: int = 1024,
            lr: float = 1e-3, seed: int = 0, device: str = "cpu",
            matryoshka: bool = False, resample_every: int = 400,
            selector: str = "batchtopk", auxk: int = 512,
            auxk_coef: float = 1.0 / 32, warmup_steps: int = 400,
            verbose: bool = True):
    """Train a TopK SAE on rows X (float32). Returns (params, report dict).

    2026-08-23 frontier upgrade (review vs Gao 2024 / Bussmann 2025 / SAEBench):
    * selector="batchtopk" (default): top-(k*B) selected GLOBALLY over the
      flattened batch — the SAEBench-leading selector; a threshold EMA (mean of
      the batch's minimum selected activation) is carried in _meta for
      threshold-mode encoding. selector="topk" restores the legacy exact-k path.
    * Matryoshka nested-prefix losses are applied ON TOP OF the batch-level
      selection (the Bussmann reference-implementation order) — the absorption
      result that motivates Matryoshka is specific to that combination.
    * Dead features: AuxK auxiliary loss (Gao 2024: 7% dead vs 64.7% for
      resampling at scale) — dead latents' pre-acts reconstruct the residual,
      weighted auxk_coef; resampling retained only for selector="topk".
    * Linear LR warmup over warmup_steps; decoder-parallel gradient component
      projected out before each step (Gao renorm/Adam interaction fix)."""
    torch = _torch()
    X = np.ascontiguousarray(X, dtype=np.float32)
    n, d = X.shape
    p = build_sae(d, dict_size, k, seed=seed, device=device)
    prefixes = _matryoshka_prefixes(dict_size) if matryoshka else [dict_size]
    opt = torch.optim.Adam([p["W_enc"], p["b_enc"], p["W_dec"], p["b_dec"]], lr=lr)
    Xt = torch.from_numpy(X).to(device)
    with torch.no_grad():
        p["b_dec"].copy_(Xt.mean(0))
    rng = np.random.default_rng(seed)
    act_counts = torch.zeros(dict_size, device=device)
    step = n_resampled = 0
    thresh_ema = None
    var = float(((Xt - Xt.mean(0)) ** 2).mean())
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            xb = Xt[order[s:s + batch]]
            pre = torch.relu((xb - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
            if selector == "batchtopk":
                B = pre.shape[0]
                flat = pre.flatten()
                kk = min(k * B, flat.numel())
                vals, idx = torch.topk(flat, kk)
                z = torch.zeros_like(flat)
                z[idx] = vals
                z = z.view_as(pre)
                with torch.no_grad():
                    tmin = float(vals[-1])
                    thresh_ema = tmin if thresh_ema is None else \
                        0.99 * thresh_ema + 0.01 * tmin
            else:
                vals, idx = torch.topk(pre, k, dim=1)
                z = torch.zeros_like(pre)
                z.scatter_(1, idx, vals)
            loss = 0.0
            for m in prefixes:
                zm = z if m == dict_size else torch.cat(
                    [z[:, :m], torch.zeros_like(z[:, m:])], dim=1)
                loss = loss + ((sae_decode(p, zm) - xb) ** 2).mean()
            loss = loss / len(prefixes)
            with torch.no_grad():
                act_counts += (z > 0).sum(0)
                dead_mask = act_counts == 0
            if auxk and selector == "batchtopk" and step > resample_every \
                    and bool(dead_mask.any()):
                resid = (xb - sae_decode(p, z)).detach()
                pre_dead = pre * dead_mask.float()
                ka = min(auxk, int(dead_mask.sum()))
                dv, di = torch.topk(pre_dead, ka, dim=1)
                za = torch.zeros_like(pre)
                za.scatter_(1, di, dv)
                recon_aux = za @ p["W_dec"]
                loss = loss + auxk_coef * ((recon_aux - resid) ** 2).mean()
            opt.zero_grad(); loss.backward()
            with torch.no_grad():  # Gao: remove decoder-parallel grad component
                if p["W_dec"].grad is not None:
                    g, d = p["W_dec"].grad, p["W_dec"]
                    g -= (g * d).sum(1, keepdim=True) * d
            if warmup_steps and step < warmup_steps:
                for gparam in opt.param_groups:
                    gparam["lr"] = lr * (0.1 + 0.9 * step / warmup_steps)
            elif step == warmup_steps:
                for gparam in opt.param_groups:
                    gparam["lr"] = lr
            opt.step()
            _renorm_decoder(p)
            step += 1
            if step % resample_every == 0:
                if selector == "topk":
                    dead = torch.nonzero(act_counts == 0).flatten()
                    if len(dead):
                        n_resampled += _resample_dead(p, Xt, dead, rng)
                act_counts.zero_()
        if verbose:
            with torch.no_grad():
                fvu = float(((sae_decode(p, sae_encode(p, Xt[:4096])) -
                              Xt[:4096]) ** 2).mean()) / max(var, 1e-12)
            print(f"[sae] epoch {ep + 1}/{epochs} loss={float(loss):.5f} fvu~{fvu:.4f}",
                  flush=True)
    with torch.no_grad():
        counts = torch.zeros(dict_size, device=device)
        errs = 0.0
        for s in range(0, n, 8192):
            xb = Xt[s:s + 8192]
            z = sae_encode(p, xb)
            counts += (z > 0).sum(0)
            errs += float(((sae_decode(p, z) - xb) ** 2).sum())
        fvu = errs / max(float(((Xt - Xt.mean(0)) ** 2).sum()), 1e-12)
        dead_frac = float((counts == 0).float().mean())
    p["_meta"]["selector"] = selector
    p["_meta"]["thresh_ema"] = thresh_ema
    report = {"n_train": n, "d_in": d, "dict_size": dict_size, "k": k,
              "selector": selector, "thresh_ema": thresh_ema,
              "auxk": int(auxk), "warmup_steps": int(warmup_steps),
              "epochs": epochs, "seed": seed, "matryoshka": bool(matryoshka),
              "prefixes": prefixes, "fvu": float(fvu), "dead_frac": dead_frac,
              "dead_frac_gate_0.05": bool(dead_frac <= 0.05),
              "n_resampled": int(n_resampled)}
    return p, report


def _resample_dead(p, Xt, dead_idx, rng) -> int:
    """Anthropic-style resample: point dead atoms at the worst-reconstructed rows."""
    torch = _torch()
    with torch.no_grad():
        m = min(4096, Xt.shape[0])
        sub = Xt[torch.from_numpy(
            rng.choice(Xt.shape[0], size=m, replace=False)).to(Xt.device)]
        err = ((sae_decode(p, sae_encode(p, sub)) - sub) ** 2).sum(1)
        probs = (err / err.sum().clamp_min(1e-12)).cpu().numpy().astype(np.float64)
        probs /= probs.sum()
        pick = rng.choice(m, size=len(dead_idx), replace=True, p=probs)
        tgt = sub[torch.from_numpy(pick).to(Xt.device)] - p["b_dec"]
        tgt = tgt / tgt.norm(dim=1, keepdim=True).clamp_min(1e-8)
        p["W_dec"][dead_idx] = tgt
        alive_norm = p["W_enc"].norm(dim=0).mean()
        p["W_enc"][:, dead_idx] = (tgt * 0.2 * alive_norm).T
        p["b_enc"][dead_idx] = 0.0
    return len(dead_idx)


# ---------------------------------------------------------------------------
# Full-data CSR codes + stability
# ---------------------------------------------------------------------------
def encode_csr(p, X_rows_iter, n: int, batch: int = 8192):
    """CSR (n, dict_size) codes. Legacy topk models: EXACTLY k entries/row.
    BatchTopK models (_meta.selector == 'batchtopk' with a thresh_ema): the
    threshold rule — variable L0 per row (pre-act > threshold), capped at 4k
    entries/row as a pathological-row guard; the cap count is reported by the
    caller if needed."""
    meta0 = p["_meta"]
    if meta0.get("selector") == "batchtopk" and meta0.get("thresh_ema"):
        return _encode_csr_threshold(p, X_rows_iter, n)
    from scipy import sparse
    torch = _torch()
    meta = p["_meta"]
    k, M = meta["k"], meta["dict_size"]
    device = p["W_dec"].device
    data = np.empty(n * k, dtype=np.float32)
    indices = np.empty(n * k, dtype=np.int32)
    pos = 0
    with torch.no_grad():
        for xb in X_rows_iter:
            xt = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(device)
            pre = torch.relu((xt - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
            vals, idx = torch.topk(pre, k, dim=1)
            b = xt.shape[0]
            data[pos:pos + b * k] = vals.cpu().numpy().ravel()
            indices[pos:pos + b * k] = idx.cpu().numpy().astype(np.int32).ravel()
            pos += b * k
    if pos != n * k:
        raise RuntimeError(f"encode_csr row mismatch: filled {pos} of {n * k} entries")
    indptr = (np.arange(n + 1, dtype=np.int64) * k)
    return sparse.csr_matrix((data, indices, indptr), shape=(n, M))


def _encode_csr_threshold(p, X_rows_iter, n: int):
    from scipy import sparse
    torch = _torch()
    meta = p["_meta"]
    thr, k, M = float(meta["thresh_ema"]), meta["k"], meta["dict_size"]
    device = p["W_dec"].device
    cap = 4 * k
    data, indices, indptr = [], [], [0]
    with torch.no_grad():
        for xb in X_rows_iter:
            xt = torch.from_numpy(np.ascontiguousarray(xb, dtype=np.float32)).to(device)
            pre = torch.relu((xt - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
            pre = torch.where(pre > thr, pre, torch.zeros_like(pre))
            vals, idx = torch.topk(pre, cap, dim=1)   # cap guard
            vals = vals.cpu().numpy(); idx = idx.cpu().numpy()
            for r in range(vals.shape[0]):
                nz = vals[r] > 0
                data.append(vals[r][nz].astype(np.float32))
                indices.append(idx[r][nz].astype(np.int32))
                indptr.append(indptr[-1] + int(nz.sum()))
    data = np.concatenate(data) if data else np.empty(0, np.float32)
    indices = np.concatenate(indices) if indices else np.empty(0, np.int32)
    if len(indptr) - 1 != n:
        raise RuntimeError(f"threshold encode row mismatch: {len(indptr)-1} != {n}")
    return sparse.csr_matrix((data, indices, np.asarray(indptr, np.int64)),
                             shape=(n, M))


def _mmap_batches(variant: str, batch: int = 8192):
    emb = iio.embeddings_mmap(variant)
    for s in range(0, emb.shape[0], batch):
        yield np.asarray(emb[s:s + batch], dtype=np.float32)


def hungarian_atom_stability(W_a: np.ndarray, W_b: np.ndarray) -> dict:
    """Cross-seed decoder-atom stability: Hungarian match on the cosine matrix."""
    from scipy.optimize import linear_sum_assignment
    A = W_a / np.maximum(np.linalg.norm(W_a, axis=1, keepdims=True), 1e-12)
    B = W_b / np.maximum(np.linalg.norm(W_b, axis=1, keepdims=True), 1e-12)
    C = A @ B.T
    ri, ci = linear_sum_assignment(-C)
    matched = C[ri, ci]
    return {"mean_matched_cos": float(matched.mean()),
            "median_matched_cos": float(np.median(matched)),
            "frac_matched_cos_ge_0.7": float((matched >= 0.7).mean()),
            "n_atoms": int(len(matched))}


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------
def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    torch = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def _train_sample(args, sfx_seed_shift: int = 0):
    n, _ = iio.embeddings_shape(args.variant)
    rng = np.random.default_rng(args.seed + sfx_seed_shift)
    m = min(args.sample, n)
    idx = np.sort(rng.choice(n, size=m, replace=False)) if m < n else np.arange(n)
    return iio.load_rows(args.variant, idx)


def run_fit(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    if args.variant.endswith("_v2") and not args.legacy_sample:
        # D11 hardened path: dedup selector + exclusions + spatial-block
        # eval split + block-streamed training + checkpoint/resume
        from interrogation import sae_fitpath as FP
        mask, prov = FP.train_selector(args.variant)
        train_idx, eval_idx = FP.spatial_split(args.variant, mask,
                                               seed=args.seed)
        seed_sfx = f"_seed{args.seed}" if args.seed else ""
        stem = f"sae_{tag}_m{args.dict_size}_k{args.k}{sfx}{seed_sfx}"
        d = _interro_dir(args.variant)
        ckpt = os.path.join(d, f"{stem}_ckpt.pt")
        print(f"[sae] streaming fit: {args.variant}/{tag} train "
              f"{len(train_idx):,} eval {len(eval_idx):,} dict="
              f"{args.dict_size} k={args.k} device={device}", flush=True)
        p, report = FP.fit_streaming(
            args.variant, train_idx, eval_idx, args.dict_size, args.k,
            epochs=args.epochs, batch=args.batch, lr=args.lr, seed=args.seed,
            device=device, matryoshka=args.matryoshka, ckpt_path=ckpt,
            max_steps=args.max_steps)
        report["selector_provenance"] = prov
        atoms_path = iio.save_tag_matrix(
            f"{stem}_atoms",
            p["W_dec"].detach().cpu().numpy().astype(np.float32),
            args.variant)
        report.update({"tag": tag, "atoms": atoms_path})
        if not args.no_codes:
            from scipy import sparse
            n, _ = iio.embeddings_shape(args.variant)
            print(f"[sae] full-corpus CSR encode ({n:,} rows; positional — "
                  f"downstream stats apply the selector mask)", flush=True)
            codes = encode_csr(p, _mmap_batches(args.variant), n)
            codes_path = os.path.join(d, f"{stem}_codes.npz")
            sparse.save_npz(codes_path, codes)
            report["codes"] = codes_path
        out = os.path.join(d, f"{stem}_summary.json")
        with open(out, "w") as f:
            json.dump(report, f, indent=1, default=float)
        print(f"[sae] wrote {out}: eval_fvu(spatial)="
              f"{report['eval_fvu_spatial_holdout']:.4f}", flush=True)
        return 0
    X = _train_sample(args)
    print(f"[sae] fit: {args.variant}/{tag} train sample {X.shape}, dict={args.dict_size} "
          f"k={args.k} device={device} matryoshka={args.matryoshka}", flush=True)
    p, report = fit_sae(X, args.dict_size, args.k, epochs=args.epochs, batch=args.batch,
                        lr=args.lr, seed=args.seed, device=device,
                        matryoshka=args.matryoshka)
    stem = f"sae_{tag}_m{args.dict_size}_k{args.k}{sfx}"
    d = _interro_dir(args.variant)
    atoms_path = iio.save_tag_matrix(
        f"{stem}_atoms", p["W_dec"].detach().cpu().numpy().astype(np.float32),
        args.variant)
    report.update({"variant": args.variant, "tag": tag, "atoms": atoms_path})
    if not args.no_codes:
        from scipy import sparse
        n, _ = iio.embeddings_shape(args.variant)
        print(f"[sae] encoding full corpus ({n} rows) to CSR codes ...", flush=True)
        codes = encode_csr(p, _mmap_batches(args.variant), n)
        codes_path = os.path.join(d, f"{stem}_codes.npz")
        sparse.save_npz(codes_path, codes)
        report["codes"] = codes_path
    if args.stability_seeds > 1:
        rep2_seed = args.seed + 1
        print(f"[sae] stability arm: retrain with seed {rep2_seed}", flush=True)
        p2, _ = fit_sae(X, args.dict_size, args.k, epochs=args.epochs, batch=args.batch,
                        lr=args.lr, seed=rep2_seed, device=device,
                        matryoshka=args.matryoshka, verbose=False)
        report["cross_seed_stability"] = hungarian_atom_stability(
            p["W_dec"].detach().cpu().numpy(), p2["W_dec"].detach().cpu().numpy())
    out = os.path.join(d, f"{stem}_summary.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[sae] wrote {out}: fvu={report['fvu']:.4f} dead_frac={report['dead_frac']:.4f}",
          flush=True)
    return 0


def run_stability(args) -> int:
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    device = _resolve_device(args.device)
    X = _train_sample(args)
    reps = []
    for i in range(args.stability_seeds):
        p, rep = fit_sae(X, args.dict_size, args.k, epochs=args.epochs, batch=args.batch,
                         lr=args.lr, seed=args.seed + i, device=device,
                         matryoshka=args.matryoshka, verbose=False)
        reps.append((p, rep))
        print(f"[sae] stability seed {args.seed + i}: fvu={rep['fvu']:.4f}", flush=True)
    pairs = {}
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            pairs[f"seed{args.seed + i}_vs_seed{args.seed + j}"] = hungarian_atom_stability(
                reps[i][0]["W_dec"].detach().cpu().numpy(),
                reps[j][0]["W_dec"].detach().cpu().numpy())
    out = os.path.join(_interro_dir(args.variant),
                       f"sae_{tag}_m{args.dict_size}_k{args.k}{sfx}_stability.json")
    with open(out, "w") as f:
        json.dump({"variant": args.variant, "tag": tag, "pairs": pairs,
                   "fits": [r for _, r in reps]}, f, indent=1)
    print(f"[sae] wrote {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest — planted sparse dictionary on synthetic low-rank data
# ---------------------------------------------------------------------------
def _planted_sparse(n=5000, d=64, n_atoms=40, s=3, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    atoms = rng.standard_normal((n_atoms, d))
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    X = np.zeros((n, d), dtype=np.float32)
    supp = np.zeros((n, s), dtype=np.int64)
    for i in range(n):
        j = rng.choice(n_atoms, size=s, replace=False)
        c = rng.uniform(0.5, 1.5, size=s)
        X[i] = (c[:, None] * atoms[j]).sum(0)
        supp[i] = j
    X += noise * rng.standard_normal((n, d)).astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X.astype(np.float32), atoms, supp


def _selftest() -> int:
    print("[selftest] sae.py")
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(min(6, torch.get_num_threads()))

    # v2 gate fires on v1 variants, passes on v2/synthetic/diagnostic
    try:
        require_v2_training_variant("7b")
        raise AssertionError("v1 variant did not raise")
    except RuntimeError:
        pass
    assert require_v2_training_variant("7b_v2") == ""
    assert require_v2_training_variant("synthetic") == ""
    assert require_v2_training_variant("7b", allow_v1_diagnostic=True) == "_v1diag"

    X, atoms, supp = _planted_sparse()
    p, rep = fit_sae(X, dict_size=96, k=3, epochs=40, batch=512, lr=3e-3, seed=0,
                     device="cpu", verbose=False)
    print(f"[selftest] fvu={rep['fvu']:.4f} dead_frac={rep['dead_frac']:.3f} "
          f"resampled={rep['n_resampled']}")
    assert rep["fvu"] < 0.15, f"planted-dictionary recon too poor: {rep}"
    # 40 true atoms in a 96-slot dict => the surplus SHOULD be dead; what matters is
    # that at least the true vocabulary's worth of atoms stays alive.
    n_active = round((1 - rep["dead_frac"]) * 96)
    assert 36 <= n_active <= 96, f"active atoms {n_active} inconsistent with 40 planted"

    # dead-feature resampling fires when the dict is heavily over-provisioned and the
    # tracking window is short
    _, rep_rs = fit_sae(X, dict_size=256, k=3, epochs=10, batch=512, lr=3e-3, seed=0,
                        device="cpu", resample_every=30, verbose=False)
    assert rep_rs["n_resampled"] > 0, f"resampler never fired: {rep_rs}"
    print(f"[selftest] resampler exercised: n_resampled={rep_rs['n_resampled']}")

    # atom recovery: every true atom should have a close learned atom
    W = p["W_dec"].detach().cpu().numpy()
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    best = np.abs(atoms @ Wn.T).max(axis=1)
    print(f"[selftest] atom recovery |cos|: mean={best.mean():.3f} min={best.min():.3f}")
    assert best.mean() > 0.80, f"planted atoms not recovered (mean |cos| {best.mean():.3f})"

    # CSR codes: exact-k rows, reconstruct FVU consistent
    codes = encode_csr(p, (X[s:s + 1024] for s in range(0, len(X), 1024)), len(X))
    assert codes.shape == (len(X), 96)
    assert (np.diff(codes.indptr) == 3).all(), "TopK CSR must have exactly k entries/row"

    # cross-seed Hungarian stability: planted structure => matched atoms agree
    p2, _ = fit_sae(X, dict_size=96, k=3, epochs=40, batch=512, lr=3e-3, seed=1,
                    device="cpu", verbose=False)
    st = hungarian_atom_stability(W, p2["W_dec"].detach().cpu().numpy())
    print(f"[selftest] cross-seed stability: mean matched cos {st['mean_matched_cos']:.3f}")
    assert st["mean_matched_cos"] > 0.45, st
    # identical runs must match ~perfectly
    st_id = hungarian_atom_stability(W, W)
    assert st_id["mean_matched_cos"] > 0.999

    # Matryoshka: runs, and the full dict reconstructs at least as well as the run above
    pm, repm = fit_sae(X, dict_size=96, k=3, epochs=25, batch=512, lr=3e-3, seed=0,
                       device="cpu", matryoshka=True, verbose=False)
    assert repm["prefixes"][-1] == 96 and len(repm["prefixes"]) > 1
    assert repm["fvu"] < 0.35, repm
    print(f"[selftest] matryoshka prefixes={repm['prefixes']} fvu={repm['fvu']:.4f}")

    print("[selftest] sae.py OK")
    return 0


def run_battery(args) -> int:
    """§8 certification battery (CPU-only, synthetic, isolated, marker-gated).
    Exercises the REAL fit/encode paths via injection into sae_match."""
    from interrogation import sae_match as SM

    def fit_fn(X, dict_size, k, seed=0):
        return fit_sae(X, dict_size=dict_size, k=k, epochs=120, batch=256,
                       seed=seed, device="cpu", matryoshka=True,  # PRODUCTION config — battery/recipe fidelity (2026-08-23)
                       verbose=False)

    def encode_fn(p, X):
        return encode_csr(p, (X[s:s + 2048] for s in range(0, len(X), 2048)),
                          n=len(X))

    res = SM.run_battery(fit_fn, encode_fn)
    SM.write_marker(res)
    return 0 if res["verdict"] == "PASS" else 1


def run_score(args) -> int:
    """§5 per-feature stats + nuisance panel on the DEDUP scoring corpus."""
    import pandas as pd
    from scipy import sparse
    from interrogation import sae_fitpath as FP
    sfx = require_v2_training_variant(args.variant, args.allow_v1_diagnostic)
    tag = args.tag or iio.native_tag(args.variant)
    stem = f"sae_{tag}_m{args.dict_size}_k{args.k}{sfx}"
    d = _interro_dir(args.variant)
    codes_path = os.path.join(d, f"{stem}_codes.npz")
    if not os.path.exists(codes_path):
        print(f"[sae] REFUSED: no codes at {codes_path} — run fit first",
              flush=True)
        return 1
    A = sparse.load_npz(codes_path).tocsc()
    mask, _ = FP.train_selector(args.variant)
    rows = np.nonzero(mask)[0]
    A = A[rows]  # dedup scoring corpus (spec §2)
    n = A.shape[0]
    freq = np.asarray((A > 0).sum(0)).ravel() / n
    mean_act = np.asarray(A.sum(0)).ravel() / np.maximum(
        np.asarray((A > 0).sum(0)).ravel(), 1)
    max_act = np.asarray(A.max(0).todense()).ravel()
    dead = freq < 1e-6
    # nuisance panel: capture covariates as dummy vectors; per-feature corr
    # via sparse column moments (never densified)
    panel = {}
    src = iio.source_labels(args.variant)[rows]
    covs = {f"source={s}": (src == s).astype(np.float32)
            for s in np.unique(src)}
    for c in ("is_ugc", "suffix", "image_type"):
        v = iio.manifest_cols((c,), args.variant)[c].to_numpy()[rows]
        if v.dtype == bool or c == "is_ugc":
            covs[c] = v.astype(np.float32)
        else:
            for u in np.unique(v.astype(str))[:8]:
                covs[f"{c}={u}"] = (v.astype(str) == u).astype(np.float32)
    s1 = np.asarray(A.sum(0)).ravel()
    s2 = np.asarray(A.multiply(A).sum(0)).ravel()
    mu_f = s1 / n
    sd_f = np.sqrt(np.maximum(s2 / n - mu_f ** 2, 1e-18))
    best = np.zeros(A.shape[1]); best_name = np.array([""] * A.shape[1],
                                                      dtype=object)
    for name, v in covs.items():
        mu_v, sd_v = v.mean(), v.std() + 1e-12
        cr = np.abs((np.asarray(A.T @ v).ravel() / n - mu_f * mu_v)
                    / (sd_f * sd_v))
        upd = cr > best
        best[upd] = cr[upd]; best_name[upd] = name
        panel[name] = None  # names recorded via best_name
    NUIS_T = 0.3  # registered badge threshold (badged, never deleted)
    df = pd.DataFrame({"feature": np.arange(A.shape[1]), "freq": freq,
                       "mean_act": mean_act, "max_act": max_act, "dead": dead,
                       "nuisance_best_corr": best,
                       "nuisance_best_cov": best_name.astype(str),
                       "nuisance_suspect": best >= NUIS_T})
    out = os.path.join(d, f"{stem}_feature_stats.parquet")
    df.to_parquet(out)
    print(f"[sae] score: {A.shape[1]} features on {n:,} dedup rows -> {out} "
          f"(dead {dead.mean():.3f}, nuisance_suspect "
          f"{(best >= NUIS_T).mean():.3f} at |corr|>={NUIS_T})", flush=True)
    return 0


def run_match(args) -> int:
    """§6 cross-backbone match on the shared corpus S — REFUSES without a
    valid battery marker; refuses cleanly when fitted artifacts are missing."""
    import pandas as pd
    from scipy import sparse
    from interrogation import sae_match as SM
    from interrogation import sae_fitpath as FP
    if not SM.marker_valid():
        print("[sae] REFUSED: no valid SAE_BATTERY_CERTIFIED.marker for the "
              "current module sha — run `battery` first", flush=True)
        return 1
    variants = [v.strip() for v in args.variants.split(",")]
    if len(variants) != 2:
        print("[sae] match needs exactly two --variants", flush=True)
        return 1
    codes, uid2row = {}, {}
    for v in variants:
        tag = iio.native_tag(v)
        path = os.path.join(_interro_dir(v),
                            f"sae_{tag}_m{args.dict_size}_k{args.k}_codes.npz")
        if not os.path.exists(path):
            print(f"[sae] REFUSED: missing codes for {v}: {path}", flush=True)
            return 1
        codes[v] = sparse.load_npz(path).tocsr()
        uids = iio.manifest_cols(("image_uid",), v)["image_uid"].to_numpy().astype(str)
        uid2row[v] = pd.Series(np.arange(len(uids)), index=uids)
    # shared corpus S: seeded stratified (source × 5 km block) draw from the
    # anchor's SELECTOR rows, intersected with the partner's uids
    anchor, partner = variants
    print(f"[match] codes loaded; selector start", flush=True)
    mask, _ = FP.train_selector(anchor)
    print(f"[match] selector done", flush=True)
    rows = np.nonzero(mask)[0]
    uids_a = iio.manifest_cols(("image_uid",), anchor)["image_uid"].to_numpy().astype(str)
    # HASH-based membership (2026-08-29, ROOT CAUSE of every stalled match
    # run): np.isin here compares a <U40 array against a pandas OBJECT index,
    # which drops into object-wise comparison — a 150k x 300k benchmark did
    # not finish in 10 MINUTES, so 9.5M x 16.6M is days. pandas Index.isin
    # hashes both sides. (An earlier revert of this fix was based on a
    # str-vs-str benchmark that did not reproduce the dtype mismatch.)
    shared = np.asarray(pd.Index(uids_a[rows]).isin(uid2row[partner].index))
    rows = rows[shared]
    rng = np.random.default_rng(20260815)
    if len(rows) > args.corpus_s:
        xy = iio.lv95(anchor)[rows]
        blk = ((np.floor(xy[:, 0] / 5000).astype(np.int64) << 32)
               | (np.floor(xy[:, 1] / 5000).astype(np.int64) & 0xFFFFFFFF))
        order = np.lexsort((rng.random(len(rows)), blk))
        take = np.sort(order[np.linspace(0, len(order) - 1, args.corpus_s
                                         ).astype(int)])
        rows = rows[take]
    uids_S = uids_a[rows]
    print(f"[match] corpus S = {len(rows):,}; slicing codes", flush=True)
    Aa = codes[anchor][rows]
    rb = uid2row[partner].loc[uids_S].to_numpy()
    Ab = codes[partner][rb]
    xy = iio.lv95(anchor)[rows]
    blocks = ((np.floor(xy[:, 0] / 5000).astype(np.int64) << 32)
              | (np.floor(xy[:, 1] / 5000).astype(np.int64) & 0xFFFFFFFF))
    print(f"[sae] match {anchor}<->{partner}: |S|={len(rows):,} — entering match_backbones", flush=True)
    m = SM.match_backbones(Aa, Ab, blocks, q=0.01, n_perm=args.n_perm,
                           top=64, seed=0)
    out = os.path.join(_interro_dir(anchor),
                       f"sae_crossmodel_match_{anchor}_{partner}.json")
    # PERSIST the evidence (review 2026-09-01: nothing but summary counts was
    # written, so no significance decision could be re-derived offline).
    stem = out[:-5]
    ra, rb_ = m["routes_a"], m["routes_b"]
    np.savez_compressed(
        stem + "_evidence.npz",
        obs_max_a=m["obs_max"].astype(np.float32),
        null_max_a=m["null_max_a"].astype(np.float32),
        live_a=m["live_a"], obs_max_b=m["obs_max_b"].astype(np.float32),
        null_max_b=m["null_max_b"].astype(np.float32), live_b=m["live_b"],
        lap_pairs=np.asarray(m["lap"], dtype=np.int64).reshape(-1, 2),
        mutual_best=np.asarray(m["mutual_best"], dtype=np.int64).reshape(-1, 2),
        ot_partner=m["ot_partner"], ot_concentration=m["ot_concentration"],
        corpus_rows_anchor=rows.astype(np.int64))
    for side, obs_, x_, sig_, sg_, se_, lv_ in (
            ("a", m["obs_max"], ra, m["significant"], m["significant_gpd"],
             m["significant_empirical"], m["live_a"]),
            ("b", m["obs_max_b"], rb_, m["significant_b"],
             m["significant_b_gpd"], m["significant_b_empirical"], m["live_b"])):
        pd.DataFrame({"atom": np.arange(len(obs_)), "live": lv_,
                      "obs_max_abs_corr": obs_.astype(np.float32),
                      "z_pooled": x_["z"].astype(np.float32),
                      "p_pooled": x_["p_pooled"], "p_gpd": x_["p_gpd"],
                      "p_emp": x_["p_emp"], "sig_pooled_q01": sig_,
                      "sig_gpd_q01": sg_, "sig_emp_q01": se_}
                     ).to_parquet(f"{stem}_atoms_{side}.parquet", index=False)
    with open(out, "w") as f:
        cov = m.get("coverage", {})
        json.dump({"anchor": anchor, "partner": partner, "n_S": int(len(rows)),
                   "n_perm": args.n_perm,
                   "significance_primary": cov.get("significance_primary"),
                   "n_significant_gpd_a": cov.get("n_sig_gpd_a"),
                   "n_significant_gpd_b": cov.get("n_sig_gpd_b"),
                   "evidence": {"npz": os.path.basename(stem + "_evidence.npz"),
                                "atoms_a": os.path.basename(f"{stem}_atoms_a.parquet"),
                                "atoms_b": os.path.basename(f"{stem}_atoms_b.parquet")},
                   # DIRECTION-EXPLICIT coverage is the reportable result;
                   # matched_fraction is a LAP-pair diagnostic only (it was
                   # the ONLY field written before 2026-08-29, which made a
                   # LAP artifact look like "no correspondence").
                   "coverage": cov,
                   "n_significant_a": int(m["significant"].sum()),
                   "n_significant_b": int(m["significant_b"].sum()),
                   "n_live_a": int(m["live_a"].sum()),
                   "n_live_b": int(m["live_b"].sum()),
                   "ot_frac_concentrated": float(
                       m["ot_ok"][m["live_a"]].mean()) if m["live_a"].any()
                       else 0.0,
                   "matched_fraction_lap_diagnostic": m["matched_fraction"],
                   "n_matched": len(m["matched"]),
                   "n_mutual_best": len(m["mutual_best"]),
                   "matched_pairs": m["matched"][:2000]}, f, indent=1,
                  default=float)
    print(f"[sae] wrote {out}: matched {len(m['matched'])} "
          f"({m['matched_fraction']:.3f} of LAP pairs)", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", nargs="?", default="fit",
                    choices=["fit", "stability", "battery", "match", "score"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b_v2")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--allow-v1-diagnostic", action="store_true",
                    help="explicitly permit a v1 variant (diagnostic; _v1diag artifacts)")
    ap.add_argument("--dict-size", type=int, default=4096)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--sample", type=int, default=200_000,
                    help="training rows drawn from the mmap (full-data encode regardless)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--matryoshka", action="store_true",
                    help="nested-prefix (coarse->fine) reconstruction loss")
    ap.add_argument("--stability-seeds", type=int, default=2,
                    help="fit: >1 adds a cross-seed Hungarian stability arm; "
                         "stability: number of seeds")
    ap.add_argument("--legacy-sample", action="store_true",
                    help="fit: bypass the hardened selector/streaming path (diagnostic)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="fit: cap streaming steps (smoke tests)")
    ap.add_argument("--variants", default="7b_v2,vjepa2_v2",
                    help="match: the two backbones")
    ap.add_argument("--corpus-s", type=int, default=1_000_000,
                    help="match: shared corpus size")
    ap.add_argument("--n-perm", type=int, default=500,
                    help="match: block-shuffle permutations (must resolve q)")
    ap.add_argument("--no-codes", action="store_true",
                    help="fit: skip the full-corpus CSR encode (atoms + summary only)")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if args.cmd == "battery":
        return run_battery(args)
    if args.cmd == "score":
        return run_score(args)
    if args.cmd == "match":
        return run_match(args)
    if args.cmd == "stability":
        return run_stability(args)
    return run_fit(args)


if __name__ == "__main__":
    raise SystemExit(main())
