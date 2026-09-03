"""
Step 09c: Soft-Mixture Paradigm  (standalone, CO-EQUAL clustering paradigm)
==========================================================================
The soft / probabilistic mixture is a clustering paradigm CO-EQUAL to Leiden
(graph, s06), HDBSCAN (density, s09) and spherical k-means (centroid, s07h) — NOT
subordinate to any of them. It is the ONLY paradigm that returns membership
PROBABILITIES, so it is the only one that can *represent* transitions / perceptual
ambiguity / peri-urban gradients: a point split 0.5/0.5 between two modes is a
MEASURED transition, not a clustering failure. Per-point assignment entropy is
that transition score. Where this paradigm disagrees with Leiden/HDBSCAN/k-means
is itself a finding (a fragile, gradient-slice "cluster"), which is the whole point
of the cross-paradigm robustness test.

Two mixture families are fit (user decision 2026-06-03), both on the unit sphere:
  * **vMF mixture (movMF)** — the principled distribution for L2-normed embeddings;
    learns a per-component concentration kappa (genuinely distinct from hard k-means).
  * **diagonal Gaussian mixture (GMM)** — Euclidean baseline; full covariance is
    infeasible at d=4096, diagonal is the standard tractable choice.
each at K in {K_ref, floor(0.5*K_ref), 2*K_ref}, where K_ref = the cluster count of
the reference Leiden run for the active tag (K is arbitrary; the sweep + per-point
entropy probe its robustness).

Properties (matching the pipeline conventions):
  * Operates on the RAW active reduction tag (native4096 / native1280) — NEVER a DR
    representation. Independent of Leiden (centers seeded by streaming k-means, not
    Leiden medoids).
  * FULL-DATA, no subsample, no subset-fit: EM streams every one of the 7.2M points
    each iteration over the float16 memmap (chunked). Init likewise streams the full
    data (MiniBatchKMeans.partial_fit), so nothing is fit on a sample.
  * Checkpoint-driven / resumable / skippable: per-model fitted params and per-model
    point assignments are cached; the consolidated parquet short-circuits the step.
  * The math lives in tested ``rigor.py`` primitives; this file only does IO/chunking.

Ambiguity caveat (audit F4): the per-point RAW EM responsibilities (and the derived
``mean_entropy_bits`` / ``frac_ambiguous_top_lt_0.5``) SATURATE in high dimension — the
Banerjee vMF kappa scales like d (≈ hundreds–thousands at d=4096) and the diagonal
Gaussian has per-dim variance ~1/d, so responsibilities collapse to ~1 regardless of
real separation. "~0% ambiguous" is therefore a concentration artifact, NOT evidence of
confident assignment (it contradicts s07h's calibrated ~95%). The summary also reports a
``frac_ambiguous_calibrated`` / ``mean_entropy_calibrated_bits`` at a FIXED temperature
(softmax(cos(z,mu)/T), T=0.1 — the same notion s07h uses); report THAT, not the raw one.

Outputs:
  - softmix_pointwise_{tag}.parquet   (image_id + per-model label/top/second/entropy)
  - softmix_summary_{tag}.csv         (per-model K, mean entropy, RAW + CALIBRATED frac
    ambiguous, representative kappa + data_dim, LL, ARI/NMI)
  - softmix_vs_leiden_contingency_{tag}.csv

NOT in run_pipeline.STEPS; run after s06 (needs the reference Leiden labels):
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python -m s09c_soft_mixture
"""

from __future__ import annotations

import os
import sys
import time
import gc
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

logger = config.setup_logging("s09c_soft_mixture")

CHUNK = 200_000
FAMILIES = ("vmf", "gmm")


def _l2_chunk(red, s, e):
    """L2-normalize a chunk of the (possibly fp16) reduced memmap to float64 unit
    vectors (idempotent if already normed — native tags are stored L2-normed)."""
    X = np.asarray(red[s:e], dtype=np.float64)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def _kref_for_tag(tag):
    """K_ref = #clusters in the reference-config Leiden run for this tag.
    SOFTMIX_KREF_FLOOR=<n> counts only communities with >= n members: v2's
    fragment-heavy partition (194,577 raw labels; 324 communities >= 100 rows
    cover 98.8%) otherwise sets an unfittable mixture K. Default 0 keeps the
    v1 behavior byte-identical."""
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if not os.path.exists(lp):
        return None
    lab = np.load(lp)
    floor = int(os.environ.get("SOFTMIX_KREF_FLOOR", "0"))
    if floor <= 1:
        return int(np.unique(lab).size)
    _, counts = np.unique(lab, return_counts=True)
    return int((counts >= floor).sum())


def _input_fingerprint(tag):
    """Stat fingerprint of this step's INPUTS (B3 / D16 checkpoint rule): the
    normed memmap + shape sidecar + the reference Leiden labels. The M-ladder
    swaps embeddings at the SAME N/tag/filenames (M1→M2 fov swap), so a bare
    existence checkpoint would silently resume stale mixtures — every cache
    below records this fingerprint and raises on mismatch
    (config.check_input_fingerprint). Returns None only if no input exists yet
    (the step then aborts on its own missing-input checks)."""
    paths = [config.reduced_embeddings_path(tag), config.reduced_shape_path(tag),
             config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                           config.REF_RES, config.REF_SEED)]
    paths = [p for p in paths if os.path.exists(p)]
    return config.pt_set_fingerprint(paths) if paths else None


def _model_ks(k_ref):
    """K_ref + a small sweep (0.5x, 2x), de-duplicated and >= 2."""
    ks = sorted({max(2, k_ref // 2), k_ref, 2 * k_ref})
    return ks


def _init_centers(red, K, seed):
    """Stream the FULL data through MiniBatchKMeans (spherical, partial_fit per
    chunk) to seed K unit-vector centers — full-data, memory-bounded, no subsample,
    and independent of Leiden."""
    from sklearn.cluster import MiniBatchKMeans
    n, d = red.shape
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, n_init=1,
                         batch_size=10000, max_no_improvement=None)
    for s in range(0, n, CHUNK):
        km.partial_fit(_l2_chunk(red, s, min(s + CHUNK, n)))
    C = km.cluster_centers_.astype(np.float64)
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    return C


# --- device: GPU (torch) accelerates the matmul-bound E-step when available ----
# The E-step cost is the matmul z @ mu^T over ALL 7.2M points x d x K, repeated
# every EM iter x every model — so it is delegated to the GPU. The tested numpy
# `rigor` primitives remain the CPU fallback (and what the unit tests exercise).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
_FORCE_CPU = os.environ.get("SOFTMIX_CPU", "").lower() in ("1", "true", "yes")
try:
    import torch
    _CUDA = (not _FORCE_CPU) and torch.cuda.is_available()
except Exception:
    torch = None
    _CUDA = False
_USE_GPU = _CUDA          # runtime decision: lowered if VRAM is scarce or on OOM
# Hold the WHOLE dataset (fp16) resident in VRAM if it fits: native1280 (~18 GB)
# is fit + assigned entirely on-GPU with NO re-streaming (large speedup);
# native4096 (~59 GB) exceeds the budget and is streamed chunk->GPU instead.
_VRAM_DATA_BUDGET = float(os.environ.get("SOFTMIX_VRAM_BUDGET_GB", "22")) * 1e9
# Streaming-GPU upload chunk: a 200k x 4096 fp32 chunk is ~3 GB; 50k keeps it
# ~0.8 GB so a partially-occupied GPU still copes.
GPU_CHUNK = int(os.environ.get("SOFTMIX_GPU_CHUNK", "50000"))


def _free_gb():
    try:
        return torch.cuda.mem_get_info()[0] / 1e9
    except Exception:
        return 0.0


def _maybe_preload_gpu(red):
    """Load the full L2-normed dataset into VRAM (fp16) if it fits, else None."""
    if not _USE_GPU:
        return None
    n, d = red.shape
    if n * d * 2 > _VRAM_DATA_BUDGET:
        logger.info(f"  data {n*d*2/1e9:.0f} GB > VRAM budget — streaming chunks to GPU.")
        return None
    g = torch.empty((n, d), dtype=torch.float16, device="cuda")
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        x = torch.as_tensor(np.asarray(red[s:e], dtype=np.float32), device="cuda")
        x /= x.norm(dim=1, keepdim=True).clamp_min(1e-12)
        g[s:e] = x.half()
    logger.info(f"  preloaded full data to VRAM: {n:,}x{d} fp16 ({n*d*2/1e9:.1f} GB)")
    return g


def _epoch(red, gpu_X, family, mus, kappas, var, log_w, record=False):
    """One full E-step pass over ALL points. Returns (n_k, sum_k, sumsq_k|None,
    total_ll) and, if record, also (label, top, second, entropy). GPU (torch) when
    available; otherwise the tested numpy rigor primitives."""
    n, d = red.shape
    K = mus.shape[0]
    if record:
        label = np.empty(n, np.int32); top = np.empty(n, np.float32)
        second = np.empty(n, np.float32); ent = np.empty(n, np.float32)

    if _USE_GPU:
        dev = "cuda"
        # Streaming path uploads chunks; preloaded path slices resident VRAM. Use the
        # smaller GPU chunk for streaming so a busy GPU does not OOM.
        step = CHUNK if gpu_X is not None else GPU_CHUNK
        mus_t = torch.as_tensor(mus, dtype=torch.float32, device=dev)
        logw_t = torch.as_tensor(log_w, dtype=torch.float32, device=dev)
        if family == "vmf":
            kap_t = torch.as_tensor(kappas, dtype=torch.float32, device=dev)
            ln_t = torch.as_tensor(rigor.log_vmf_normalizer(kappas, d),
                                   dtype=torch.float32, device=dev)
        else:
            iv = 1.0 / np.maximum(var, 1e-12)
            invvar_t = torch.as_tensor(iv, dtype=torch.float32, device=dev)
            mvar_t = torch.as_tensor(mus * iv, dtype=torch.float32, device=dev)
            gnorm_t = torch.as_tensor(-0.5 * np.sum(np.log(2 * np.pi * np.maximum(var, 1e-12)), 1),
                                      dtype=torch.float32, device=dev)
            mm_t = torch.as_tensor(np.sum(mus * mus * iv, 1), dtype=torch.float32, device=dev)
        n_k = torch.zeros(K, device=dev); sum_k = torch.zeros((K, d), device=dev)
        sumsq = torch.zeros((K, d), device=dev) if family == "gmm" else None
        total_ll = 0.0
        for s in range(0, n, step):
            e = min(s + step, n)
            if gpu_X is not None:
                X = gpu_X[s:e].float()
            else:
                X = torch.as_tensor(np.asarray(red[s:e], dtype=np.float32), device=dev)
                X /= X.norm(dim=1, keepdim=True).clamp_min(1e-12)
            if family == "vmf":
                logits = (X @ mus_t.T) * kap_t + logw_t + ln_t
            else:
                quad = (X * X) @ invvar_t.T - 2.0 * (X @ mvar_t.T) + mm_t
                logits = logw_t + gnorm_t - 0.5 * quad
            m, _ = logits.max(1, keepdim=True)
            ex = torch.exp(logits - m); ssum = ex.sum(1, keepdim=True); resp = ex / ssum
            total_ll += float((m.squeeze(1) + torch.log(ssum.squeeze(1))).sum().item())
            n_k += resp.sum(0); sum_k += resp.T @ X
            if family == "gmm":
                sumsq += resp.T @ (X * X)
            if record:
                t2 = torch.topk(resp, 2, dim=1).values
                rc = resp.clamp_min(1e-12)
                ent[s:e] = (-(rc * torch.log2(rc)).sum(1)).cpu().numpy()
                label[s:e] = resp.argmax(1).to(torch.int32).cpu().numpy()
                top[s:e] = t2[:, 0].cpu().numpy(); second[s:e] = t2[:, 1].cpu().numpy()
            del X, resp
        out = (n_k.cpu().numpy(), sum_k.cpu().numpy(),
               (sumsq.cpu().numpy() if sumsq is not None else None), total_ll)
    else:
        n_k = np.zeros(K); sum_k = np.zeros((K, d))
        sumsq = np.zeros((K, d)) if family == "gmm" else None
        total_ll = 0.0
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            X = _l2_chunk(red, s, e)
            if family == "vmf":
                resp, ll = rigor.vmf_estep(X, mus, kappas, log_w)
                nk, sk = rigor.mixture_mstep_accumulate(resp, X)
            else:
                resp, ll = rigor.gmm_diag_estep(X, mus, var, log_w)
                nk, sk, ssq = rigor.mixture_mstep_accumulate(resp, X, need_sumsq=True)
                sumsq += ssq
            n_k += nk; sum_k += sk; total_ll += float(ll.sum())
            if record:
                label[s:e] = resp.argmax(1).astype(np.int32)
                part = np.partition(resp, -2, axis=1)
                top[s:e] = part[:, -1]; second[s:e] = part[:, -2]
                ent[s:e] = rigor.assignment_entropy(resp)
            del X, resp
        out = (n_k, sum_k, sumsq, total_ll)
    return out + (label, top, second, ent) if record else out


def _em_fit(red, gpu_X, family, K, ckpt_path, seed, max_iter=25, tol=1e-4,
            input_fp=None):
    """Full-data EM for one (family, K), GPU-accelerated. Resumes from ckpt (npz).
    ``input_fp`` (B3): the inputs' stat fingerprint — recorded into the ckpt and
    verified on resume (legacy ckpts without one warn-and-proceed)."""
    n, d = red.shape
    if os.path.exists(ckpt_path):
        st = np.load(ckpt_path, allow_pickle=False)
        if input_fp is not None:
            recorded = str(st["input_fp"]) if "input_fp" in st.files else ""
            config.check_input_fingerprint(
                recorded, input_fp, f"s09c {family}K{K} EM checkpoint", log=logger,
                rebuild_hint=f"rm {ckpt_path}")
        if bool(st["converged"]):
            logger.info(f"  [{family}K{K}] CHECKPOINT converged params exist")
            return {k: st[k] for k in st.files}
        mus = st["mus"]; weights = st["weights"]
        kappas = st["kappas"] if "kappas" in st.files else None
        var = st["var"] if "var" in st.files else None
        start_iter = int(st["iter"]) + 1; prev_ll = float(st["loglik"])
        logger.info(f"  [{family}K{K}] resume EM at iter {start_iter}")
    else:
        logger.info(f"  [{family}K{K}] init centers (streaming k-means, full data)...")
        mus = _init_centers(red, K, seed)
        weights = np.full(K, 1.0 / K)
        kappas = np.full(K, 50.0) if family == "vmf" else None
        var = np.full((K, d), 0.1) if family == "gmm" else None
        start_iter, prev_ll = 0, -np.inf

    for it in range(start_iter, max_iter):
        t0 = time.time()
        log_w = np.log(np.maximum(weights, 1e-12))
        n_k, sum_k, sumsq_k, total_ll = _epoch(red, gpu_X, family, mus, kappas, var, log_w)
        if family == "vmf":
            weights, mus, kappas = rigor.vmf_mstep_finalize(n_k, sum_k, d)
        else:
            weights, mus, var = rigor.gmm_diag_mstep_finalize(n_k, sum_k, sumsq_k)
        mean_ll = total_ll / n
        logger.info(f"  [{family}K{K}] iter {it}: mean_loglik={mean_ll:.5f} "
                    f"({(time.time()-t0)/60:.1f} min, dev={'gpu' if _USE_GPU else 'cpu'})")
        converged = abs(mean_ll - prev_ll) < tol
        prev_ll = mean_ll
        save = {"mus": mus, "weights": weights, "iter": np.int64(it),
                "loglik": np.float64(mean_ll), "converged": bool(converged)}
        if input_fp is not None:
            save["input_fp"] = np.str_(input_fp)
        save["kappas" if family == "vmf" else "var"] = kappas if family == "vmf" else var
        np.savez(ckpt_path + ".tmp.npz", **save)
        os.replace(ckpt_path + ".tmp.npz", ckpt_path)
        if converged:
            logger.info(f"  [{family}K{K}] converged at iter {it}")
            break
        gc.collect()
    return np.load(ckpt_path, allow_pickle=False)


def _assign(red, gpu_X, family, params, assign_path, input_fp=None):
    """One E-step pass over ALL points -> argmax label, top & 2nd responsibility,
    entropy (GPU-accelerated). Cached at ``assign_path`` (npz); ``input_fp`` (B3)
    is recorded + verified like the EM checkpoint."""
    if os.path.exists(assign_path):
        st = np.load(assign_path)
        if input_fp is not None:
            recorded = str(st["input_fp"]) if "input_fp" in st.files else ""
            config.check_input_fingerprint(
                recorded, input_fp, f"s09c assignment cache {os.path.basename(assign_path)}",
                log=logger, rebuild_hint=f"rm {assign_path}")
        return st["label"], st["top"], st["second"], st["entropy"]
    mus = params["mus"]; log_w = np.log(np.maximum(params["weights"], 1e-12))
    kappas = params["kappas"] if family == "vmf" else None
    var = params["var"] if family == "gmm" else None
    _, _, _, _, label, top, second, entropy = _epoch(
        red, gpu_X, family, mus, kappas, var, log_w, record=True)
    save = dict(label=label, top=top, second=second, entropy=entropy)
    if input_fp is not None:
        save["input_fp"] = np.str_(input_fp)
    np.savez(assign_path + ".tmp.npz", **save)
    os.replace(assign_path + ".tmp.npz", assign_path)
    return label, top, second, entropy


# Match s07h so the two steps share ONE ambiguity notion (audit F4).
CALIBRATION_TEMPERATURE = 0.1


def _calibrated_ambiguity(red, gpu_X, mus, temperature=CALIBRATION_TEMPERATURE):
    """Temperature-calibrated soft-assignment ambiguity over the fitted component
    DIRECTIONS: responsibilities = softmax(cos(z, mu)/temperature) — the SAME notion
    s07h uses.

    Why (audit F4): the raw EM responsibilities (and hence ``frac_ambiguous_top_lt_0.5``
    / ``mean_entropy_bits``) SATURATE in high dimension — the Banerjee vMF kappa scales
    like d (kappa ≈ hundreds–thousands at d=4096), and the diagonal Gaussian has per-dim
    variance ~1/d, so responsibilities collapse to ~1 regardless of real separation.
    "~0% ambiguous" therefore measures the estimator concentrating in high-D, NOT the
    geometry, and it contradicts s07h's calibrated ~95% ambiguous on the same points.
    This pass deliberately discards the EM kappa/variance and uses a FIXED temperature.

    One streamed E-step; reuses ``_epoch`` with uniform kappa=1/temperature and uniform
    weights — the equal per-component normalizer/weight constants cancel in the softmax,
    so the result is exactly softmax(cos/temperature). Returns (frac_ambiguous, mean_entropy_bits)."""
    mus = np.asarray(mus, dtype=np.float64)
    mus_u = (mus / np.maximum(np.linalg.norm(mus, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    K = mus_u.shape[0]
    kap = np.full(K, 1.0 / max(temperature, 1e-6), dtype=np.float64)
    logw = np.zeros(K, dtype=np.float64)
    _, _, _, _, _label, top, _second, ent = _epoch(
        red, gpu_X, "vmf", mus_u, kap, None, logw, record=True)
    return float(np.mean(top < 0.5)), float(ent.mean())


def run(tag=None, seed=None, max_iter=25, calibrate_ambiguity=True):
    seed = config.RANDOM_STATE if seed is None else seed
    tag = tag or config.active_reduction_tag()
    input_fp = _input_fingerprint(tag)
    out_parquet = config.softmix_pointwise_path(tag)
    if os.path.exists(out_parquet):
        # B3: the parquet short-circuit verifies the inputs' fingerprint via its
        # sidecar (legacy = no sidecar -> warn-and-proceed; mismatch = raise).
        side = out_parquet + ".inputs.json"
        recorded = ""
        if os.path.exists(side):
            import json as _json
            with open(side) as f:
                recorded = (_json.load(f) or {}).get("input_fingerprint", "")
        if input_fp is not None:
            config.check_input_fingerprint(
                recorded, input_fp, f"s09c pointwise parquet {out_parquet}",
                log=logger, rebuild_hint=f"rm {out_parquet} {side} + the "
                f"softmix_*_{tag}_params/assign npz caches")
        logger.info(f"[CHECKPOINT] soft-mixture labels already exist: {out_parquet}")
        return

    logger.info("=" * 60)
    logger.info(f"STEP 9c: Soft-Mixture Paradigm (tag={tag})")
    logger.info("=" * 60)
    t0 = time.time()

    k_ref = _kref_for_tag(tag)
    if k_ref is None:
        logger.error(f"  reference Leiden labels missing for tag '{tag}' (run s06). Abort.")
        return
    ks = _model_ks(k_ref)
    logger.info(f"  K_ref={k_ref}; fitting families {FAMILIES} at K in {ks} (full-data EM)")

    red = config.load_reduced(tag, mode="r")
    n, d = red.shape

    # Free-VRAM gate: only use the GPU if enough is actually free RIGHT NOW (another
    # process may be holding the card). Otherwise run on CPU rather than OOM. ~6 GB
    # covers the streaming chunk + params + scratch.
    global _USE_GPU
    if _CUDA:
        free = _free_gb()
        _USE_GPU = free > 6.0
        if not _USE_GPU:
            logger.warning(f"  GPU has only {free:.1f} GB free (<6) — using CPU to avoid OOM.")
    logger.info(f"  RAW reduced memmap: {red.shape} ({red.dtype}); "
                f"device={'GPU (torch)' if _USE_GPU else 'CPU (numpy/rigor)'}")

    # Preload the whole dataset to VRAM ONCE (reused across all 6 models) if it
    # fits the budget — native1280 does, native4096 streams.
    gpu_X = _maybe_preload_gpu(red)

    manifest = pd.read_parquet(config.manifest_path(), columns=["image_id"])
    ref_leiden = np.load(config.leiden_labels_path_tag(
        tag, config.REF_K, config.REF_GRAPH, config.REF_RES, config.REF_SEED))

    columns = {}
    summary, contingency = [], []
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    for family in FAMILIES:
        for K in ks:
            base = f"{family}_K{K}"
            ckpt = os.path.join(config.OUTPUT_DIR, f"softmix_{base}_{tag}_params.npz")
            assign = os.path.join(config.OUTPUT_DIR, f"softmix_{base}_{tag}_assign.npz")
            logger.info(f"\n--- fitting {base} ---")
            try:
                params = _em_fit(red, gpu_X, family, K, ckpt, seed, max_iter=max_iter,
                                 input_fp=input_fp)
                label, top, second, entropy = _assign(red, gpu_X, family, params, assign,
                                                      input_fp=input_fp)
            except (torch.cuda.OutOfMemoryError if torch is not None else RuntimeError) as ex:
                # GPU contention mid-run: drop to CPU for the rest and retry this model.
                logger.warning(f"  [{base}] CUDA OOM ({ex}) — falling back to CPU.")
                _USE_GPU = False
                if torch is not None:
                    del gpu_X; gpu_X = None; torch.cuda.empty_cache()
                # remove any half-written checkpoints so the retry recomputes cleanly
                for p in (ckpt, assign):
                    if os.path.exists(p):
                        os.remove(p)
                params = _em_fit(red, None, family, K, ckpt, seed, max_iter=max_iter,
                                 input_fp=input_fp)
                label, top, second, entropy = _assign(red, None, family, params, assign,
                                                      input_fp=input_fp)

            columns[f"{base}_label"] = label
            columns[f"{base}_top"] = top
            columns[f"{base}_second"] = second
            columns[f"{base}_entropy"] = entropy

            ari = float(adjusted_rand_score(ref_leiden, label))
            nmi = float(normalized_mutual_info_score(ref_leiden, label))
            frac_ambig = float(np.mean(top < 0.5))
            # F4: the EM-responsibility ambiguity above is a high-D concentration
            # ARTIFACT (kappa ~ d saturates responsibilities). Compute a calibrated,
            # s07h-consistent ambiguity from the component directions at a fixed
            # temperature, and flag the raw number so it is never headlined.
            rep_kappa = float(np.max(params["kappas"])) if family == "vmf" else None
            calib_frac, calib_ent = ((None, None) if not calibrate_ambiguity
                                     else _calibrated_ambiguity(red, gpu_X, params["mus"]))
            summary.append({
                "model": base, "family": family, "K": K, "k_ref": k_ref,
                "mean_entropy_bits": float(entropy.mean()),
                "frac_ambiguous_top_lt_0.5": frac_ambig,
                "raw_ambiguity_is_highd_artifact": True,
                "data_dim": int(red.shape[1]),
                "representative_kappa": rep_kappa,
                "frac_ambiguous_calibrated": calib_frac,
                "mean_entropy_calibrated_bits": calib_ent,
                "calibration_temperature": CALIBRATION_TEMPERATURE,
                "mean_loglik": float(params["loglik"]),
                "ari_vs_ref_leiden": ari, "nmi_vs_ref_leiden": nmi,
                "n_components_used": int(np.unique(label).size),
            })
            contingency.append({"model": base, "ari": ari, "nmi": nmi,
                                "leiden_k": config.REF_K})
            _cal = f", calibrated {calib_frac*100:.1f}% ambiguous (T={CALIBRATION_TEMPERATURE})" \
                if calib_frac is not None else ""
            logger.info(f"  [{base}] ARI vs Leiden={ari:.4f}, NMI={nmi:.4f}, "
                        f"mean entropy={entropy.mean():.3f} bits, "
                        f"{frac_ambig*100:.1f}% RAW-ambiguous (top<0.5; high-D ARTIFACT){_cal}")

    df = manifest.copy()
    for c, v in columns.items():
        df[c] = v
    df.to_parquet(out_parquet + ".tmp", index=False)
    os.replace(out_parquet + ".tmp", out_parquet)
    if input_fp is not None:
        import json as _json
        with open(out_parquet + ".inputs.json", "w") as f:
            _json.dump({"input_fingerprint": input_fp,
                        "inputs": "normed mmap + shape sidecar + ref Leiden labels",
                        "rule": "B3/D16: stat fingerprint verified on resume"}, f,
                       indent=2)
    logger.info(f"\nSoft-mixture pointwise labels saved: {out_parquet}")

    pd.DataFrame(summary).to_csv(config.softmix_summary_path(tag), index=False)
    pd.DataFrame(contingency).to_csv(config.softmix_vs_leiden_path(tag), index=False)
    logger.info(f"Summary saved: {config.softmix_summary_path(tag)}")
    logger.info(f"\nSoft-mixture paradigm complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="reduction tag (default: active, e.g. native4096)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--no-calibrated-ambiguity", action="store_true",
                    help="skip the temperature-calibrated ambiguity pass (one extra "
                         "full-data E-step per model)")
    args = ap.parse_args()
    run(tag=args.tag, seed=args.seed, max_iter=args.max_iter,
        calibrate_ambiguity=not args.no_calibrated_ambiguity)
