#!/usr/bin/env python
"""sae_fitpath — the hardened real-data fit path for interrogation/sae.py
(D11 build-out; spec v2/design_sae_crossmodel.md §2/§4).

Provides what the skeleton lacked:
  * train_selector(variant): dedup-collapsed + exclusion-listed keep-mask over
    the manifest, built from the REGISTERED v2_dedup/selector.py primitives
    (10 m cell + phash, keep lowest image_uid) and the exclusion parquets the
    registered selector_report.json cites. The corpus-wide content gate
    remains a REGISTERED OPEN CAVEAT (criteria yaml) — recorded in provenance,
    never silently assumed.
  * spatial_split(): held-out 5 km-block eval split (i.i.d. rows are leaky
    under spatial autocorrelation — bidir audit lesson).
  * fit_streaming(): block-shuffled mmap streaming with a RAM shuffle buffer,
    periodic checkpoints {params, optimizer, step, rng} and resume — the
    display-GPU watchdog rule makes an uncheckpointed multi-hour fit on GPU 0
    a guaranteed loss.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_GP = os.path.dirname(_HERE)
for _p in (_GP,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v2_dedup.selector import dedup_rows, load_exclusion_list  # registered

try:
    from . import io as iio
except ImportError:  # pragma: no cover
    import importlib
    iio = importlib.import_module("interrogation.io")


def _log(m):
    print(f"[sae-fitpath] {m}", flush=True)


# ---------------------------------------------------------------------------
# Train selector (dedup + exclusions; content gate = registered open caveat)
# ---------------------------------------------------------------------------
def train_selector(variant: str, force: bool = False):
    """Boolean keep-mask over the variant manifest rows. Cached npy +
    provenance json under <outputs>/interrogation/."""
    import pandas as pd
    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    mask_path = os.path.join(d, "sae_train_selector.npy")
    prov_path = mask_path.replace(".npy", ".provenance.json")
    if os.path.exists(mask_path) and not force:
        return np.load(mask_path), json.load(open(prov_path))

    rep_path = os.path.join(iio.out_dir(variant), "dedup",
                            "selector_report.json")
    if not os.path.exists(rep_path):
        # Partner backbones: dedup + content gate are IMAGE-level decisions
        # (functions of image_uid: phash, 10 m cell, exclusion lists, gate
        # score) — variant-invariant by construction. Inherit the 7B keep-set
        # by uid JOIN against this variant's own manifest order (positional
        # inheritance is forbidden; uid is the registered cross-variant key).
        if variant != "7b_v2":
            base_mask, base_prov = train_selector("7b_v2")
            base_uids = iio.manifest_cols(("image_uid",), "7b_v2")[
                "image_uid"].to_numpy()
            kept_uids = set(base_uids[base_mask])
            uids_v = iio.manifest_cols(("image_uid",), variant)[
                "image_uid"].to_numpy()
            mask = np.fromiter((u in kept_uids for u in uids_v),
                               dtype=bool, count=len(uids_v))
            prov = {"variant": variant, "n_manifest": int(len(uids_v)),
                    "inherited_from": "7b_v2 (image-level decisions are "
                                      "variant-invariant; uid join)",
                    "base_provenance": base_prov,
                    "n_kept": int(mask.sum())}
            np.save(mask_path, mask)
            with open(prov_path, "w") as f:
                json.dump(prov, f, indent=1)
            _log(f"selector[{variant}]: inherited {prov['n_kept']:,}/"
                 f"{len(uids_v):,} via uid join from 7b_v2")
            return mask, prov
        raise FileNotFoundError(
            f"no registered dedup selector_report.json for {variant} — the "
            f"train selector inherits its exclusion lists; refusing to guess")
    reg = json.load(open(rep_path))

    cols = ["image_uid", "lv95_easting", "lv95_northing", "pano_id",
            "is_zero_vector", "is_low_norm"]
    sub = iio.manifest_cols(cols, variant).copy()
    n = len(sub)
    sub["_row"] = np.arange(n)
    gate_path = ("/home/jubooz/landscape_signatures/v2_data/curation/"
                 "corpuswide_gate/corpuswide_content_gate.parquet")
    prov = {"variant": variant, "n_manifest": n,
            "registered_report": rep_path,
            "content_gate": f"corpus-wide gate APPLIED (tau=0.20, user "
                            f"montage review 2026-08-23): {gate_path}"}

    ok = ~(sub.is_zero_vector.astype(bool) | sub.is_low_norm.astype(bool))
    prov["dropped_zero_or_lownorm"] = int((~ok).sum())
    sub = sub[ok]

    excl_reports = []
    for e in reg.get("exclusion_lists", []):
        excluded, erep = load_exclusion_list(e["parquet"], sub.image_uid)
        sub = sub[~sub.image_uid.isin(excluded)]
        excl_reports.append(erep)
    prov["exclusion_lists"] = excl_reports
    # corpus-wide content gate AFTER the exclusion-list validation (the gate
    # supersets the subset exclusions; applying it first breaks their
    # exists-in-manifest check)
    g = pd.read_parquet(gate_path, columns=["row_key", "gate_exclude"])
    bad = set(g.loc[g.gate_exclude, "row_key"])
    before = len(sub)
    sub = sub[~sub.image_uid.isin(bad)]
    prov["dropped_content_gate"] = before - len(sub)

    ph = reg.get("phash_sidecar")
    use_phash = bool(ph) and os.path.exists(ph)
    if use_phash:
        phdf = pd.read_parquet(ph, columns=["image_uid", "phash"])
        sub = sub.merge(phdf, on="image_uid", how="left")
    kept, counts = dedup_rows(sub, use_phash=use_phash)
    prov["dedup_counts"] = counts
    prov["use_phash"] = use_phash

    mask = np.zeros(n, dtype=bool)
    mask[kept["_row"].to_numpy()] = True
    prov["n_kept"] = int(mask.sum())
    np.save(mask_path, mask)
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=1)
    _log(f"selector: {prov['n_kept']:,}/{n:,} rows kept -> {mask_path}")
    return mask, prov


# ---------------------------------------------------------------------------
# Spatial-block eval split (5 km; seeded)
# ---------------------------------------------------------------------------
def spatial_split(variant: str, keep_mask: np.ndarray, block_m: float = 5000.0,
                  frac: float = 0.05, seed: int = 0):
    xy = iio.lv95(variant)
    keep_idx = np.nonzero(keep_mask)[0]
    bx = np.floor(xy[keep_idx, 0] / block_m).astype(np.int64)
    by = np.floor(xy[keep_idx, 1] / block_m).astype(np.int64)
    blocks = (bx << 32) | (by & 0xFFFFFFFF)
    uniq = np.unique(blocks)
    rng = np.random.default_rng(seed)
    n_eval = max(1, int(len(uniq) * frac))
    eval_blocks = set(rng.choice(uniq, size=n_eval, replace=False).tolist())
    is_eval = np.isin(blocks, list(eval_blocks))
    return keep_idx[~is_eval], keep_idx[is_eval]


# ---------------------------------------------------------------------------
# Block-shuffled streaming with RAM buffer
# ---------------------------------------------------------------------------
def stream_rows(variant: str, idx: np.ndarray, chunk: int = 8192,
                buffer_chunks: int = 16, seed: int = 0, epoch: int = 0):
    """Yield float32 row blocks: contiguous chunks of the SORTED index
    (sequential-ish mmap reads), chunk order shuffled per epoch, rows
    re-shuffled inside a RAM buffer of `buffer_chunks` chunks."""
    rng = np.random.default_rng(seed + 1009 * epoch)
    idx = np.sort(idx)
    starts = np.arange(0, len(idx), chunk)
    rng.shuffle(starts)
    buf = []
    for s in starts:
        rows = iio.load_rows(variant, idx[s:s + chunk])
        buf.append(rows)
        if len(buf) >= buffer_chunks:
            allb = np.concatenate(buf, 0)
            perm = rng.permutation(len(allb))
            for t in range(0, len(allb), chunk):
                yield allb[perm[t:t + chunk]]
            buf = []
    if buf:
        allb = np.concatenate(buf, 0)
        perm = rng.permutation(len(allb))
        for t in range(0, len(allb), chunk):
            yield allb[perm[t:t + chunk]]


# ---------------------------------------------------------------------------
# Streaming fit with checkpoint/resume
# ---------------------------------------------------------------------------
def fit_streaming(variant: str, train_idx, eval_idx, dict_size: int, k: int,
                  epochs: int = 2, batch: int = 8192, lr: float = 1e-3,
                  seed: int = 0, device: str = "cpu", matryoshka: bool = True,
                  ckpt_path: str | None = None, ckpt_every: int = 2000,
                  max_steps: int | None = None, verbose: bool = True):
    """The §4 real-data trainer. Returns (params, report). Resumes from
    ckpt_path when present; checkpoint carries params+optimizer+step+rng."""
    import torch
    from interrogation import sae as _sae
    build_sae, sae_encode = _sae.build_sae, _sae.sae_encode
    sae_decode, _renorm_decoder = _sae.sae_decode, _sae._renorm_decoder
    _resample_dead = _sae._resample_dead

    d_in = iio.embeddings_shape(variant)[1]
    p = build_sae(d_in, dict_size, k, seed=seed, device=device)
    opt = torch.optim.Adam([p["W_enc"], p["b_enc"], p["W_dec"], p["b_dec"]],
                           lr=lr)
    step0, ep0 = 0, 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        for kk in ("W_enc", "b_enc", "W_dec", "b_dec"):
            with torch.no_grad():
                p[kk].copy_(ck["params"][kk])
        opt.load_state_dict(ck["opt"])
        step0, ep0 = ck["step"], ck["epoch"]
        resumed_thresh = ck.get("thresh_ema")
        # F18 (2026-09-17, research-standards review): the optimizer state carries the learning rate of the run that
        # wrote the checkpoint, and the warm-up branch below only sets param_group["lr"] while step < 400 — so on any
        # resume past warm-up the caller's `lr` was silently ignored (the registered cooldown at lr/3, lr/10 trained at
        # the checkpoint's rate). Past warm-up the caller's rate is applied here, once, at resume.
        if step0 >= 400:
            for gp in opt.param_groups:
                gp["lr"] = lr
        _log(f"resumed from {ckpt_path} at step {step0} (epoch {ep0}); lr set to {opt.param_groups[0]['lr']:.6g}")
    rng = np.random.default_rng(seed)
    thresh_ema = resumed_thresh if ckpt_path and os.path.exists(ckpt_path) else None   # F18b: the restored EMA was overwritten one line later
    act_counts = torch.zeros(dict_size, device=device)
    prefixes = (_sae._matryoshka_prefixes(dict_size) if matryoshka
                else [dict_size])
    step = step0
    resample_every = 400
    last_xb = None
    for ep in range(ep0, epochs):
        for xb_np in stream_rows(variant, train_idx, chunk=batch, seed=seed,
                                 epoch=ep):
            xb = torch.from_numpy(np.ascontiguousarray(
                xb_np, dtype=np.float32)).to(device)
            if step == 0:
                with torch.no_grad():
                    p["b_dec"].copy_(xb.mean(0))
            # 2026-08-23 frontier recipe (mirrors fit_sae): BatchTopK global
            # selection + Matryoshka-on-batch-selection + AuxK dead-latent
            # loss + LR warmup + decoder-parallel gradient projection.
            pre = torch.relu((xb - p["b_dec"]) @ p["W_enc"] + p["b_enc"])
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
            loss = 0.0
            for m in prefixes:
                zm = z if m == dict_size else torch.cat(
                    [z[:, :m], torch.zeros_like(z[:, m:])], dim=1)
                loss = loss + ((sae_decode(p, zm) - xb) ** 2).mean()
            loss = loss / len(prefixes)
            with torch.no_grad():
                act_counts += (z > 0).sum(0)
                dead_mask = act_counts == 0
            if step > 400 and bool(dead_mask.any()):
                resid = (xb - sae_decode(p, z)).detach()
                pre_dead = pre * dead_mask.float()
                ka = min(512, int(dead_mask.sum()))
                dv, di = torch.topk(pre_dead, ka, dim=1)
                za = torch.zeros_like(pre)
                za.scatter_(1, di, dv)
                loss = loss + (1.0 / 32) * ((za @ p["W_dec"] - resid) ** 2).mean()
            opt.zero_grad(); loss.backward()
            with torch.no_grad():
                if p["W_dec"].grad is not None:
                    g, dd = p["W_dec"].grad, p["W_dec"]
                    g -= (g * dd).sum(1, keepdim=True) * dd
            if step < 400:
                for gp in opt.param_groups:
                    gp["lr"] = lr * (0.1 + 0.9 * step / 400)
            elif step == 400:
                for gp in opt.param_groups:
                    gp["lr"] = lr
            opt.step()
            _renorm_decoder(p)
            step += 1
            last_xb = xb
            if step % resample_every == 0:
                act_counts.zero_()
            if ckpt_path and step % ckpt_every == 0:
                torch.save({"params": {kk: p[kk].detach().cpu()
                                       for kk in ("W_enc", "b_enc",
                                                  "W_dec", "b_dec")},
                            "opt": opt.state_dict(), "step": step,
                            "thresh_ema": thresh_ema,
                            "epoch": ep}, ckpt_path + ".tmp")
                os.replace(ckpt_path + ".tmp", ckpt_path)
            if max_steps and step - step0 >= max_steps:
                break
            if verbose and step % 500 == 0:
                _log(f"step {step} loss={float(loss):.5f}")
        if max_steps and step - step0 >= max_steps:
            break
    if ckpt_path:  # final checkpoint — a finished fit is always resumable
        import torch as _t
        _t.save({"params": {kk: p[kk].detach().cpu()
                            for kk in ("W_enc", "b_enc", "W_dec", "b_dec")},
                 "opt": opt.state_dict(), "step": step, "epoch": epochs,
                 "thresh_ema": thresh_ema},
                ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    # held-out spatial-block eval (sampled)
    ev = eval_idx if len(eval_idx) <= 200_000 else np.sort(
        np.random.default_rng(seed).choice(eval_idx, 200_000, replace=False))
    errs = tot = 0.0
    with torch.no_grad():
        mu = None
        # eval batch scales inversely with dict width: 8192 x 131072 fp32
        # pre-acts = 8 GB and OOM'd the anchor's final eval (2026-08-27);
        # the fit itself was complete — only this pass failed.
        eb = max(1024, (8192 * 32768) // max(dict_size, 1))
        for s in range(0, len(ev), eb):
            xb = torch.from_numpy(iio.load_rows(variant, ev[s:s + eb])
                                  ).to(device)
            if mu is None:
                mu = xb.mean(0)
            errs += float(((sae_decode(p, sae_encode(p, xb)) - xb) ** 2).sum())
            tot += float(((xb - mu) ** 2).sum())
        counts = torch.zeros(dict_size, device=device)
        for s in range(0, min(len(ev), 65536), eb):
            xb = torch.from_numpy(iio.load_rows(variant, ev[s:s + eb])
                                  ).to(device)
            counts += (sae_encode(p, xb) > 0).sum(0)
    p["_meta"]["selector"] = "batchtopk"
    p["_meta"]["thresh_ema"] = thresh_ema
    report = {"variant": variant, "dict_size": dict_size, "k": k,
              "selector": "batchtopk", "thresh_ema": thresh_ema,
              "lr": lr, "lr_effective": float(opt.param_groups[0]["lr"]), "epochs_done": epochs, "steps": step,
              "n_train": int(len(train_idx)), "n_eval": int(len(ev)),
              "eval_fvu_spatial_holdout": errs / max(tot, 1e-12),
              "dead_frac_eval": float((counts == 0).float().mean()),
              "matryoshka": bool(matryoshka), "seed": seed,
              "split": "spatial_block_5km_frac0.05"}
    return p, report
