"""Field-evaluation deliverables: judge the TRAINED field in landscape terms.

The §6.3 probe (eval_field) is a model-light kNN-KDE gate. This script evaluates
the model-native quantities the project actually promises (overview.md §6) on
held-out spatial blocks, using the MDN density head directly — it is exactly
evaluable, so no estimator proxy is needed:

1. **MDN-native conditional−prior gain** (nats). log p_MDN(true loc | image)
   minus a coverage-prior KDE at the same location, BOTH in the per-m² measure
   (the MDN lives in normed coords; the Jacobian log(E_HALF*N_HALF) converts).
   With a hedge component the density is self-bounded — no post-hoc floor.
2. **Localization error of the density mode**: distance from the grid-argmax of
   p(location|image) to the true location; median/mean km + P(err < 5/10/25/50 km).
3. **HPD calibration**: for each query, the highest-posterior-density mass u
   needed to cover the true location. Calibrated density => u ~ Uniform(0,1);
   we report coverage at nominal 50%/90% and the mean |ECDF(u) − u|.
4. **Density spread vs measured localizability** (WS2a): Spearman between
   `mdn_spread_proxy` and s15 `localizability_corrected_k100` over the queries
   (expected NEGATIVE: highly localizable images -> tight densities).
5. **Edge survival of the learned map** (WS2b): Spearman between the z_ctx
   grid's local speed ||Δz_ctx||/Δx and the cell-averaged measured perceptual
   gradient field, CH-wide (does the trained map keep the measured edges?).
6. **Example heatmaps**: log p(location|image) over CH for the best / median /
   worst-gain queries (+ random), true location and mode marked. PNGs.

Read-only on all pipeline artifacts; writes <out>.json / <out>.md / PNGs.

Usage::

    conda run -n baukultur_vpr python -m bidirectional_model.eval_field_deliverables \
        --ckpt bidirectional_model/checkpoints/phase4_field/best_val_nll.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import data as _data
from .eval_field import _gather_embeddings, _load_sources, _prior_logp
from .loss import mdn_spread_proxy
from .model import MDNParams

LN2 = math.log(2.0)


@dataclass
class DeliverablesConfig:
    ckpt: str = "bidirectional_model/checkpoints/phase4_field/best_val_nll.pt"
    n_query: int = 5_000
    n_prior: int = 30_000
    bandwidth_m: float = 5_000.0   # prior-KDE bandwidth (matches the §6.3 probe)
    grid_m: float = 2_000.0        # CH grid for mode/calibration/heatmaps
    grid_chunk: int = 8            # queries per grid-density GPU block
    val_fraction: float = 0.02
    split_block_m: float = 2000.0
    split_buffer_m: float = 1000.0
    n_heatmaps: int = 6
    min_cell_images: int = 20      # edge-survival: min images per cell
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out: str = "bidirectional_model/eval/deliverables/field_deliverables"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------
def _grid_axes(grid_m: float) -> tuple[np.ndarray, np.ndarray]:
    gp = _data.gp_config
    east = np.arange(gp.MIN_EASTING, gp.MAX_EASTING + 1.0, grid_m)
    north = np.arange(gp.MIN_NORTHING, gp.MAX_NORTHING + 1.0, grid_m)
    return east, north


def _grid_normed(east: np.ndarray, north: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    gp = _data.gp_config
    e_mid, e_half = 0.5 * (gp.MIN_EASTING + gp.MAX_EASTING), 0.5 * (gp.MAX_EASTING - gp.MIN_EASTING)
    n_mid, n_half = 0.5 * (gp.MIN_NORTHING + gp.MAX_NORTHING), 0.5 * (gp.MAX_NORTHING - gp.MIN_NORTHING)
    EE, NN = np.meshgrid(east, north, indexing="xy")  # (rows=len(north), cols=len(east))
    normed = np.stack(
        [(EE.ravel() - e_mid) / e_half, (NN.ravel() - n_mid) / n_half], axis=1
    ).astype(np.float32)
    return normed, EE.shape


def _true_cell_index(
    lv95: np.ndarray, east: np.ndarray, north: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    col = np.clip(np.searchsorted(east, lv95[:, 0], side="right") - 1, 0, shape[1] - 1)
    row = np.clip(np.searchsorted(north, lv95[:, 1], side="right") - 1, 0, shape[0] - 1)
    return row * shape[1] + col


@torch.no_grad()
def _mdn_logprob_over_grid(
    params: MDNParams,
    grid_normed: np.ndarray,
    *,
    device: str,
    chunk: int,
) -> np.ndarray:
    """(Q, G) log-density of every query's mixture at every grid cell (normed measure)."""
    dev = torch.device(device)
    G = torch.as_tensor(grid_normed, device=dev, dtype=torch.float32)  # (G, 2)
    Q = params.logits.shape[0]
    out = np.empty((Q, G.shape[0]), dtype=np.float32)
    for s in range(0, Q, chunk):
        e = min(s + chunk, Q)
        mix = torch.distributions.Categorical(
            logits=params.logits[s:e].to(dev).unsqueeze(1)  # (c, 1, K)
        )
        comp = torch.distributions.MultivariateNormal(
            loc=params.means[s:e].to(dev).unsqueeze(1),          # (c, 1, K, 2)
            scale_tril=params.scale_tril[s:e].to(dev).unsqueeze(1),
        )
        gmm = torch.distributions.MixtureSameFamily(mix, comp)
        lp = gmm.log_prob(G.unsqueeze(0).expand(e - s, -1, -1))  # (c, G)
        out[s:e] = lp.float().cpu().numpy()
    return out


def _hpd_coverage_quantiles(logp_grid: np.ndarray, true_cell: np.ndarray) -> np.ndarray:
    """Per query: the smallest HPD mass that covers the true cell.

    Normalizes the density over the grid (mass outside CH is negligible for a
    field over Switzerland), sorts cells by density descending and accumulates
    until the true cell is included. Calibrated density => result ~ U(0, 1).
    """
    Q = logp_grid.shape[0]
    u = np.empty(Q, dtype=np.float64)
    for i in range(Q):
        lp = logp_grid[i].astype(np.float64)
        lp -= lp.max()
        p = np.exp(lp)
        p /= p.sum()
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        pos = np.nonzero(order == true_cell[i])[0][0]
        u[i] = csum[pos]
    return u


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(cfg: DeliverablesConfig) -> dict:
    from scipy.stats import spearmanr

    from .inference import (
        encode_coords_only,
        image_location_density,
        load_model_from_checkpoint,
    )
    from .train import spatial_block_split

    t0 = time.time()
    print(f"[deliverables] config: {json.dumps(cfg.to_dict(), indent=2)}")
    gp = _data.gp_config
    e_half = 0.5 * (gp.MAX_EASTING - gp.MIN_EASTING)
    n_half = 0.5 * (gp.MAX_NORTHING - gp.MIN_NORTHING)
    log_jac = math.log(e_half * n_half)  # normed-measure -> per-m² measure

    src = _load_sources(want_labes=False)
    train_idx, val_idx = spatial_block_split(
        src.burst_keys, src.lv95_xy, cfg.val_fraction,
        block_m=cfg.split_block_m, buffer_m=cfg.split_buffer_m, seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed)
    q_idx = np.sort(rng.choice(val_idx, size=min(cfg.n_query, len(val_idx)), replace=False))
    prior_pos = rng.choice(len(train_idx), size=min(cfg.n_prior, len(train_idx)), replace=False)
    prior_lv95 = src.lv95_xy[train_idx[prior_pos]]
    q_lv95 = src.lv95_xy[q_idx]
    q_norm = src.norm_xy[q_idx]
    print(f"[deliverables] queries={len(q_idx):,} prior={len(prior_lv95):,} "
          f"({time.time()-t0:.1f}s)")

    model, _spec, payload = load_model_from_checkpoint(cfg.ckpt, map_location=cfg.device)
    if model.density_head is None:
        raise RuntimeError(f"{cfg.ckpt} has no density head — deliverables need the MDN")
    step = payload.get("step")
    hedged = bool(getattr(model.density_head, "hedge", False))
    print(f"[deliverables] checkpoint step={step} hedge={hedged}")

    q_raw = _gather_embeddings(src.embeddings, q_idx)
    params = image_location_density(model, q_raw, batch_size=1024, device=cfg.device)

    # ---- 1. MDN-native conditional − prior gain (per-m² measure) ----
    from .loss import mdn_log_prob

    cond_norm = mdn_log_prob(params, torch.as_tensor(q_norm)).numpy()
    cond_m2 = cond_norm - log_jac
    prior_m2 = _prior_logp(q_lv95, prior_lv95, cfg.bandwidth_m, device=cfg.device)
    gain = cond_m2 - prior_m2
    headline = {
        "mean_gain_nats": float(np.mean(gain)),
        "median_gain_nats": float(np.median(gain)),
        "frac_queries_positive_gain": float((gain > 0).mean()),
        "gain_quantiles_nats": {
            f"p{q:02d}": float(np.percentile(gain, q)) for q in (5, 25, 75, 95)
        },
        "hedged_density": hedged,
        "note": "exact MDN density vs coverage-prior KDE, both per-m²; no kNN proxy, no floor",
    }
    print(f"[deliverables] MDN gain: mean {headline['mean_gain_nats']:+.3f} nats, "
          f"median {headline['median_gain_nats']:+.3f}, "
          f"{headline['frac_queries_positive_gain']*100:.1f}% positive")

    # ---- 2 + 3. Grid pass: mode error + HPD calibration ----
    east, north = _grid_axes(cfg.grid_m)
    grid_normed, shape = _grid_normed(east, north)
    t1 = time.time()
    logp_grid = _mdn_logprob_over_grid(
        params, grid_normed, device=cfg.device, chunk=cfg.grid_chunk
    )
    print(f"[deliverables] grid density pass ({shape[0]}x{shape[1]} cells) in {time.time()-t1:.1f}s")
    mode_cell = np.argmax(logp_grid, axis=1)
    mode_lv95 = np.stack(
        [east[mode_cell % shape[1]] + cfg.grid_m / 2, north[mode_cell // shape[1]] + cfg.grid_m / 2],
        axis=1,
    )
    err_km = np.linalg.norm(mode_lv95 - q_lv95, axis=1) / 1000.0
    localization = {
        "median_mode_error_km": float(np.median(err_km)),
        "mean_mode_error_km": float(np.mean(err_km)),
        **{f"frac_err_below_{d}km": float((err_km < d).mean()) for d in (5, 10, 25, 50)},
    }
    print(f"[deliverables] mode error: median {localization['median_mode_error_km']:.1f} km, "
          f"P(<25km) {localization['frac_err_below_25km']*100:.1f}%")

    true_cell = _true_cell_index(q_lv95, east, north, shape)
    u = _hpd_coverage_quantiles(logp_grid, true_cell)
    us = np.sort(u)
    ecdf_dev = float(np.mean(np.abs(us - (np.arange(1, len(us) + 1) / len(us)))))
    calibration = {
        "coverage_at_nominal_50": float((u <= 0.5).mean()),
        "coverage_at_nominal_90": float((u <= 0.9).mean()),
        "mean_abs_ecdf_deviation": ecdf_dev,
        "note": "u = HPD mass needed to cover truth; calibrated => u~Uniform, coverage@x = x",
    }
    print(f"[deliverables] calibration: cov@50% {calibration['coverage_at_nominal_50']:.3f}, "
          f"cov@90% {calibration['coverage_at_nominal_90']:.3f}, |ECDF dev| {ecdf_dev:.3f}")

    # ---- 4. Density spread vs measured localizability (WS2a) ----
    spread = mdn_spread_proxy(params).numpy()
    loc_field = _data._load_gi_ordered_column(
        _data.LOCALIZABILITY_PATH, "localizability_corrected_k100"
    )[q_idx]
    ok = np.isfinite(loc_field) & np.isfinite(spread)
    rho, pval = spearmanr(spread[ok], loc_field[ok])
    spread_vs_loc = {
        "spearman_rho": float(rho),
        "p_value": float(pval),
        "n": int(ok.sum()),
        "note": "expected NEGATIVE: highly localizable images -> tighter densities",
    }
    print(f"[deliverables] spread vs localizability: rho {rho:+.3f} (n={int(ok.sum()):,})")

    # ---- 5. Edge survival of the learned map (WS2b, CH-wide) ----
    z_grid = encode_coords_only(model, grid_normed, batch_size=8192, device=cfg.device)
    zg = z_grid.reshape(shape[0], shape[1], -1)
    speed = np.zeros(shape, dtype=np.float32)
    de = (zg[:, 1:] - zg[:, :-1]).norm(dim=-1).numpy()
    dn = (zg[1:, :] - zg[:-1, :]).norm(dim=-1).numpy()
    speed[:, :-1] += de / 2; speed[:, 1:] += de / 2
    speed[:-1, :] += dn / 2; speed[1:, :] += dn / 2
    grad_field = _data._load_gi_ordered_column(_data.GRADIENT_PATH, "gradient_corrected")
    cell_of_all = _true_cell_index(src.lv95_xy, east, north, shape)
    finite = np.isfinite(grad_field)
    sums = np.bincount(cell_of_all[finite], weights=grad_field[finite], minlength=speed.size)
    counts = np.bincount(cell_of_all[finite], minlength=speed.size)
    with np.errstate(invalid="ignore"):
        cell_grad = sums / counts
    okc = counts >= cfg.min_cell_images
    rho_e, pval_e = spearmanr(speed.ravel()[okc], cell_grad[okc])
    edge_survival = {
        "spearman_rho": float(rho_e),
        "p_value": float(pval_e),
        "n_cells": int(okc.sum()),
        "note": "||Δz_ctx|| per cell vs cell-mean measured perceptual gradient (s16)",
    }
    print(f"[deliverables] edge survival: rho {rho_e:+.3f} over {int(okc.sum()):,} cells")

    # ---- 6. Heatmap PNGs ----
    png_dir = os.path.dirname(cfg.out) or "."
    os.makedirs(png_dir, exist_ok=True)
    pngs = _render_heatmaps(cfg, logp_grid, gain, q_lv95, mode_lv95, east, north, shape, png_dir)

    results = {
        "config": cfg.to_dict(),
        "checkpoint_step": step,
        "mdn_conditional_minus_prior": headline,
        "mode_localization": localization,
        "hpd_calibration": calibration,
        "spread_vs_localizability": spread_vs_loc,
        "edge_survival": edge_survival,
        "heatmaps": pngs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    with open(cfg.out + ".json", "w") as f:
        json.dump(results, f, indent=2)
    _write_md(cfg, results)
    print(f"[deliverables] wrote {cfg.out}.json / .md + {len(pngs)} PNGs "
          f"({results['elapsed_s']}s total)")
    return results


def _render_heatmaps(cfg, logp_grid, gain, q_lv95, mode_lv95, east, north, shape, png_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(gain)
    picks = {"best": int(order[-1]), "median": int(order[len(order) // 2]), "worst": int(order[0])}
    rng = np.random.default_rng(cfg.seed)
    for j, r in enumerate(rng.choice(len(gain), size=max(0, cfg.n_heatmaps - 3), replace=False)):
        picks[f"random{j}"] = int(r)
    out = {}
    for name, qi in picks.items():
        fig, ax = plt.subplots(figsize=(8, 5.6), dpi=110)
        img = logp_grid[qi].reshape(shape)
        ax.imshow(
            img, origin="lower", aspect="auto",
            extent=(east[0] / 1000, east[-1] / 1000, north[0] / 1000, north[-1] / 1000),
            cmap="magma", vmin=np.percentile(img, 50),
        )
        ax.plot(q_lv95[qi, 0] / 1000, q_lv95[qi, 1] / 1000, "o", mfc="none", mec="cyan",
                mew=2, ms=12, label="true location")
        ax.plot(mode_lv95[qi, 0] / 1000, mode_lv95[qi, 1] / 1000, "x", color="lime",
                mew=2, ms=10, label="density mode")
        ax.set_title(f"log p(location | image) — {name} (gain {gain[qi]:+.2f} nats)")
        ax.set_xlabel("LV95 easting (km)"); ax.set_ylabel("LV95 northing (km)")
        ax.legend(loc="lower right", fontsize=8)
        path = os.path.join(png_dir, f"heatmap_{name}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        out[name] = path
    return out


def _write_md(cfg: DeliverablesConfig, r: dict) -> None:
    h, m, c = r["mdn_conditional_minus_prior"], r["mode_localization"], r["hpd_calibration"]
    s, e = r["spread_vs_localizability"], r["edge_survival"]
    L = [
        "# Field-evaluation deliverables (trained MDN, held-out spatial blocks)",
        "",
        f"- checkpoint: `{cfg.ckpt}` (step {r['checkpoint_step']}, hedge={h['hedged_density']})",
        f"- queries={cfg.n_query}  grid={cfg.grid_m:.0f} m  prior bandwidth={cfg.bandwidth_m:.0f} m",
        "",
        f"## 1. MDN conditional − prior gain: **{h['mean_gain_nats']:+.3f} nats** "
        f"(median {h['median_gain_nats']:+.3f}, {h['frac_queries_positive_gain']*100:.1f}% positive)",
        f"quantiles: {h['gain_quantiles_nats']}",
        "",
        f"## 2. Mode localization: median **{m['median_mode_error_km']:.1f} km** "
        f"(P<10 km {m['frac_err_below_10km']*100:.1f}%, P<25 km {m['frac_err_below_25km']*100:.1f}%, "
        f"P<50 km {m['frac_err_below_50km']*100:.1f}%)",
        "",
        f"## 3. HPD calibration: coverage@50% = {c['coverage_at_nominal_50']:.3f}, "
        f"coverage@90% = {c['coverage_at_nominal_90']:.3f}, mean |ECDF dev| = {c['mean_abs_ecdf_deviation']:.3f}",
        "(calibrated density ⇒ coverage@x ≈ x)",
        "",
        f"## 4. Spread vs localizability (WS2a): Spearman **{s['spearman_rho']:+.3f}** "
        f"(n={s['n']:,}; expected negative)",
        "",
        f"## 5. Edge survival (WS2b, CH-wide): Spearman **{e['spearman_rho']:+.3f}** "
        f"over {e['n_cells']:,} cells",
        "",
        "## 6. Heatmaps",
        *[f"- {k}: `{v}`" for k, v in r["heatmaps"].items()],
    ]
    with open(cfg.out + ".md", "w") as f:
        f.write("\n".join(L) + "\n")


def _parse_args() -> DeliverablesConfig:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    d = DeliverablesConfig()
    p.add_argument("--ckpt", default=d.ckpt)
    p.add_argument("--n-query", type=int, default=d.n_query)
    p.add_argument("--n-prior", type=int, default=d.n_prior)
    p.add_argument("--bandwidth-m", type=float, default=d.bandwidth_m)
    p.add_argument("--grid-m", type=float, default=d.grid_m)
    p.add_argument("--grid-chunk", type=int, default=d.grid_chunk)
    p.add_argument("--n-heatmaps", type=int, default=d.n_heatmaps)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device)
    p.add_argument("--out", default=d.out)
    a = p.parse_args()
    return DeliverablesConfig(
        ckpt=a.ckpt, n_query=a.n_query, n_prior=a.n_prior, bandwidth_m=a.bandwidth_m,
        grid_m=a.grid_m, grid_chunk=a.grid_chunk, n_heatmaps=a.n_heatmaps,
        seed=a.seed, device=a.device, out=a.out,
    )


def main() -> None:
    run(_parse_args())


if __name__ == "__main__":
    main()
