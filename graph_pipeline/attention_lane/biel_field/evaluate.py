"""Evaluation of a fitted Biel field: per-row saved predictions (never aggregated first), per-task scores with support and residuals,
block-bootstrap intervals, grouping by provider / capture / support, the geographic check in a FIXED teacher measurement space, and an
independent numpy reproduction of the core numbers from the saved file. Engineering evaluation on a bounded cohort is labelled as such.

Measurement space (bound; Codex reviews 2026-10-14 R2-2 / R2-4). For every photograph the evaluation cells are Q = 64 exterior cells drawn
by a generator seeded by the row id, so the same photograph always gets the same cells (as a query or as a bank member). Cell level:
the teacher's DINO.txt-aligned vector at each cell, L2-normalised. Image level: the mean of those unit vectors over the row's cells, with
NO further normalisation on any side (target, decoded predictive, teacher bank). A bank member identical to the query therefore has
zero error (checked).

Predictive law (bound). In latent space p(z | x) = sum_k pi_k(x) N(mu_k(x), diag sigma_k(x)^2) exactly as trained; when the representation
lives on the sphere of radius sqrt(d) every code (sample or mean) is projected onto it before decoding, because that sphere is the decoder's
domain; the decoder maps a code to the unit cell vectors at the evaluation cells. PRIMARY score: the energy score (Gneiting & Raftery 2007)
of that law estimated by Monte Carlo from S = 32 iid samples with the unbiased off-diagonal U-statistic for the pair term and the two-half
difference as the Monte Carlo error (R2-2); the S = 16 estimate is kept to show stability. The component-means-only energy score is a
DISCRETE-SUMMARY diagnostic (it cannot see sigma). Best-of-K cosine is a target-informed coverage diagnostic. Within-latent densities are
within-model diagnostics. Calibration (R2-1): exchangeable finite-ensemble rank of the observation among the S samples using
leave-one-out centres (every item's distance to the mean of the others), uniform on {0, ..., S} under the null with ties broken at random;
the share at rank 0 is compared with its discrete null expectation 1 / (S + 1). The nearest-location reference uses the KNN nearest
DISTINCT capture groups with ALL their bank views. Predictive inputs (image-level samples, targets, mixture parameters, seeds) are saved for
the first SAVE_SAMPLE_ROWS rows so the primary score can be recomputed independently."""
import json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from .common import save_json, load_json, sha_array, sha_file, now, mem
from .model import RELATION_SLICES, part_geometry, part_means
from .train import RealData, build_model, batch_gen, deterministic

Q_EVAL = 64; KNN = 16; N_SAMPLES = 32; SAVE_SAMPLE_ROWS = 2000; CELL_SEED = 20261014


# ============================================================================================================== measurement space
def query_cells(rows, e, Q=Q_EVAL):
    """Per-row seeded exterior cells: (B, Q) indices and (B, Q) validity (rows with fewer exterior cells than Q get invalid padding)."""
    B, N = e.shape; en = e.cpu().numpy(); out = []
    for i, r in enumerate(rows):
        g = np.random.default_rng(CELL_SEED * 1000003 + int(r)); sc = g.random(N); sc[~en[i]] = -1.0; out.append(np.argsort(-sc, kind='stable')[:min(Q, N)])
    top = torch.from_numpy(np.stack(out)).to(e.device); return top, e.gather(1, top)


def unit_cells(aligned_cells, ok):
    """(B, Q, 1024) teacher vectors -> unit vectors, zero where the cell is invalid."""
    return F.normalize(aligned_cells, dim=-1) * ok.float()[..., None]


def image_mean(U, ok):
    """Mean of unit cell vectors over valid cells: U (B, ..., Q, D), ok (B, Q) -> (B, ..., D)."""
    okf = ok.float(); shape = [ok.shape[0]] + [1] * (U.dim() - 3) + [ok.shape[1], 1]; return (U * okf.view(shape)).sum(-2) / okf.sum(1).view([ok.shape[0]] + [1] * (U.dim() - 2)).clamp(min=1)


# ============================================================================================================== scores
def energy_score_mc(X, y):
    """Unbiased Monte Carlo energy score from S iid samples X (B, S, D) of a continuous law against y (B, D):
    mean_s ||x_s - y|| - 1/2 mean_{s != t} ||x_s - x_t|| (off-diagonal U-statistic for the pair term)."""
    S = X.shape[1]; d1 = torch.linalg.vector_norm(X - y[:, None, :], dim=-1).mean(1); D2 = torch.cdist(X, X); d2 = D2.sum((1, 2)) / (S * (S - 1)); return d1 - 0.5 * d2


def energy_score(X, w, y):
    """Energy score of a DISCRETE law with atoms X (B, S, D) and weights w (B, S) against y (B, D) (exact for that discrete law)."""
    d1 = (torch.linalg.vector_norm(X - y[:, None, :], dim=-1) * w).sum(1); d2 = torch.cdist(X, X); d2 = (w[:, :, None] * w[:, None, :] * d2).sum((1, 2)); return d1 - 0.5 * d2


def ensemble_rank(X, y, gen=None):
    """Exchangeable finite-ensemble calibration rank (R2-1): items = observation + S samples; each item's distance to the mean of the OTHER
    items; rank = number of samples farther than the observation (0 = the observation is farther than every sample). Under the null the rank
    is uniform on {0, ..., S}; ties are broken at random. Returns (rank int, pit in [0, 1) with uniform jitter inside the rank cell)."""
    B, S, D = X.shape; items = torch.cat([y[:, None, :], X], 1); tot = items.sum(1, keepdim=True); loo = (tot - items) / S; d = torch.linalg.vector_norm(items - loo, dim=-1)
    d_obs = d[:, :1]; ds = d[:, 1:]; greater = (ds > d_obs).sum(1); ties = (ds == d_obs).sum(1)
    u = torch.rand(B, generator=gen, device=X.device if gen is None else 'cpu').to(X.device) if gen is not None else torch.rand(B, device=X.device)
    rank = greater + (u * (ties + 1)).floor().long().clamp(max=ties); pit = (rank + (u * (ties + 1) - (u * (ties + 1)).floor())) / (S + 1); return rank, pit


def nearest_captures(xq, capq, bank, k=KNN):
    """For each query (coords, capture) the k nearest DISTINCT bank captures (query's own excluded) with ALL their bank views, as a list of
    row-index arrays per capture (views of one capture are averaged before the captures are averaged)."""
    bx, bc = bank['coords'], bank['capture']; out = []; d = np.linalg.norm(xq[:, None, :] - bx[None, :, :], axis=-1)
    for i in range(len(xq)):
        order = np.argsort(d[i], kind='stable'); chosen = []; seen = set()
        for j in order:
            c = int(bc[j])
            if c == int(capq[i]) or c in seen: continue
            seen.add(c); chosen.append(c)
            if len(chosen) == k: break
        out.append([np.flatnonzero(bc == c) for c in chosen])
    return out


def _decode_unit(model, codes, cell_index, pos, ok):
    """codes (B, K, d_z) -> decoder aligned read-out at (B, Q) cells, unit per cell, zero on invalid cells: (B, K, Q, 1024)."""
    B, K, d = codes.shape; Q = cell_index.shape[1]; hid = model.decoder.cells(codes.reshape(B * K, d), cell_index.repeat_interleave(K, 0), pos.repeat_interleave(K, 0))
    return F.normalize(model.decoder.aligned(hid), dim=-1).reshape(B, K, Q, -1) * ok.float()[:, None, :, None]


def _project(z, sphere): return F.normalize(z, dim=-1) * (z.shape[-1] ** 0.5) if sphere else z


def _sample_codes(dens, x, n, gen, sphere):
    """n iid predictive codes per row from a GeoDensity (component by weight, diagonal Gaussian noise), projected onto the latent sphere when the representation lives there."""
    logpi, mu, sigma = dens.params(x); B, K, d = mu.shape; k = torch.multinomial(logpi.exp().cpu(), n, replacement=True, generator=gen).to(x.device)
    r = torch.arange(B, device=x.device)[:, None]; eps = torch.randn(B, n, d, generator=gen).to(x.device); z = mu[r, k] + sigma[r, k] * eps; return _project(z, sphere)


def _decode_cos(model, codes, cell_index, pos, aligned, ok):
    B, K, d = codes.shape; Q = cell_index.shape[1]; hid = model.decoder.cells(codes.reshape(B * K, d), cell_index.repeat_interleave(K, 0), pos.repeat_interleave(K, 0))
    c = F.cosine_similarity(model.decoder.aligned(hid), aligned.repeat_interleave(K, 0), dim=-1).reshape(B, K, Q); okf = ok.float(); return (c * okf[:, None]).sum(-1) / okf.sum(-1).clamp(min=1)[:, None]


# ============================================================================================================== collection
@torch.no_grad()
def collect(model, data, rows, device, cfg, bank=None, log=print, stage='evaluate', n_samples=N_SAMPLES, save_sample_rows=SAVE_SAMPLE_ROWS):
    """Per-row predictions for `rows` (sorted ascending by the caller). With `bank` the nearest-capture references are computed."""
    model.eval(); B = cfg['batch']; rows = np.asarray(rows); lst = [rows[s:s + B] for s in range(0, len(rows), B)]; out = {}; t0 = time.time(); seen = 0
    sphere = getattr(model.adapter, 'scene_norm', None) == 'sphere' if model.adapter is not None else False
    def put(k, v): out.setdefault(k, []).append(np.asarray(v))
    if bank is not None: bz = torch.from_numpy(bank['z'].astype(np.float32)).to(device); bm = torch.from_numpy(bank['unit_mean'].astype(np.float32)).to(device); bx = torch.from_numpy(bank['coords']).to(device)
    for k, bn in enumerate(data.batches(lst, stage)):
        b = data.to_device(bn, device); ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords']).to(device); fo = data.frozen_forward(b); o = model(fo, b); z = o['scene']; e = b['e_cell']; n = len(bn['rows'])
        put('rows', np.array(bn['rows'], copy=True)); put('coords', ex['coords']); put('capture', ex['capture']); put('block', ex['block']); put('provider', ex['provider']); put('weight', ex['weight']); put('z', z.cpu().numpy().astype(np.float16)); put('exterior_cells', e.sum(1).cpu().numpy())   # rows copied: the reader's batch arrays are views onto reused shared-memory slots (defect found 2026-10-16; every other saved array was already a copy)
        # within-latent densities and their diagnostics (within-model)
        lp = model.geo.log_prob(z, x) / model.d_z; put('geo_lp', lp.cpu().numpy()); put('geo_single_lp', (model.geo_single.log_prob(z, x) / model.d_z).cpu().numpy()); put('geo_uncond_lp', (model.geo_uncond.log_prob(z, x) / model.d_z).cpu().numpy())
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(k)).to(device); put('geo_lp_permuted', (model.geo.log_prob(z, x[perm]) / model.d_z).cpu().numpy())
        resp = model.geo.responsibilities(z, x); put('geo_resp_max', resp.max(1).values.cpu().numpy()); put('geo_resp_entropy', (-(resp * torch.log(resp.clamp(min=1e-12))).sum(1)).cpu().numpy())
        logpi, mu, sigma = model.geo.params(x); put('geo_sigma_mean', sigma.mean((1, 2)).cpu().numpy()); put('geo_pi_max', logpi.exp().max(1).values.cpu().numpy())
        # measurement space at the row-seeded evaluation cells
        top, ok = query_cells(bn['rows'], e); r = torch.arange(n, device=device)[:, None]; ci, ps, al = b['cell_index'].gather(1, top), b['pos'].gather(1, top[..., None].expand(-1, -1, 2)), b['aligned'][r, top]
        yu = unit_cells(al, ok); y_cell = yu.reshape(n, -1); y_img = image_mean(yu, ok); put('cells_ok', ok.cpu().numpy()); put('y_img', y_img.cpu().numpy().astype(np.float16))
        # own code: descriptive cosine, presence AP, depth error, point-prediction energy distance
        own = _decode_cos(model, z[:, None, :], ci, ps, al, ok)[:, 0]; put('own_cos', own.cpu().numpy())
        hid = model.decoder.cells(z, ci, ps); ld = b['logd'][r, top]; valid = torch.isfinite(ld) & ok; d = model.decoder.geometry(hid)[..., 0]; put('own_logd_sqerr', torch.where(valid, (d - torch.nan_to_num(ld)) ** 2, torch.zeros_like(d)).cpu().numpy().astype(np.float16)); put('logd_valid', valid.cpu().numpy())
        pres = model.decoder.atoms(hid); tgt = data.m3.presence_target(b['atom_ids'][r, top].reshape(n * ok.shape[1], -1), pres.shape[-1]).reshape(n, ok.shape[1], -1); put('own_presence_ap', _ap(pres, tgt, ok))
        Uo = _decode_unit(model, z[:, None, :], ci, ps, ok); put('es_cell_own_code', torch.linalg.vector_norm(Uo.reshape(n, -1) - y_cell, dim=-1).cpu().numpy()); put('es_image_own_code', torch.linalg.vector_norm(image_mean(Uo, ok)[:, 0] - y_img, dim=-1).cpu().numpy())
        # PRIMARY: Monte Carlo energy score of the bound predictive law (S samples, U-statistic), with MC error and S = 16 stability; calibration ranks
        seed = CELL_SEED * 7919 + k; gen_s = torch.Generator().manual_seed(seed); put('sample_seed', np.full(n, seed, np.int64))
        for tag, dens in (('conditional', model.geo), ('unconditional', model.geo_uncond), ('single', model.geo_single)):
            Zs = _sample_codes(dens, x, n_samples, gen_s, sphere); Us = _decode_unit(model, Zs, ci, ps, ok); Sc = Us.reshape(n, n_samples, -1); Si = image_mean(Us, ok)
            esc, esi = energy_score_mc(Sc, y_cell), energy_score_mc(Si, y_img); h = n_samples // 2
            put(f'es_cell_{tag}', esc.cpu().numpy()); put(f'es_image_{tag}', esi.cpu().numpy()); put(f'es_image_{tag}_s16', energy_score_mc(Si[:, :16], y_img).cpu().numpy())
            put(f'es_image_{tag}_mcerr', ((energy_score_mc(Si[:, :h], y_img) - energy_score_mc(Si[:, h:], y_img)).abs() / 2 ** 0.5).cpu().numpy()); put(f'es_cell_{tag}_mcerr', ((energy_score_mc(Sc[:, :h], y_cell) - energy_score_mc(Sc[:, h:], y_cell)).abs() / 2 ** 0.5).cpu().numpy())
            rank, pit = ensemble_rank(Si, y_img, gen_s); put(f'rank_image_{tag}', rank.cpu().numpy().astype(np.int16)); put(f'pit_image_{tag}', pit.cpu().numpy())
            if seen < save_sample_rows: put(f'samples_image_{tag}', Si.cpu().numpy().astype(np.float16))
            # discrete-summary diagnostic: component means (projected like every other code) with their weights
            lp_, mu_, sg_ = dens.params(x); Um = _decode_unit(model, _project(mu_, sphere), ci, ps, ok); wgt = lp_.exp(); put(f'esd_image_{tag}', energy_score(image_mean(Um, ok), wgt, y_img).cpu().numpy()); put(f'esd_cell_{tag}', energy_score(Um.reshape(n, mu_.shape[1], -1), wgt, y_cell).cpu().numpy())
            if tag == 'conditional':
                cov = _decode_cos(model, _project(mu_, sphere), ci, ps, al, ok); put('coverage_best_component_cos', cov.max(1).values.cpu().numpy()); put('mixture_weighted_cos', (cov * wgt).sum(1).cpu().numpy())
                if seen < save_sample_rows: put('mix_logpi', lp_.cpu().numpy().astype(np.float16)); put('mix_mu', mu_.cpu().numpy().astype(np.float16)); put('mix_sigma', sg_.cpu().numpy().astype(np.float16))
            if tag == 'unconditional': cov = _decode_cos(model, _project(mu_, sphere), ci, ps, al, ok); put('coverage_unconditional_best_cos', cov.max(1).values.cpu().numpy()); put('mixture_weighted_unconditional_cos', (cov * wgt).sum(1).cpu().numpy())
            if tag == 'single': put('single_gaussian_cos', _decode_cos(model, _project(mu_, sphere), ci, ps, al, ok)[:, 0].cpu().numpy())
        # nearest distinct captures: decoded codes (equal weights per capture) and raw teacher summaries, both discrete laws over the k captures
        if bank is not None:
            groups = nearest_captures(ex['coords'], ex['capture'], bank, KNN); zc = torch.stack([torch.stack([bz[g].mean(0) for g in gs]) if gs else torch.zeros(KNN, bz.shape[1], device=device) for gs in groups])
            mc_ = torch.stack([torch.stack([bm[g].mean(0) for g in gs]) if gs else torch.zeros(KNN, bm.shape[1], device=device) for gs in groups]); ncap = torch.tensor([len(gs) for gs in groups], device=device).clamp(min=1)
            wk = (torch.arange(KNN, device=device)[None, :] < ncap[:, None]).float(); wk = wk / wk.sum(1, keepdim=True); Uk = _decode_unit(model, _project(zc, sphere), ci, ps, ok)
            put('es_cell_nearest_captures_code', energy_score(Uk.reshape(n, KNN, -1), wk, y_cell).cpu().numpy()); put('es_image_nearest_captures_code', energy_score(image_mean(Uk, ok), wk, y_img).cpu().numpy()); put('es_image_nearest_captures_teacher', energy_score(mc_, wk, y_img).cpu().numpy())
            put('nearest_captures_code_cos', (_decode_cos(model, _project(zc, sphere), ci, ps, al, ok) * wk).sum(1).cpu().numpy()); put('nearest_captures_used', ncap.cpu().numpy()); put('nearest_rows_used', np.array([sum(len(g) for g in gs) for gs in groups])); put('nearest_multi_view_captures', np.array([sum(len(g) > 1 for g in gs) for gs in groups]))
            dq = torch.cdist(x, bx) * cfg['half_width_m']; put('bank_captures_within_250m', np.array([len(np.unique(bank['capture'][(dq[i] <= 250).cpu().numpy()])) for i in range(n)])); put('bank_captures_within_1km', np.array([len(np.unique(bank['capture'][(dq[i] <= 1000).cpu().numpy()])) for i in range(n)]))
        # relations and language read-outs
        pl = model.rel_head(o['relation']); geom = part_geometry(b); psc = model.decoder.relation(z, geom[r, b['pair_a']], geom[r, b['pair_b']])
        for name, sl, key in RELATION_SLICES:
            t = b[key]; sup = t >= 0
            for tg, logits in (('scene', psc), ('local', pl)): put(f'rel_{tg}_{name}', torch.where(sup, (logits[..., sl].argmax(-1) == t).to(torch.int8), torch.full_like(t, -1, dtype=torch.int8)).cpu().numpy())
        lc = F.cosine_similarity(model.lang_local(o['local']), b['aligned'], dim=-1); put('lang_local_cos', ((lc * e.float()).sum(1) / e.float().sum(1).clamp(min=1)).cpu().numpy())
        pa, pex = part_means(b['aligned'], torch.where(e, b['part_labels'], torch.full_like(b['part_labels'], -1))); pex = pex & o['exists']; pc = F.cosine_similarity(model.lang_part(o['part']), pa, dim=-1); put('lang_part_cos', ((pc * pex.float()).sum(1) / pex.float().sum(1).clamp(min=1)).cpu().numpy())
        ef = e.float()[..., None]; img_raw = (b['aligned'] * ef).sum(1) / ef.sum(1).clamp(min=1); put('lang_scene_cos', F.cosine_similarity(model.lang_scene(z), img_raw, dim=-1).cpu().numpy())
        if model.retain is not None: put('retain_scene3_r2', (1 - ((model.retain(z) - fo['scene']) ** 2).mean(1) / fo['scene'].var(0, unbiased=False).mean().clamp(min=1e-6)).cpu().numpy())
        seen += n
        if k % 20 == 0: log(f'{stage}: {seen}/{len(rows)} rows ({time.time() - t0:.0f} s)')
    out = {k: np.concatenate(v) for k, v in out.items()}
    out['_meta'] = np.array(json.dumps(dict(rows=int(len(rows)), q_eval=min(Q_EVAL, data.n_cells), knn_captures=KNN, samples=n_samples, sphere=bool(sphere), saved_sample_rows=int(min(save_sample_rows, len(rows))), cell_seed=CELL_SEED, seconds=time.time() - t0, when=now())))
    return out


def _ap(logits, target, ok):
    B, Q, V = logits.shape; lg = logits.reshape(B * Q, V); tg = target.reshape(B * Q, V); order = lg.argsort(1, descending=True); hit = tg.gather(1, order); cum = hit.cumsum(1); prec = cum / torch.arange(1, V + 1, device=lg.device)
    npos = tg.sum(1); ap = (prec * hit).sum(1) / npos.clamp(min=1); ap = torch.where((npos > 0) & ok.reshape(-1), ap, torch.full_like(ap, float('nan'))); return ap.reshape(B, Q).cpu().numpy().astype(np.float16)


@torch.no_grad()
def bank_collect(model, data, rows, device, cfg, log=print):
    """Training-row bank for the nearest-capture references: z, coordinates, capture, and the row's image-level teacher summary in the bound
    measurement space (mean of unit vectors over the row's own seeded evaluation cells)."""
    model.eval(); B = cfg['batch']; rows = np.asarray(rows); lst = [rows[s:s + B] for s in range(0, len(rows), B)]; zs, xs, cs, ms, rs = [], [], [], [], []
    for k, bn in enumerate(data.batches(lst, 'evaluate_bank')):
        b = data.to_device(bn, device); ex = data.extras(bn['rows']); fo = data.frozen_forward(b); z = model(fo, b)['scene']; top, ok = query_cells(bn['rows'], b['e_cell']); r = torch.arange(len(bn['rows']), device=device)[:, None]
        zs.append(z.cpu().numpy().astype(np.float16)); xs.append(ex['coords']); cs.append(ex['capture']); ms.append(image_mean(unit_cells(b['aligned'][r, top], ok), ok).cpu().numpy().astype(np.float16)); rs.append(np.array(bn['rows'], copy=True))   # copied (same defect)
        if k % 20 == 0: log(f'bank: {sum(len(r_) for r_ in rs)}/{len(rows)} rows')
    return dict(z=np.concatenate(zs), coords=np.concatenate(xs), capture=np.concatenate(cs), unit_mean=np.concatenate(ms), rows=np.concatenate(rs))


# ============================================================================================================== scores
def _mean_ok(v, ok=None):
    v = np.asarray(v, np.float64)
    if ok is not None: v = v[ok]
    v = v[np.isfinite(v)]; return float(v.mean()) if len(v) else None


def block_bootstrap(values, blocks, n=400, seed=0, weights=None):
    v = np.asarray(values, np.float64); ok = np.isfinite(v); v, blocks = v[ok], np.asarray(blocks)[ok]; w = np.ones_like(v) if weights is None else np.asarray(weights, np.float64)[ok]
    if not len(v): return dict(mean=None, lo=None, hi=None, n=0)
    ub, inv = np.unique(blocks, return_inverse=True); sw = np.bincount(inv, weights=w); sv = np.bincount(inv, weights=v * w); g = np.random.default_rng(seed); draws = []
    for _ in range(n):
        pick = g.integers(0, len(ub), len(ub)); draws.append(sv[pick].sum() / max(sw[pick].sum(), 1e-12))
    return dict(mean=float((v * w).sum() / w.sum()), lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)), n=int(len(v)), blocks=int(len(ub)))


def rank_calibration(rank, S):
    """Histogram of the ensemble rank over {0..S}, the share at rank 0 against the discrete null 1/(S+1) with a binomial 95 % interval, and a chi-square against uniform."""
    rank = np.asarray(rank, np.int64); n = len(rank); h = np.bincount(rank, minlength=S + 1)[:S + 1]; p0 = 1.0 / (S + 1); se = (p0 * (1 - p0) / max(n, 1)) ** 0.5
    exp = n * p0; chi2 = float(((h - exp) ** 2 / max(exp, 1e-12)).sum()) if n else None
    return dict(n=int(n), ensemble_size=int(S), histogram=(h / max(n, 1)).round(4).tolist(), share_rank0=float(h[0] / max(n, 1)), null_rank0=p0, null_rank0_95=[p0 - 1.96 * se, p0 + 1.96 * se], share_rankS=float(h[S] / max(n, 1)), chi2_uniform=chi2, degrees_of_freedom=S,
                mean_rank_fraction=float(rank.mean() / S) if n else None, note='exchangeable leave-one-out rank; rank 0 = the observation lies farther from the ensemble centre than every member (forecast too narrow or displaced), rank S = nearer the centre than every member (forecast too wide around the observation: OVERdispersed, not underdispersed; wording corrected 2026-10-16 on known answers, calibration.py); uniform under the null')


def scores(P, providers=None, log=print):
    meta = json.loads(str(P['_meta'])); S = int(meta['samples']); blocks = P['block']; w = P['weight']; own_img = P['own_cos']
    Sc = dict(rows=int(len(P['rows'])), q_eval=meta['q_eval'], samples=S, predictive_law='mixture in latent space as trained, codes projected to the latent sphere when the representation lives there, decoded at the row-seeded evaluation cells; measurement = unit cell vectors and their mean', weighting='capture-balanced (mean weight 1) for geography; unweighted elsewhere')
    Sc['scene_content'] = dict(aligned_cosine=block_bootstrap(own_img, blocks), presence_ap=block_bootstrap(np.nanmean(np.where(P['cells_ok'].astype(bool), P['own_presence_ap'].astype(np.float32), np.nan), 1), blocks),
                               residual_by_image=dict(p10=float(np.nanpercentile(1 - own_img, 10)), median=float(np.nanmedian(1 - own_img)), p90=float(np.nanpercentile(1 - own_img, 90)), worst_1pct=float(np.nanpercentile(1 - own_img, 99))))
    lv = P['logd_valid'].astype(bool); Sc['scene_geometry'] = dict(logd_mse=block_bootstrap(np.where(lv.any(1), (P['own_logd_sqerr'].astype(np.float32) * lv).sum(1) / np.maximum(lv.sum(1), 1), np.nan), blocks), cells_with_depth=int(lv.sum()))
    Sc['relations'] = {}
    for tag in ('scene', 'local'):
        for name, _, _ in RELATION_SLICES:
            v = P[f'rel_{tag}_{name}']; sup = v >= 0; acc = np.where(sup.any(1), (v == 1).sum(1) / np.maximum(sup.sum(1), 1), np.nan); Sc['relations'][f'{tag}_{name}'] = dict(accuracy=block_bootstrap(acc, blocks), supported_pairs=int(sup.sum()), pairs=int(v.size))
    Sc['language'] = {k: block_bootstrap(P[f'lang_{k}_cos'], blocks) for k in ('local', 'part', 'scene')}
    if 'retain_scene3_r2' in P: Sc['retention'] = dict(scene3_linear_r2=block_bootstrap(P['retain_scene3_r2'], blocks))
    es = {}
    for lvl in ('cell', 'image'):
        for tag in ('conditional', 'unconditional', 'single'):
            es[f'{lvl}_{tag}'] = block_bootstrap(P[f'es_{lvl}_{tag}'], blocks, weights=w); es[f'{lvl}_{tag}_mc_error_mean'] = _mean_ok(P[f'es_{lvl}_{tag}_mcerr'])
        es[f'{lvl}_own_code_point'] = block_bootstrap(P[f'es_{lvl}_own_code'], blocks, weights=w)
        if f'es_{lvl}_nearest_captures_code' in P: es[f'{lvl}_nearest_captures_code'] = block_bootstrap(P[f'es_{lvl}_nearest_captures_code'], blocks, weights=w)
        es[f'{lvl}_gain_conditional_vs_unconditional'] = block_bootstrap(P[f'es_{lvl}_unconditional'] - P[f'es_{lvl}_conditional'], blocks, weights=w); es[f'{lvl}_gain_conditional_vs_single'] = block_bootstrap(P[f'es_{lvl}_single'] - P[f'es_{lvl}_conditional'], blocks, weights=w)
        if f'es_{lvl}_nearest_captures_code' in P: es[f'{lvl}_gain_conditional_vs_nearest_captures'] = block_bootstrap(P[f'es_{lvl}_nearest_captures_code'] - P[f'es_{lvl}_conditional'], blocks, weights=w)
    for tag in ('conditional', 'unconditional', 'single'): es[f'image_{tag}_s16'] = block_bootstrap(P[f'es_image_{tag}_s16'], blocks, weights=w); es[f'image_{tag}_s32_minus_s16'] = _mean_ok(P[f'es_image_{tag}'] - P[f'es_image_{tag}_s16'])
    if 'es_image_nearest_captures_teacher' in P: es['image_nearest_captures_teacher'] = block_bootstrap(P['es_image_nearest_captures_teacher'], blocks, weights=w); es['image_gain_conditional_vs_nearest_captures_teacher'] = block_bootstrap(P['es_image_nearest_captures_teacher'] - P['es_image_conditional'], blocks, weights=w)
    Sc['geography_energy_score'] = dict(note=f'PRIMARY: Monte Carlo energy score (S = {S} iid samples, U-statistic pair term) of the bound predictive law in the fixed teacher space; lower is better; mc_error = two-half difference / sqrt 2 averaged over rows; nearest-capture and own-code references are discrete laws / point predictions scored exactly', **es)
    Sc['geography_discrete_summary'] = dict(note='component means with their weights as a discrete law: a summary diagnostic that cannot see sigma; not the primary score', **{f'{lvl}_{tag}': block_bootstrap(P[f'esd_{lvl}_{tag}'], blocks, weights=w) for lvl in ('cell', 'image') for tag in ('conditional', 'unconditional', 'single')})
    Sc['geography_calibration'] = {tag: rank_calibration(P[f'rank_image_{tag}'], S) for tag in ('conditional', 'unconditional', 'single')}
    Sc['geography_descriptive_cosines'] = dict(note='cosine of decoded codes with the teacher vectors; descriptive, not proper scores', own_code=block_bootstrap(own_img, blocks), mixture_weighted=block_bootstrap(P['mixture_weighted_cos'], blocks, weights=w), mixture_weighted_unconditional=block_bootstrap(P['mixture_weighted_unconditional_cos'], blocks, weights=w),
                                               single_gaussian=block_bootstrap(P['single_gaussian_cos'], blocks, weights=w), nearest_captures_code=block_bootstrap(P['nearest_captures_code_cos'], blocks, weights=w) if 'nearest_captures_code_cos' in P else None)
    Sc['geography_coverage_diagnostic'] = dict(note='best-of-K cosine chooses the component with the target in hand: a target-informed coverage diagnostic, NOT a predictive score and NOT a selection criterion', best_component=block_bootstrap(P['coverage_best_component_cos'], blocks, weights=w), best_unconditional_component=block_bootstrap(P['coverage_unconditional_best_cos'], blocks, weights=w))
    if 'nearest_captures_used' in P: Sc['nearest_location_reference'] = dict(note='k nearest DISTINCT bank captures with all their bank views, views averaged within a capture, one vote per capture', captures_per_query=_mean_ok(P['nearest_captures_used']), rows_per_query=_mean_ok(P['nearest_rows_used']), multi_view_captures_per_query=_mean_ok(P['nearest_multi_view_captures']),
                                                                              support=dict(bank_captures_within_250m_mean=_mean_ok(P['bank_captures_within_250m']), share_without_bank_capture_within_250m=float((P['bank_captures_within_250m'] == 0).mean()), bank_captures_within_1km_mean=_mean_ok(P['bank_captures_within_1km'])))
    Sc['geography_density_diagnostics'] = dict(note='within-model nats per scene dimension; comparable only between models sharing the same latent target space', nll=block_bootstrap(-P['geo_lp'], blocks, weights=w), nll_single=block_bootstrap(-P['geo_single_lp'], blocks, weights=w), nll_unconditional=block_bootstrap(-P['geo_uncond_lp'], blocks, weights=w),
                                                location_information=block_bootstrap(P['geo_lp'] - P['geo_lp_permuted'], blocks, weights=w), mixture_over_single=block_bootstrap(P['geo_lp'] - P['geo_single_lp'], blocks, weights=w), responsibility_max_mean=_mean_ok(P['geo_resp_max']), responsibility_entropy_mean=_mean_ok(P['geo_resp_entropy']), sigma_mean=_mean_ok(P['geo_sigma_mean']), pi_max_mean=_mean_ok(P['geo_pi_max']),
                                                z_std_mean=float(P['z'].astype(np.float32).std(0).mean()), z_norm_mean=float(np.linalg.norm(P['z'].astype(np.float32), axis=1).mean()))
    prov = P['provider']; Sc['by_provider'] = {}
    for p in np.unique(prov):
        m = prov == p; Sc['by_provider'][str(providers[p]) if providers else int(p)] = dict(rows=int(m.sum()), own_cos=_mean_ok(own_img, m), es_image_conditional=_mean_ok(P['es_image_conditional'], m), lang_scene_cos=_mean_ok(P['lang_scene_cos'], m), geo_nll=_mean_ok(-P['geo_lp'], m))
    _, inv, cnt = np.unique(P['capture'], return_inverse=True, return_counts=True); multi = cnt[inv] > 1
    Sc['by_capture_multiplicity'] = {k: dict(rows=int(m.sum()), own_cos=_mean_ok(own_img, m), es_image_conditional=_mean_ok(P['es_image_conditional'], m), geo_nll=_mean_ok(-P['geo_lp'], m)) for k, m in (('single_view', ~multi), ('multi_view', multi))}
    ex = P['exterior_cells']; t = np.percentile(ex, [33, 66]); Sc['by_support'] = {k: dict(rows=int(m.sum()), own_cos=_mean_ok(own_img, m), es_image_conditional=_mean_ok(P['es_image_conditional'], m)) for k, m in (('low', ex <= t[0]), ('mid', (ex > t[0]) & (ex <= t[1])), ('high', ex > t[1]))}
    worst = np.argsort(np.nan_to_num(own_img, nan=1.0))[:20]; Sc['worst_reconstructed_rows'] = [dict(row=int(P['rows'][i]), own_cos=float(own_img[i]), provider=str(providers[prov[i]]) if providers else int(prov[i]), exterior_cells=int(ex[i])) for i in worst]
    return Sc


def reproduce(path):
    """Independent numpy recomputation (no torch, no model): aggregates from the saved per-row scores, AND the primary image-level energy score
    recomputed from the saved predictive samples and targets with an independent U-statistic implementation for the saved rows, AND the
    rank-0 calibration share."""
    P = dict(np.load(path)); meta = json.loads(str(P['_meta'])); S = int(meta['samples']); w = P['weight'].astype(np.float64)
    def wmean(v): v = np.asarray(v, np.float64); m = np.isfinite(v); return float((v[m] * w[m]).sum() / w[m].sum())
    rel = {k: float((P[k] == 1).sum() / max((P[k] >= 0).sum(), 1)) for k in P if k.startswith('rel_')}
    out = dict(rows=int(len(P['rows'])), scene_aligned_cosine_mean=float(np.nanmean(P['own_cos'])), es_image_conditional_wmean=wmean(P['es_image_conditional']), es_image_unconditional_wmean=wmean(P['es_image_unconditional']), es_image_single_wmean=wmean(P['es_image_single']), es_cell_conditional_wmean=wmean(P['es_cell_conditional']),
               coverage_best_component_cos_wmean=wmean(P['coverage_best_component_cos']), geo_nll_wmean=wmean(-P['geo_lp']), location_information_wmean=wmean(P['geo_lp'] - P['geo_lp_permuted']), relation_pair_accuracy_pooled=rel, lang_scene_cos_mean=float(np.nanmean(P['lang_scene_cos'])),
               es_image_nearest_captures_code_wmean=wmean(P['es_image_nearest_captures_code']) if 'es_image_nearest_captures_code' in P else None, predictions_sha256=sha_file(path))
    if 'samples_image_conditional' in P:
        X = P['samples_image_conditional'].astype(np.float64); y = P['y_img'][:len(X)].astype(np.float64); n = len(X)
        d1 = np.linalg.norm(X - y[:, None, :], axis=-1).mean(1); pair = np.zeros(n)
        for i in range(n):
            Xi = X[i]; G = Xi @ Xi.T; sq = np.diag(G); D2 = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0)); np.fill_diagonal(D2, 0.0); pair[i] = D2.sum() / (S * (S - 1))
        es_re = d1 - 0.5 * pair; out['es_image_conditional_recomputed_from_samples'] = dict(rows=int(n), mean_abs_difference_to_saved=float(np.abs(es_re - P['es_image_conditional'][:n].astype(np.float64)).mean()), max_abs_difference_to_saved=float(np.abs(es_re - P['es_image_conditional'][:n]).max()),
                                                                                            note='saved samples are float16; agreement to ~1e-3 is the float16 rounding of the samples, not a logic difference')
        items = np.concatenate([y[:, None, :], X], 1); loo = (items.sum(1, keepdims=True) - items) / S; d = np.linalg.norm(items - loo, axis=-1); greater = (d[:, 1:] > d[:, :1]).sum(1)
        out['rank0_share_recomputed'] = float((greater == 0).mean()); out['rank0_share_saved'] = float((P['rank_image_conditional'][:n] == 0).mean()); out['rank0_null'] = 1.0 / (S + 1)
    return out


# ============================================================================================================== stages
def evaluate_stage(a, out, log):
    deterministic(); device = torch.device(a.device); run = out / 'fits' / (a.run or a.variant); ck = torch.load(run / 'field_model.pt', map_location='cpu', weights_only=False); cfg = ck['cfg']
    data = RealData(device, log, a.workers, a.depth, cfg['batch']); model = build_model(cfg, data, device); model.load_state_dict(ck['state']); ev = out / 'evaluation' / (a.run or a.variant); ev.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if cfg.get('development_fold'):
        from .train import apply_fold
        df = cfg['development_fold']; apply_fold(data, dict(cfg), out, df['kind'], df['fold'], log, df.get('stop_share'), df.get('stop_seed', 20261016))   # the same roles as the fit (stop slice when one was used)
    g = np.random.default_rng(cfg['seed'] + 2); va = np.sort(g.choice(data.va, min(a.rows or len(data.va), len(data.va)), replace=False)); tb = np.sort(g.choice(data.tr, min(a.train_rows or 8000, len(data.tr)), replace=False))
    try:
        log(f'bank over {len(tb)} training rows'); bank = bank_collect(model, data, tb, device, cfg, log); np.savez(ev / 'bank_train.npz', **bank)
        log(f'predictions over {len(va)} rows'); P = collect(model, data, va, device, cfg, bank, log, 'evaluate'); np.savez(ev / 'predictions_val.npz', **P)
    finally: data.close()
    Sc = scores(P, data.contract.providers, log); R = reproduce(ev / 'predictions_val.npz')
    Sc.update(cohort=dict(kind=('development fold: held-out ' + cfg['development_fold']['kind'] + ' fold ' + str(cfg['development_fold']['fold']) + ' (seeded uniform rows within it)') if cfg.get('development_fold') else 'engineering validation cohort (seeded uniform rows within the frozen validation split); not the pilot population', val_rows=int(len(va)), val_rows_sha256=sha_array(va), bank_train_rows=int(len(tb)), bank_rows_sha256=sha_array(tb), development_fold=cfg.get('development_fold')),
              model=dict(run=str(run), binding=ck['binding'], best_epoch=ck['best_epoch'], variant=cfg.get('variant')), frozen=data.identity['frozen'], read_ledger=data.contract.ledger_record(), outer_test_rows_read=0, seconds=time.time() - t0, rss=mem(), empirical_validation='not_run', human_validation='not_run', reproduce=R)
    save_json(ev / 'scores.json', Sc); save_json(ev / 'reproduce.json', R); log('scores written: energy score (image, MC) ' + json.dumps({k: round(Sc['geography_energy_score'][f'image_{k}']['mean'], 4) for k in ('conditional', 'unconditional', 'single')}) + ' rank0 ' + str(round(Sc['geography_calibration']['conditional']['share_rank0'], 3))); return 0


def reproduce_stage(a, out, log):
    ev = out / 'evaluation' / (a.run or a.variant); R = reproduce(ev / 'predictions_val.npz'); Sc = load_json(ev / 'scores.json'); agree = {}
    pairs = (('scene_aligned_cosine_mean', Sc['scene_content']['aligned_cosine']['mean']), ('es_image_conditional_wmean', Sc['geography_energy_score']['image_conditional']['mean']), ('es_cell_conditional_wmean', Sc['geography_energy_score']['cell_conditional']['mean']), ('coverage_best_component_cos_wmean', Sc['geography_coverage_diagnostic']['best_component']['mean']), ('geo_nll_wmean', Sc['geography_density_diagnostics']['nll']['mean']))
    for k, v in pairs: agree[k] = dict(reproduced=R[k], reported=v, agree=bool(abs(R[k] - v) < 1e-6))
    if 'es_image_conditional_recomputed_from_samples' in R: agree['es_image_conditional_from_saved_samples'] = dict(max_abs_difference=R['es_image_conditional_recomputed_from_samples']['max_abs_difference_to_saved'], agree=bool(R['es_image_conditional_recomputed_from_samples']['max_abs_difference_to_saved'] < 5e-3))
    if 'rank0_share_recomputed' in R: agree['rank0_share'] = dict(reproduced=R['rank0_share_recomputed'], reported=R['rank0_share_saved'], agree=bool(abs(R['rank0_share_recomputed'] - R['rank0_share_saved']) <= 3.0 / 2000 + 1e-9), note='recomputed from float16 saved samples: a distance tie can flip the rank of a few rows (campaign 2, 2026-10-16 23:58: 1 row of 2,016); agreement within 3 rows of the saved cohort')
    save_json(ev / 'reproduce.json', dict(R, agreement=agree)); log('reproduce: ' + json.dumps({k: v['agree'] for k, v in agree.items()})); return 0 if all(x['agree'] for x in agree.values()) else 1
