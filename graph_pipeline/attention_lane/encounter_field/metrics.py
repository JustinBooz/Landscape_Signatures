"""Measurements on saved predictions, revision r2 (review finding E4 / F1 naming closed here). Predictions live on the fixed 33 x 33 query lattice,
computed before any target-derived mask; the scoring mask (target support, optionally the overlap exclusion) is applied to BOTH prediction and
observation afterwards. Primary: Euclidean distance between the concatenated means of unit features in the four 2 x 2 image bands, reusing
biel_field.targets.band_of / band_means with the lattice cell index as the cell id (an empty band is the zero vector on both sides and is flagged).
Companions: pooled content, centred bands, detailed per-cell error. Strata helpers: `metadata_angular_overlap` is a METADATA diagnostic (headings
and FOV only; it cannot establish shared surfaces under translation or occlusion) and is never called shared-visible; `inlier_supported_cells`
turns correspondence inlier points (crop pixels) into the qualified shared-surface cell set. `independent_numpy` is the test oracle."""
import numpy as np, torch
from .common import GRID, CROP


def _ops():
    import sys; from .common import LANE
    if str(LANE) not in sys.path: sys.path.insert(0, str(LANE))
    from biel_field import targets as T, evaluate as E
    return T, E


def band_vectors(U, ok):
    T, E = _ops(); B, N, D = U.shape; ci = torch.arange(N, device=U.device)[None].expand(B, -1); bands = T.band_of(ci, GRID)
    img = E.image_mean(U, ok); bm = T.band_means(U, ok, bands); empty = torch.stack([(ok & (bands == b)).sum(1) == 0 for b in range(T.N_BANDS)], 1)
    cen = (bm.reshape(B, T.N_BANDS, D) - img[:, None, :]) * (~empty)[..., None]; return dict(image=img, bands=bm, centred=cen.reshape(B, -1), empty=empty)


def score_pair(pred, obs, scored):
    """pred / obs (B, N, D) float (obs zero outside support), scored (B, N) bool -> per-row metrics (B,)."""
    pred = torch.nn.functional.normalize(pred.float(), dim=-1) * scored[..., None]; obs = torch.nn.functional.normalize(obs.float(), dim=-1) * scored[..., None]
    P, O = band_vectors(pred, scored), band_vectors(obs, scored); w = scored.float(); n = w.sum(1); d2 = ((pred - obs) ** 2).sum(-1); cos = (pred * obs).sum(-1)
    return dict(primary_band=torch.linalg.vector_norm(P['bands'] - O['bands'], dim=-1), pooled_content=torch.linalg.vector_norm(P['image'] - O['image'], dim=-1), centred_band=torch.linalg.vector_norm(P['centred'] - O['centred'], dim=-1),
                detail_sq=(d2 * w).sum(1) / n.clamp(min=1), detail_cos=(cos * w).sum(1) / n.clamp(min=1), scored_cells=n, empty_bands=O['empty'].sum(1).float())


def independent_numpy(pred, obs, scored):
    def u(a): nrm = np.linalg.norm(a, axis=-1, keepdims=True); return np.where(nrm > 0, a / np.maximum(nrm, 1e-12), 0.0)
    p = u(np.asarray(pred, np.float64)) * scored[:, None]; o = u(np.asarray(obs, np.float64)) * scored[:, None]; N = len(scored); r, c = np.arange(N) // GRID, np.arange(N) % GRID; band = (r >= GRID // 2) * 2 + (c >= GRID // 2)
    def bands(x):
        img = x[scored].mean(0) if scored.any() else np.zeros(x.shape[1]); out = []; emp = []
        for b in range(4):
            m = scored & (band == b); out.append(x[m].mean(0) if m.any() else np.zeros(x.shape[1])); emp.append(not m.any())
        return img, np.concatenate(out), np.concatenate([(o_ - img) * (not e) for o_, e in zip(out, emp)]), emp
    pi, pb, pc, _ = bands(p); oi, ob, oc, emp = bands(o)
    return dict(primary_band=float(np.linalg.norm(pb - ob)), pooled_content=float(np.linalg.norm(pi - oi)), centred_band=float(np.linalg.norm(pc - oc)), detail_sq=float(((p - o) ** 2).sum(-1)[scored].mean()) if scored.any() else 0.0,
                detail_cos=float((p * o).sum(-1)[scored].mean()) if scored.any() else 0.0, scored_cells=int(scored.sum()), empty_bands=int(sum(emp)))


def metadata_angular_overlap(target_heading, target_hfov, ctx_headings, ctx_hfovs):
    """METADATA diagnostic: lattice columns of the target view whose direction lies inside a context view's angular field (headings + FOV only).
    None when the target heading / FOV or every context heading / FOV is unknown. Not a visibility statement."""
    if not np.isfinite(target_heading) or not np.isfinite(target_hfov) or not any(np.isfinite(h) and np.isfinite(f) for h, f in zip(ctx_headings, ctx_hfovs)): return None
    cols = np.arange(GRID * GRID) % GRID; ang = target_heading + np.radians(target_hfov) * ((cols + 0.5) / GRID - 0.5); cov = np.zeros(GRID * GRID, bool)
    for h, f in zip(ctx_headings, ctx_hfovs):
        if not (np.isfinite(h) and np.isfinite(f)): continue
        d = np.angle(np.exp(1j * (ang - h))); cov |= np.abs(d) <= np.radians(f) / 2
    return cov


angular_coverage = metadata_angular_overlap   # r1 name


def overlap_excluded(target_face, target_hfov, ctx_faces, ctx_hfovs):
    """Same-panorama diagnostic: target columns inside a context face's angular field (recorded face angles and crop FOV): excluded from scoring."""
    cov = metadata_angular_overlap(np.radians(target_face), target_hfov, [np.radians(f) for f in ctx_faces], ctx_hfovs); return np.zeros(GRID * GRID, bool) if cov is None else cov


def inlier_supported_cells(points_xy, crop=CROP, grid=GRID):
    """Correspondence inlier points (K, 2) in crop pixels (x, y) -> boolean (grid * grid,) of cells holding at least one inlier: the qualified
    shared-surface stratum of that view (cells without an inlier are UNSUPPORTED, not 'unobserved')."""
    out = np.zeros(grid * grid, bool); p = np.asarray(points_xy, float)
    if len(p) == 0: return out
    r = np.clip((p[:, 1] * grid / crop).astype(int), 0, grid - 1); c = np.clip((p[:, 0] * grid / crop).astype(int), 0, grid - 1); out[r * grid + c] = True; return out
