"""Shared, CPU-testable measurement and dependency contract for scene graphs.

The campaign's integer-hex masks are NOT the paired pilot's packed-byte hex.
No legacy generation is upgraded by changing its receipt.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = 'scene_graph_v2_20260928'
LAYERS = (6, 12, 18, 24)
FAMILIES = ('measured.templated', 'open.bare')

def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def code_hashes():
    folder = Path(__file__).parent
    names = ('scene_graph_contract.py', 'scene_graph_pass.py', 'scene_graph_assemble.py',
             'scene_graph_words.py', 'scene_graph_verify.py', 'corpus_pass.py', 'depth_reliability.py')
    return {name: sha_file(folder / name) for name in names}

def cells_of(integer_hex):
    value = int(integer_hex, 16)
    if value < 0 or value >= 1 << 64:
        raise ValueError('mask is not uint64')
    return np.array([bool((value >> cell) & 1) for cell in range(64)])

def require_current(receipt):
    if not receipt.get('complete') or receipt.get('schema') != SCHEMA:
        raise ValueError('Legacy/incomplete measurement generation; re-extract into a new root')

def resume_matches(path, dependencies, outputs):
    if not Path(path).exists():
        return False
    rec = json.loads(Path(path).read_text())
    if rec.get('schema') != SCHEMA or rec.get('dependencies') != dependencies:
        raise ValueError(f'Stale checkpoint {path}; use a new generation root (old data preserved)')
    if not rec.get('complete'):
        return False
    for key, output in outputs.items():
        if not Path(output).exists() or sha_file(output) != rec.get(key):
            raise ValueError(f'Corrupt checkpoint output: {output}')
    return True

def spatial_measurements(labels, run, geo):
    """Registered full-pixel node summaries, excluding label 255 throughout.

    Reuses certified pooling, gravity, orientation and distance-tier primitives.
    Validity is exact pixel area, not a median of patch medians or uint8 shares.
    """
    import corpus_pass as CP
    run = dict(run)
    depth = np.asarray(run['depth'], np.float64)
    valid = np.asarray(run['mask'], bool) & np.isfinite(depth) & (depth > 0)
    run['mask'] = valid
    run['depth'] = np.where(valid, depth, np.inf)
    cd, cv, cn = CP.pool_cells(run['depth'], valid, run['normal'])
    estimated, count, resultant, horizon = CP.up_estimate(run, full=True)
    recorded = geo.get('recorded_gravity_up')
    up = np.asarray(recorded) if recorded is not None else estimated
    source = 2 if recorded is not None else (1 if estimated is not None else 0)
    normal = np.asarray(run['normal'])
    nvalid = valid & np.isfinite(normal).all(-1) & (np.linalg.norm(normal, axis=-1) > .5)
    classes = np.full(valid.shape, -1, np.int8)
    classes[nvalid] = CP.orientation_classes(normal[nvalid], CP.orientation_frame(up) if up is not None else None)
    shape = (len(labels), 8)
    out = {name: np.full(shape, np.nan, np.float32) for name in
           ('node_dist', 'node_logdepth_mad', 'node_logdepth_iqr', 'node_valid_share', 'node_normal_valid_share',
            'node_ground_geometry_m', 'node_ground_moge_m')}
    out.update(node_tier=np.full(shape, 255, np.uint8),
               node_orientation_shares=np.full((*shape, 4), np.nan, np.float32),
               node_orientation=np.full(shape, 5, np.uint8),
               node_horizon=np.full(shape, 3, np.uint8))
    # Above/below uses the registered rendered horizon only; an estimated horizon
    # stays in camera metadata, not silently substituted for a rendered horizon.
    hz = geo['cy_crop'] if geo['level_by_construction'] else None
    if hz is not None:
        below=(CP.EDGES[:-1]>=hz)[:,None]*np.ones((1,33),bool)
        ground=below & np.isfinite(cd) & (-cn[...,1]>=np.cos(np.deg2rad(CP.CFG['spatial']['ground_up_deg'])))
        h=CP.CFG['spatial']['camera_height_m_assumed'][geo['source']]
        cell_y=(CP.EDGES[:-1]+CP.EDGES[1:])/2
        ground_distance=h*geo['f_crop_px']/np.maximum(cell_y[:,None]-hz,1e-6)*np.ones((1,33))
    for li, slot in enumerate(labels):
        pixel_labels = np.asarray(slot)[CP.PIX_CELL].reshape(valid.shape)
        for j in range(8):
            support = pixel_labels == j
            total = int(support.sum())
            if not total:
                continue
            selected = support & valid
            share = selected.sum() / total
            out['node_valid_share'][li, j] = share
            out['node_normal_valid_share'][li, j] = (support & nvalid).sum() / total
            if hz is not None:
                ys = np.nonzero(support)[0] + .5
                out['node_horizon'][li, j] = 0 if ys.max() < hz else (1 if ys.min() > hz else 2)
                ground_cells=ground & (np.asarray(slot).reshape(33,33)==j)
                if ground_cells.any():
                    out['node_ground_geometry_m'][li,j]=np.median(ground_distance[ground_cells])
                    out['node_ground_moge_m'][li,j]=np.median(cd[ground_cells])
            if share < .5:
                continue
            values = depth[selected]
            med = float(np.median(values)); ld = np.log(values)
            out['node_dist'][li, j] = med
            out['node_logdepth_mad'][li, j] = 1.4826 * np.median(np.abs(ld - np.median(ld)))
            out['node_logdepth_iqr'][li, j] = np.subtract(*np.percentile(ld, [75, 25]))
            out['node_tier'][li, j] = int(CP.node_tiers(np.array([med]), geo['crop_hfov_deg'] is not None)[0]) - 1
            if (support & nvalid).sum() >= .5 * total:
                counts = np.bincount(classes[support & nvalid], minlength=4)
                shares = counts / counts.sum()
                out['node_orientation_shares'][li, j] = shares
                out['node_orientation'][li, j] = int(shares.argmax()) if shares.max() > .5 else 4
    camera = dict(geo, gravity_source=CP.GRAVITY_SOURCES[source], gravity_source_code=source,
                  gravity_up=None if up is None else np.asarray(up).tolist(),
                  gravity_reason='fewer than required qualifying pixels; camera-axis fallback' if source == 0 else '',
                  moge_horizon=horizon, up_qualifying_pixels=count,
                  up_resultant=float(resultant) if np.isfinite(resultant) else None,
                  intrinsics=np.asarray(run['intrinsics']).tolist())
    return dict(out, cell_depth=cd.astype(np.float32), cell_valid=cv.astype(np.float32),
                cell_normals=cn.astype(np.float32)), camera

def boundary_evidence(slot, cell_depth, a, b, band=1.25):
    """Four-neighbor discontinuity, with the registered at-least-one-finite rule.

    Infinite depth contributes to discontinuity but never establishes direction.
    Direction is subsequently gated by valid node depths and metric/rough tiers.
    """
    lab = np.asarray(slot).reshape(33, 33)
    dep = np.asarray(cell_depth).reshape(33, 33)
    va, vb = [], []
    for la, lb, da, db in ((lab[:, :-1], lab[:, 1:], dep[:, :-1], dep[:, 1:]),
                           (lab[:-1], lab[1:], dep[:-1], dep[1:])):
        ab = (la == a) & (lb == b); ba = (la == b) & (lb == a)
        va.extend(da[ab]); vb.extend(db[ab]); va.extend(db[ba]); vb.extend(da[ba])
    va, vb = np.asarray(va), np.asarray(vb)
    valid = np.isfinite(va) | np.isfinite(vb)
    with np.errstate(invalid='ignore', divide='ignore'):
        jump = np.maximum(va, vb) / np.minimum(va, vb) > band
    n = int(valid.sum()); jumps = int((valid & jump).sum())
    return dict(boundary_pairs=len(va), boundary_valid_pairs=n, boundary_jump_pairs=jumps,
                boundary_jump_share=jumps / n if n else None,
                boundary_relation=('occlusion_boundary' if jumps > n / 2 else 'touching') if n else None,
                boundary_reason='' if n else ('no shared four-neighbor boundary' if not len(va) else 'no finite boundary depth'))
