"""The two separate map products and the coordinate boundary.

Observed comparable photographs: retrieved reference photographs at their recorded LV95 camera positions, one per capture (its best result),
counted in square cells of 50 / 200 / 800 m aligned to the 15 km footprint origin, over the eligible reference captures in each cell (the
photographic denominator). Cells without reference photographs are sampling gaps: they carry no value (never zero) and are listed only in the
coverage layer. No smoothing.

Modelled comparable conditions: the finished field (descriptive C export) at its registered node scales. Quantity: the mass that a law's
top-64 node summary gives the FIXED set of the k = 16 prototype photographs nearest the query's C latent (cosine), for the shared law, the
unknown-campaign/provider law and the observed snapping. The unsummarised remainder (rest) bounds what the top-64 summary omits. Withheld
nodes return no shared / predictive value; flags (support, comparability, weak bridge, prior sensitivity) are kept. It is a learned-
representation comparison, not a probability of the upload's origin, an empirical prevalence, a graph-match probability or a calibrated
confidence; whole image only (the model consumes the whole image's Q64 cells).

WGS84 (EPSG:4326, lon / lat) is produced only here, from EPSG:2056 with pyproj; display precision is not physical precision."""
import numpy as np

SCALES = (50.0, 200.0, 800.0)
K_PROTOTYPES = 16
MODEL_QUANTITY = ('mass that the node\'s law assigns to the fixed set of the 16 prototype photographs nearest the query\'s learned C latent '
                  '(cosine); NOT a probability of origin, an empirical prevalence, a graph-match probability or a calibrated confidence')
OBSERVED_QUANTITY = 'retrieved reference captures in the cell / eligible reference captures in the cell (one result per capture; cells without references are sampling gaps)'
_TR = {}


def transformer(inverse=False):
    if inverse not in _TR:
        from pyproj import Transformer
        _TR[inverse] = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True) if inverse else Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    return _TR[inverse]


def to_wgs84(e, n):
    lon, lat = transformer().transform(np.asarray(e, np.float64), np.asarray(n, np.float64)); return lon, lat


def to_lv95(lon, lat):
    e, n = transformer(True).transform(np.asarray(lon, np.float64), np.asarray(lat, np.float64)); return e, n


def swisstopo_approx(e, n):
    """swisstopo's approximate LV95 -> WGS84 formulas (about 1 m): an independent oracle for tests."""
    y = (np.asarray(e, np.float64) - 2600000) / 1e6; x = (np.asarray(n, np.float64) - 1200000) / 1e6
    lam = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y ** 3
    phi = 16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x - 0.0447 * y * y * x - 0.0140 * x ** 3
    return lam * 100 / 36, phi * 100 / 36


def bbox_lv95(bbox, crs, fp):
    """(e0, n0, e1, n1) LV95 clipped to the footprint, or None when outside. bbox in crs 'EPSG:2056' or 'EPSG:4326' (lon0, lat0, lon1, lat1)."""
    if bbox is None: return (fp['e_min'], fp['n_min'], fp['e_max'], fp['n_max']), False
    b = [float(x) for x in bbox]
    if crs == 'EPSG:4326':
        es, ns = to_lv95([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]]); b = [min(es), min(ns), max(es), max(ns)]
    elif crs != 'EPSG:2056': raise ValueError(f'unsupported crs {crs}')
    if b[2] <= b[0] or b[3] <= b[1]: raise ValueError('empty bounding box')
    c = [max(b[0], fp['e_min']), max(b[1], fp['n_min']), min(b[2], fp['e_max']), min(b[3], fp['n_max'])]
    if c[2] <= c[0] or c[3] <= c[1]: return None, True
    return tuple(c), c != b


def cell_of(e, n, scale, fp):
    return np.floor((np.asarray(e) - fp['e_min']) / scale).astype(np.int64), np.floor((np.asarray(n) - fp['n_min']) / scale).astype(np.int64)


def cell_polygon(ix, iy, scale, fp):
    e0, n0 = fp['e_min'] + ix * scale, fp['n_min'] + iy * scale; es = [e0, e0 + scale, e0 + scale, e0, e0]; ns = [n0, n0, n0 + scale, n0 + scale, n0]
    lon, lat = to_wgs84(es, ns); return dict(lv95=[[round(a, 2), round(b, 2)] for a, b in zip(es, ns)], wgs84=[[round(float(a), 7), round(float(b), 7)] for a, b in zip(lon, lat)])


class Coverage:
    """Eligible reference captures per cell and scale (the observed map's denominators)."""
    def __init__(self, refs, fp):
        self.fp = fp; e, n, cap = refs.camera_e.values, refs.camera_n.values, refs.capture.values; self.den = {}
        for s in SCALES:
            ix, iy = cell_of(e, n, s, fp); key = ix * 100000 + iy; d = {}
            u = np.unique(np.stack([key, cap], 1), axis=0)
            k, c = np.unique(u[:, 0], return_counts=True); self.den[s] = dict(zip(k.tolist(), c.tolist()))

    def layer(self, scale, box):
        s = float(scale); out = []
        for key, c in self.den[s].items():
            ix, iy = key // 100000, key % 100000; e0, n0 = self.fp['e_min'] + ix * s, self.fp['n_min'] + iy * s
            if e0 + s <= box[0] or e0 >= box[2] or n0 + s <= box[1] or n0 >= box[3]: continue
            out.append(dict(cell=[int(ix), int(iy)], reference_captures=int(c), polygon=cell_polygon(ix, iy, s, self.fp)))
        return out


def observed(results, refs, cov, scale, box, top_n=200):
    """results: ranked list of (reference position, score, rank) already restricted to the viewport. One per capture (its best), top_n captures."""
    s = float(scale)
    if s not in cov.den: raise ValueError(f'scale {scale} not in {SCALES}')
    seen, keep = set(), []
    for pos, score, rank in results:
        c = int(refs.capture.values[pos])
        if c in seen: continue
        seen.add(c); keep.append((pos, score, rank))
        if len(keep) >= top_n: break
    pos = np.array([k[0] for k in keep], np.int64)
    if not len(pos): return dict(quantity=OBSERVED_QUANTITY, scale_m=s, cells=[], points=[], matched_captures=0)
    e, n = refs.camera_e.values[pos], refs.camera_n.values[pos]; ix, iy = cell_of(e, n, s, cov.fp); key = ix * 100000 + iy
    cells = []
    for k in np.unique(key):
        m = key == k; den = cov.den[s].get(int(k), 0); a, b = int(k // 100000), int(k % 100000)
        cells.append(dict(cell=[a, b], matched_captures=int(m.sum()), reference_captures=int(den), share=round(m.sum() / den, 6) if den else None, best_rank=int(min(keep[i][2] for i in np.flatnonzero(m))), polygon=cell_polygon(a, b, s, cov.fp)))
    lon, lat = to_wgs84(e, n)
    pts = [dict(rank=int(r), reference_id=refs.observation_id.values[p], score=round(float(sc), 6), provider=refs.provider.values[p], captured_at=refs.captured_at.values[p], capture=int(refs.capture.values[p]),
                lv95=[round(float(ee), 2), round(float(nn), 2)], wgs84=[round(float(lo), 7), round(float(la), 7)]) for (p, sc, r), ee, nn, lo, la in zip(keep, e, n, lon, lat)]
    return dict(quantity=OBSERVED_QUANTITY, scale_m=s, viewport_lv95=[round(x, 2) for x in box], cells=cells, points=pts, matched_captures=len(keep), denominator='eligible reference captures per cell (coverage layer)', smoothing='none',
                note='duplicate views of one capture count once; viewport filtering changes the eligible candidates, not the query representation or the meaning of a score')


class ModelMap:
    """Per-node masses of the finished field for a query latent (JFQuery instantiated once by the caller). With exact node laws (built and
    equivalence-tested by build_model_nodes.py) the mass is exact; the export's top-64 summary mass (the verified JFQuery route, a lower
    bound) is always reported beside it."""
    def __init__(self, q, laws_dir=None):
        self.q = q; self.ok = {s: q._rankable(q.nodes[s])[0] for s in q.nodes}; self.laws = {}; self.laws_identity = None
        if laws_dir is not None:
            from pathlib import Path
            import json, hashlib
            d = Path(laws_dir); man = json.loads((d / 'manifest.json').read_text())
            if man.get('status') != 'complete': raise ValueError('exact node laws incomplete')
            for name, h in man['files'].items():
                if hashlib.sha256((d / name).read_bytes()).hexdigest() != h: raise ValueError(f'exact node laws altered: {name}')
                z = np.load(d / name); s = float(name[6:-4]); self.laws[s] = {k: z[k] for k in ('shared', 'unknown_campaign_provider', 'observed')}
                if not np.array_equal(z['centres'], q.nodes[s]['centres']): raise ValueError(f'exact node laws: centres differ at {s}')
            self.laws_identity = dict(dir=str(d), equivalence={k: {kk: vv['passed'] for kk, vv in v.items()} for k, v in man['equivalence'].items()})

    def latent(self, inp):
        import torch
        m = self.q.models['sc']; t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[None], dtype=dt)
        with torch.no_grad(): e = m.adapter(t(inp['u']), t(inp['pos']), t(inp['ok'], torch.bool), t(inp['rel']))[0].numpy()
        return e

    def prototypes(self, e, k=K_PROTOTYPES):
        eh = e / np.linalg.norm(e); s = self.q.Ehat @ eh; near = np.argsort(-s)[:k]; return near, s[near]

    def query(self, inp, scale, box=None, law='all'):
        s = float(scale)
        if s not in self.q.nodes: raise ValueError(f'scale {scale} not in {sorted(self.q.nodes)}')
        e = self.latent(inp); near, cosv = self.prototypes(e); nd = self.q.nodes[s]; c = nd['centres']
        inb = np.ones(len(c), bool) if box is None else (c[:, 0] >= box[0]) & (c[:, 0] <= box[2]) & (c[:, 1] >= box[1]) & (c[:, 1] <= box[3])
        mass = {lw: (np.isin(nd[f'{lw}_atoms'], near) * nd[f'{lw}_weights']).sum(1) for lw in ('shared', 'predictive_any', 'observed')}
        ex = None
        if s in self.laws: L = self.laws[s]; ex = {lw: L[k][:, near].astype(np.float64).sum(1) for lw, k in (('shared', 'shared'), ('predictive_any', 'unknown_campaign_provider'), ('observed', 'observed'))}
        def law_rec(lw, j, restkey):
            r = dict(summary_mass=round(float(mass[lw][j]), 6), unsummarised_rest=round(float(nd[restkey][j]), 6))
            r['mass'] = round(float(ex[lw][j]), 6) if ex is not None else None
            return r
        lon, lat = to_wgs84(c[:, 0], c[:, 1]); feats = []
        for j in np.flatnonzero(inb):
            wh = bool(nd['withheld'][j]); comp = str(nd['comparability_names'][nd['comparability'][j]])
            f = dict(node=int(j), lv95=[round(float(c[j, 0]), 2), round(float(c[j, 1]), 2)], wgs84=[round(float(lon[j]), 7), round(float(lat[j]), 7)], neighbourhood_radius_m=s,
                     captures=int(nd['captures'][j]), campaigns=int(nd['campaigns'][j]), flag=str(nd['flag_names'][nd['flag'][j]]), comparability=comp, rankable=bool(self.ok[s][j]),
                     bridge=str(nd['bridge_names'][nd['bridge'][j]]), prior_sensitive=bool(nd['prior_sensitive'][j]), withheld=wh,
                     shared=None if wh else law_rec('shared', j, 'shared_rest'), unknown_campaign_provider=None if wh else law_rec('predictive_any', j, 'predictive_any_rest'),
                     observed_snapping=law_rec('observed', j, 'observed_rest'))
            if wh: f['withheld_reason'] = f"{f['flag']}: the shared / campaign split is not supported here (observed snapping kept)"
            feats.append(f)
        protos = [dict(self.q._atom(int(a)), prototype_id=int(a), latent_cosine=round(float(v), 6), words=self.q._atom_words(int(a))['terms'][:4]) for a, v in zip(near, cosv)]
        return dict(quantity=MODEL_QUANTITY, scale_m=s, mass_fields=dict(mass='exact: the node\'s full law (rebuilt with the export rule; its top-64 summaries are tested equal to the export node files)' if ex is not None else None,
                                                                    summary_mass='the verified export route (JFQuery.photo_latent): mass within the node\'s stored top-64 summary; a LOWER bound', unsummarised_rest='law mass outside the stored top-64 summary'), laws=dict(shared='registered joint field C, shared component (zero code: the capture-weighted central campaign; a convention)', unknown_campaign_provider='law for a NEW campaign with unknown provider (averaged over fitted campaign codes)', observed_snapping='the fit photographs near the node snapped to their nearest prototype (observation-derived, in the model\'s prototype space)'),
                    prototypes=protos, latent_norm=round(float(np.linalg.norm(e)), 4), nodes=feats, ranking_rule='compare places only among rankable nodes (reported, main overlap component); other-component nodes are not comparable; withheld nodes carry no shared value',
                    sensitivity=dict(prior_sensitive='per node, from the export (ED(shared, 8x weaker prior) > 0.25 ED(shared, overall))', residual_free_and_weak_prior_fields='retained in the export (C_free, C_weak); their per-node summaries are not separately mapped'),
                    support_note='outside the export nodes (no fit photograph within the radius) nothing is returned; the 15 km frame bounds every query', whole_image_only=True)
