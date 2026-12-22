"""The observation table, its bound sidecars, the protocols, the campaign-capped weights and the campaign / provider index of a fit set.

Table (SCTable): the SAME fixed teacher targets, exact LV95 camera positions and identities as the r3 Table (one certified campaign-2 cache,
payload digests verified chunk by chunk by the certified reader), with one deliberate difference in the sidecar policy: the capture-time
sidecar is COPIED from the completed r3 generation after its payload digest is verified, and on every load it is verified by its own recorded
sha256, the partition by its recorded sha256 and the images ledger by its recorded size / mtime WHEN THAT DRIVE IS MOUNTED (EXTERNAL_1 has
dropped off USB before; an absent ledger is recorded, never silently ignored, and the immutable sidecar payload is still bound by its digest).
So a production run needs no EXTERNAL_1 access. The table identity must equal the r3 table identity (checked by the inputs stage).

View sidecar: per row, the view / orientation metadata that the images ledger actually records (provider_view, image_type and whether an
absolute heading exists), built once and bound by digest. It is DISCLOSURE ONLY: orientation is not used by any model (it is absent for user
photographs and only relative for Google), and its availability and mismatch are reported by provider and campaign.

Protocols: campaign_fold:k is the r3 resolver unchanged (rows must equal the r3 inputs identity); descriptive_campaign is new: all frozen
training rows with a CAMPAIGN-grouped stop slice drawn by the same rule as the campaign folds (the shared/campaign field stops on unseen
campaigns), the stop rows scored as the in-sample description's held-out campaigns. The outer test is never read: the cache holds only the
frozen train / validation rows, and every cache row must carry partition split 0 or 1."""
import shutil
from pathlib import Path
import numpy as np, pandas as pd
from .common import CACHE_ROOT, FOLDS, PARTITION, IMAGES, OUT, R3_OUT, FOOTPRINT, sha_file, sha_array, load_json, save_json, now
from biel_field_ms_r3 import data as R3D

TARGET_KEYS, RELATION_KEYS, SIDECAR_SCHEMA = R3D.TARGET_KEYS, R3D.RELATION_KEYS, R3D.SIDECAR_SCHEMA
VIEW_SCHEMA = 1
PROVIDER_NAMES = ('apple', 'commons', 'flickr', 'google', 'mapillary')   # the partition's provider strings in factorised (sorted) order


def sidecar_path(out): return Path(out) / 'inputs' / 'capture_time_sidecar.parquet'
def view_sidecar_path(out): return Path(out) / 'inputs' / 'view_sidecar.parquet'


def copy_sidecar_from(source_out, out, log=print):
    """Copy a verified capture-time sidecar (payload + record) from another generation folder; the source payload must match its record and
    the copy must match the source byte for byte. An existing sidecar in `out` is verified, never replaced."""
    src, dst = sidecar_path(source_out), sidecar_path(out)
    if dst.exists() or dst.with_suffix('.json').exists():
        m = load_json(dst.with_suffix('.json'))
        if sha_file(dst) != m['sidecar_sha256']: raise ValueError('sidecar refused: payload differs from its recorded sha256')
        return m
    m = load_json(src.with_suffix('.json'))
    if m.get('schema') != SIDECAR_SCHEMA: raise ValueError(f'source sidecar schema {m.get("schema")} != {SIDECAR_SCHEMA}')
    if sha_file(src) != m['sidecar_sha256']: raise ValueError('source sidecar refused: payload differs from its recorded sha256')
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + '.tmp'); shutil.copyfile(src, tmp); tmp.replace(dst)
    if sha_file(dst) != m['sidecar_sha256']: raise ValueError('sidecar copy differs from its source digest')
    rec = dict(m, copied_from=str(src), copied=now()); save_json(dst.with_suffix('.json'), rec); log(f'sidecar copied from {src} ({m["sidecar_sha256"][:12]})'); return rec


def load_sidecar(rows, out, partition_sha=None):
    """Verify and load the capture-time sidecar of `out` (see module note). Returns (frame, record, check)."""
    p = sidecar_path(out); meta = p.with_suffix('.json')
    if not (p.exists() and meta.exists()): raise ValueError('sidecar refused: payload or its record is missing (the inputs stage copies it)')
    m = load_json(meta)
    if m.get('schema') != SIDECAR_SCHEMA: raise ValueError('sidecar refused: schema differs')
    if sha_file(p) != m['sidecar_sha256']: raise ValueError('sidecar refused: payload differs from its recorded sha256')
    psha = partition_sha or sha_file(PARTITION)
    if m['sources']['partition_sha256'] != psha: raise ValueError('sidecar refused: partition changed')
    check = dict(payload='verified', partition='verified')
    if Path(IMAGES).exists():
        st = Path(IMAGES).stat()
        if m['sources'].get('images_size') != st.st_size or m['sources'].get('images_mtime_ns') != st.st_mtime_ns: raise ValueError('sidecar refused: images ledger changed since the sidecar was built')
        check['images_ledger'] = 'verified (size / mtime)'
    else: check['images_ledger'] = 'not mounted: unverifiable now; the sidecar payload is bound by its sha256 and was verified against the ledger when built'
    if m['rows_sha256'] != sha_array(np.asarray(rows, np.int64)): raise ValueError('sidecar refused: rows differ')
    return pd.read_parquet(p), m, check


class SCTable:
    """All cache rows (train + validation) in ascending row order with the fields the fields need (the r3 Table's fields and identity)."""
    def __init__(self, cache='prod_geo_detached', out=OUT, log=print, with_view=False):
        import biel_field.codes as CD
        from biel_field_ms_r3.relations import relation_profiles
        self.cache_name = cache; folder = CACHE_ROOT / cache; c = CD.Cache(folder)
        if not c.complete(): raise ValueError(f'cache incomplete: {folder}')
        keys = list(TARGET_KEYS) + list(RELATION_KEYS); C = c.load(keys)   # payload digests verified per chunk by the certified reader
        self.manifest = C['manifest']; self.content_sha256 = C.get('content_sha256') or self.manifest.get('content_sha256')
        for k in keys: setattr(self, k, C[k])
        self.y_rel = relation_profiles(self.relations, self.pair_a, self.pair_b, self.part_geometry); self.relations = self.pair_a = self.pair_b = self.part_geometry = None
        self.coords_normalised = np.asarray(C['coords'], np.float64); self.n = len(self.rows); self.V = int(self.manifest['V']); self.D = int(self.manifest['D'])
        if not np.all(np.diff(self.rows) > 0): raise ValueError('cache rows are not strictly ascending')
        if not np.all(self.coords_ok): raise ValueError('rows without camera coordinates')
        if not set(np.unique(self.split).tolist()) <= {0, 1}: raise ValueError('cache holds a row outside the frozen train / validation splits (outer test sealed)')
        psha = sha_file(PARTITION); sc, self.sidecar_meta, self.sidecar_check = load_sidecar(self.rows, out, psha)
        if not np.array_equal(sc.row.values, self.rows): raise ValueError('sidecar row order differs from the cache')
        fp = load_json(FOOTPRINT); hw = fp['width_m'] / 2; self.coords = np.stack([sc.camera_e.values, sc.camera_n.values], 1).astype(np.float64)
        dev = np.abs(self.coords_normalised * hw + np.asarray(fp['center'], np.float64) - self.coords).max()
        if not np.isfinite(dev) or dev > 0.05: raise ValueError(f'camera positions disagree with the cache coordinates ({dev:.4f} m)')
        self.coords_check_max_abs_m = float(dev)
        self.observation_id = sc.observation_id.values; self.captured_at = sc.captured_at.values; self.campaign_key = sc.campaign_key.values; self.campaign_date_known = sc.campaign_date_known.values.astype(bool)
        self.campaign = pd.factorize(pd.Series(self.campaign_key), sort=True)[0].astype(np.int64); self.provider_name = sc.provider.values
        if sorted(set(self.provider_name.tolist())) != list(PROVIDER_NAMES): raise ValueError(f'unexpected providers {sorted(set(self.provider_name.tolist()))}')
        if not np.array_equal(np.asarray(self.provider), pd.Series(self.provider_name).map({p: i for i, p in enumerate(PROVIDER_NAMES)}).values): raise ValueError('cache provider codes differ from the sidecar provider names')
        self.identity = dict(cache=cache, cache_content_sha256=self.content_sha256, cache_version=self.manifest.get('version'), code_support=self.manifest.get('code_support'),
                             rows=int(self.n), rows_sha256=sha_array(self.rows), data_identity=self.manifest.get('data_identity', {}).get('partition_sha256'),
                             sidecar_sha256=self.sidecar_meta['sidecar_sha256'], sidecar_sources=self.sidecar_meta['sources'], targets=self.manifest.get('targets'), V=self.V, D=self.D,
                             coordinates=dict(source='frozen partition camera_e / camera_n (EPSG:2056, metres)', max_abs_vs_cache_m=self.coords_check_max_abs_m),
                             outer_test_rows=0)
        self.view = load_view_sidecar(self.rows, out) if with_view else None
        log(f'table: {self.n} rows from {cache} (content {str(self.content_sha256)[:12]}), campaigns {int(self.campaign.max()) + 1}; sidecar {self.sidecar_check}')

    def bands(self, idx): return np.asarray(self.y_bands[idx], np.float32)
    def img(self, idx): return np.asarray(self.y_img[idx], np.float32)
    def rel(self, idx): return np.asarray(self.y_rel[idx], np.float32)
    def space(self, name): return {'bands': self.y_bands, 'img': self.y_img, 'rel': self.y_rel}[name]


# ---------------------------------------------------------------------------------------------------------------- view sidecar (disclosure)
def build_view_sidecar(T, out, log=print, source_out=None):
    """Per row: provider_view, image_type and the orientation source the ledger records. Built once from the images ledger (or copied from
    `source_out` after verification); immutable and bound by its digest afterwards."""
    import json
    import pyarrow.parquet as pq
    p = view_sidecar_path(out); meta = p.with_suffix('.json')
    if p.exists() or meta.exists(): return load_view_sidecar(T.rows, out, meta_only=True)
    if source_out is not None and view_sidecar_path(source_out).exists():
        sp = view_sidecar_path(source_out); sm = load_json(sp.with_suffix('.json'))
        if sha_file(sp) != sm['view_sidecar_sha256'] or sm['rows_sha256'] != sha_array(T.rows): raise ValueError('source view sidecar refused (digest or rows differ)')
        p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + '.tmp'); shutil.copyfile(sp, tmp); tmp.replace(p)
        if sha_file(p) != sm['view_sidecar_sha256']: raise ValueError('view sidecar copy differs from its source digest')
        save_json(meta, dict(sm, copied_from=str(sp), copied=now())); log('view sidecar copied'); return load_json(meta)
    st = Path(IMAGES).stat(); led = pq.read_table(IMAGES, columns=['observation_id', 'provider_view', 'image_type', 'metadata_json']).to_pandas().drop_duplicates('observation_id').set_index('observation_id')
    q = led.reindex(T.observation_id)
    if q.provider_view.isna().any(): raise ValueError('cache rows missing from the images ledger')
    src = np.full(T.n, 'none', dtype=object)
    for i in np.flatnonzero(np.isin(T.provider_name, ['apple', 'mapillary'])):
        s = q.metadata_json.values[i]
        try: m = json.loads(s) if isinstance(s, str) else {}
        except ValueError: m = {}
        if T.provider_name[i] == 'apple' and m.get('pano_orientation') is not None: src[i] = 'absolute: pano_orientation + face'
        elif T.provider_name[i] == 'mapillary' and m.get('compass_angle') is not None: src[i] = 'absolute: compass_angle'
    goo = (T.provider_name == 'google'); src[goo] = 'relative: face of the panorama (absolute heading not recorded)'
    t = pd.DataFrame(dict(row=T.rows, observation_id=T.observation_id, provider_view=q.provider_view.astype(str).values, image_type=q.image_type.astype(str).values, orientation_source=src))
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + '.tmp'); t.to_parquet(tmp, index=False); tmp.replace(p)
    rec = dict(schema=VIEW_SCHEMA, written=now(), rows=int(T.n), rows_sha256=sha_array(T.rows), view_sidecar_sha256=sha_file(p), sources=dict(images=str(IMAGES), images_size=st.st_size, images_mtime_ns=st.st_mtime_ns),
               use='disclosure only: orientation is not used by any model', availability={pv: dict(t[T.provider_name == pv].orientation_source.value_counts().to_dict()) for pv in PROVIDER_NAMES})
    save_json(meta, rec); log('view sidecar written: ' + str(rec['availability'])); return rec


def load_view_sidecar(rows, out, meta_only=False):
    p = view_sidecar_path(out); m = load_json(p.with_suffix('.json'))
    if sha_file(p) != m['view_sidecar_sha256']: raise ValueError('view sidecar refused: payload differs from its recorded sha256')
    if m['rows_sha256'] != sha_array(np.asarray(rows, np.int64)): raise ValueError('view sidecar refused: rows differ')
    return m if meta_only else pd.read_parquet(p)


# ---------------------------------------------------------------------------------------------------------------- protocols
def load_folds(path=FOLDS): return dict(np.load(path)), sha_file(path)


def development_rows(T, folds):
    fr = folds['rows']; pos = np.searchsorted(fr, T.rows); return np.flatnonzero((pos < len(fr)) & (fr[np.minimum(pos, len(fr) - 1)] == T.rows) & (T.split == 0))


def resolve(T, protocol, folds, stop_share=0.1, seed=20261016):
    """Fit / stop / scored rows of a protocol plus the campaign UNIT of every table row (-1 outside the protocol's population; units merge
    provider x day campaigns that share a capture) used for own-campaign masking. campaign_fold:k is the r3 resolver unchanged."""
    if protocol.startswith('campaign_fold:'):
        pr = R3D.resolve_protocol(T, protocol, folds, stop_share, seed); unit, rep = R3D.campaign_units(T, development_rows(T, folds))
        pr['unit'] = unit; pr['units_report'] = rep; return pr
    if protocol != 'descriptive_campaign': raise ValueError(f'unknown protocol {protocol}')
    g = np.random.default_rng(seed); train_side = np.flatnonzero(T.split == 0); unit, rep = R3D.campaign_units(T, train_side)
    tu = np.unique(unit[train_side]); ncap = pd.Series(T.capture[train_side]).groupby(unit[train_side]).nunique(); target = stop_share * pd.Series(T.capture[train_side]).nunique(); got = 0; stop_units = []
    for uu in tu[g.permutation(len(tu))]:   # the campaign-fold stop rule (r3 resolve_protocol), applied to all frozen training rows
        c = int(ncap[uu])
        if got + c > 1.5 * target: continue
        stop_units.append(uu); got += c
        if got >= target: break
    is_stop = np.isin(unit[train_side], stop_units); fit, stop = train_side[~is_stop], train_side[is_stop]
    if not len(fit) or not len(stop): raise ValueError('descriptive_campaign: empty fit or stop set')
    R3D.separation(T, fit, stop, np.zeros(0, np.int64), unit=unit)
    disc = ('descriptive_campaign: all frozen training rows describe the observed field (in-sample); whole provider x capture-day campaigns '
            '(about 10 % of captures) are held out of fitting as the stop set, so the shared / campaign field stops on unseen campaigns; the stop '
            'rows are scored as the description\'s held-out campaigns. Not a held-out test of the whole design.')
    return dict(protocol=protocol, fit=fit, stop=stop, scored=np.zeros(0, np.int64), unit=unit, units_report=rep, disclosure=disc, stop_share=stop_share, seed=seed, stop_units=int(len(stop_units)),
                fit_rows_sha256=sha_array(T.rows[fit]), stop_rows_sha256=sha_array(T.rows[stop]), scored_rows_sha256=sha_array(T.rows[np.zeros(0, np.int64)]),
                sizes=dict(fit=int(len(fit)), stop=int(len(stop)), scored=0))


def evaluated_rows(pr):
    """The rows an evaluation scores: the held-out campaigns (campaign folds) or the stop campaigns (descriptive_campaign)."""
    return (pr['scored'], 'scored') if len(pr['scored']) else (pr['stop'], 'stop')


# ---------------------------------------------------------------------------------------------------------------- weights and indices
def capture_weights(capture, idx):
    """Capture weights in CAPTURE UNITS: each capture totals 1 over its views in idx (not normalised to mean 1)."""
    idx = np.asarray(idx); _, inv, cnt = np.unique(capture[idx], return_inverse=True, return_counts=True); return (1.0 / cnt[inv]).astype(np.float64)


def capped_weights(T, rows, unit, radius_m=50.0, tau=4.0, chunk=4096):
    """Campaign-capped capture weights (the balancing of the control and of the shared/campaign field): a capture's weight is
    min(1, tau / n) with n the number of captures of its OWN campaign unit within radius_m (itself included), split equally over its views.
    Dense consecutive captures of one drive (near-duplicate looks along a street) count as at most tau looks per neighbourhood; a sparse
    campaign keeps its capture weights; no capture is ever weighted above 1 (sparse or singleton campaigns are never inflated). Built from
    `rows` only (fit rows). Returns (row weights in capture units, report)."""
    from scipy.spatial import cKDTree
    rows = np.asarray(rows, np.int64); cap = T.capture[rows]; u, first, inv, cnt = np.unique(cap, return_index=True, return_inverse=True, return_counts=True)
    xy = np.add.reduceat(T.coords[rows][np.argsort(inv, kind='stable')], np.r_[0, np.cumsum(cnt)[:-1]], axis=0) / cnt[:, None]
    cu = unit[rows[first]]
    if (cu < 0).any(): raise ValueError('a weighted row has no campaign unit')
    if np.any(unit[rows] != cu[inv]): raise ValueError('a capture spans two campaign units')
    tree = cKDTree(xy); n_same = np.zeros(len(u), np.int64)
    for s in range(0, len(u), chunk):
        balls = tree.query_ball_point(xy[s:s + chunk], radius_m)
        for j, b in enumerate(balls): n_same[s + j] = int(np.sum(cu[np.asarray(b, np.int64)] == cu[s + j]))
    factor = np.minimum(1.0, float(tau) / n_same); w = factor[inv] / cnt[inv]
    prov = T.provider[rows[first]]
    rep = dict(radius_m=float(radius_m), tau=float(tau), captures=int(len(u)), capture_equivalents=float(factor.sum()), share_capped=float(np.mean(n_same > tau)),
               by_provider={PROVIDER_NAMES[p]: dict(captures=int((prov == p).sum()), capture_equivalents=float(factor[prov == p].sum()), median_same_campaign=float(np.median(n_same[prov == p])) if (prov == p).any() else None) for p in range(len(PROVIDER_NAMES))})
    return w.astype(np.float64), rep


def campaign_index(T, fit):
    """The residual index of a fit set: fit campaign keys (provider x day; an undated capture is its own key) -> 0..K-1, each key's provider,
    and the size-biased centring / mixture weights: omega_p (fit captures per provider) and omega_k|p (fit captures of k within its provider).
    Built from FIT rows only; a stop or scored campaign never receives a residual."""
    fit = np.asarray(fit, np.int64); keys, kidx = np.unique(T.campaign[fit], return_inverse=True); prov_of_key = np.zeros(len(keys), np.int64)
    first = pd.Series(np.arange(len(fit))).groupby(kidx).first().values; prov_of_key[:] = T.provider[fit[first]]
    if np.any(T.provider[fit] != prov_of_key[kidx]): raise ValueError('a campaign key spans two providers')
    caps = pd.Series(T.capture[fit]).groupby(kidx).nunique().reindex(np.arange(len(keys))).values.astype(np.float64)
    P = len(PROVIDER_NAMES); cp = np.bincount(prov_of_key, weights=caps, minlength=P)
    omega_p = cp / cp.sum(); omega_kp = caps / np.maximum(cp[prov_of_key], 1e-12)
    date_known = pd.Series(T.campaign_date_known[fit]).groupby(kidx).first().values.astype(bool)
    return dict(keys=keys, row_kidx=kidx.astype(np.int64), provider=prov_of_key, captures=caps, omega_p=omega_p, omega_kp=omega_kp, date_known=date_known,
                key_names=np.asarray([T.campaign_key[fit[f]] for f in first], dtype=object))


def separation_check(T, fit, stop, scored, unit):
    """Rows, captures and campaign units of fit / stop / scored pairwise disjoint (r3 separation, unit-level)."""
    R3D.separation(T, fit, stop, scored, unit=unit)
