"""The observation table of the multiscale field: fixed teacher targets, exact camera coordinates and verified identities, read from ONE
certified campaign-2 code cache (payload digests verified by the cache reader), joined to the frozen partition and to a bound
capture-time sidecar. Protocols reproduce the campaign-2 partitions exactly (same folds, same capture-grouped stop rule and seed), so every
comparison with the existing coordinate heads is paired on identical rows.

Identity notes (reported, never corrected): `capture` is the bundle's source_capture_group (a recorded capture point per provider; up to four
headings share one camera position). Recorded sequences exist for very few rows, so a provider x capture-day CAMPAIGN key is used as a
declared proxy for a capture sequence / drive; it is not a verified sequence, and an unparseable capture date makes the capture its own
campaign. Camera coordinates are observation locations, not object coordinates. The outer test is never read: the cache holds only the
frozen train / validation rows."""
from pathlib import Path
import numpy as np, pandas as pd
from .common import (CACHE_ROOT, FOLDS, PARTITION, IMAGES, OUT, sha_file, sha_array, digest, load_json, save_json, now)

TARGET_KEYS = ('rows', 'y_img', 'y_bands', 'presence', 'coords', 'coords_ok', 'weight', 'capture', 'block', 'provider', 'exterior', 'split')
RELATION_KEYS = ('relations', 'pair_a', 'pair_b', 'part_geometry')   # cached teacher relation labels + part geometry -> relation profiles (review F5)
PROVIDERS = None   # read from the partition (factorised, sorted) and recorded in the table identity
SIDECAR_SCHEMA = 3   # 2: exact LV95 camera positions (float64) from the frozen partition; 3 (r2): payload sha + ledger size / mtime verified on reuse


def sidecar_path(out=OUT): return Path(out) / 'inputs' / 'capture_time_sidecar.parquet'


def build_sidecar(rows, out=OUT, log=print):
    """observation_id / provider / captured_at / campaign for the cache rows, joined through the frozen partition (global_index -> observation_id)
    and the images ledger (observation_id -> captured_at). Written once, bound by the source hashes; a rerun refuses changed sources."""
    p = sidecar_path(out); meta = p.with_suffix('.json')
    src = dict(partition=str(PARTITION), partition_sha256=sha_file(PARTITION), images=str(IMAGES))
    if p.exists() or meta.exists():
        # IMMUTABLE once written (review F4): the payload must match its recorded sha256, the partition its recorded hash and the images
        # ledger its recorded size / mtime (a full re-hash of the 350 MB ledger would read the live campaign's disk on every load). A
        # mismatch is refused, never silently rebuilt; a rebuild requires deleting BOTH files, after which they are rebuilt from the bound sources.
        if not (p.exists() and meta.exists()): raise ValueError('sidecar refused: payload or its record is missing (delete both to rebuild)')
        m = load_json(meta)
        if m.get('schema') != SIDECAR_SCHEMA: raise ValueError('sidecar refused: older schema (delete both files to rebuild)')
        if sha_file(p) != m['sidecar_sha256']: raise ValueError('sidecar refused: payload differs from its recorded sha256')
        if m['sources']['partition_sha256'] != src['partition_sha256']: raise ValueError('sidecar refused: partition changed')
        st = Path(IMAGES).stat()
        if m['sources'].get('images_size') != st.st_size or m['sources'].get('images_mtime_ns') != st.st_mtime_ns: raise ValueError('sidecar refused: images ledger changed since the sidecar was built')
        if m['rows_sha256'] != sha_array(np.asarray(rows, np.int64)): raise ValueError('sidecar refused: rows differ')
        return pd.read_parquet(p), m
    import pyarrow.parquet as pq
    src['images_sha256'] = sha_file(IMAGES); st = Path(IMAGES).stat(); src['images_size'] = st.st_size; src['images_mtime_ns'] = st.st_mtime_ns; log(f'sidecar: images ledger hashed ({src["images_sha256"][:12]})')
    part = pd.read_parquet(PARTITION, columns=['observation_id', 'global_index', 'provider', 'camera_e', 'camera_n', 'source_capture_group', 'recorded_sequence_group', 'sequence_known', 'split'])
    q = part.set_index('global_index').reindex(np.asarray(rows, np.int64))
    if q.observation_id.isna().any(): raise ValueError('cache rows missing from the frozen partition')
    led = pq.read_table(IMAGES, columns=['observation_id', 'captured_at']).to_pandas().drop_duplicates('observation_id').set_index('observation_id')
    ca = led.reindex(q.observation_id.values).captured_at.astype('string').fillna('')
    day = ca.str.slice(0, 10).reset_index(drop=True); ok = (day.str.match(r'^\d{4}-\d{2}-\d{2}$') | day.str.match(r'^\d{4}-\d{2}$')).fillna(False).astype(bool); provider = q.provider.astype(str).values
    camp = np.where(ok.values, (pd.Series(provider, dtype='string') + '|' + day.reset_index(drop=True)).to_numpy(dtype=object), ('capture|' + q.source_capture_group.astype('string').reset_index(drop=True)).to_numpy(dtype=object))
    t = pd.DataFrame(dict(row=np.asarray(rows, np.int64), observation_id=q.observation_id.values, provider=provider, camera_e=q.camera_e.values.astype(np.float64), camera_n=q.camera_n.values.astype(np.float64), captured_at=ca.values, campaign_key=camp, campaign_date_known=ok.values,
                          recorded_sequence_group=q.recorded_sequence_group.astype('string').fillna('').values, sequence_known=q.sequence_known.fillna(False).astype(bool).values))
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + '.tmp'); t.to_parquet(tmp, index=False); tmp.replace(p)
    m = dict(schema=SIDECAR_SCHEMA, written=now(), rows=int(len(t)), rows_sha256=sha_array(np.asarray(rows, np.int64)), sources=src, sidecar_sha256=sha_file(p),
             campaign_definition='provider x capture day (captured_at[:10]); a capture with an unparseable date is its own campaign; a declared proxy for a capture sequence, NOT a verified sequence',
             date_known_share=float(ok.mean()), campaigns=int(pd.Series(camp).nunique()))
    save_json(meta, m); log(f'sidecar written: {len(t)} rows, {m["campaigns"]} campaigns, date known {m["date_known_share"]:.3f}'); return t, m


class Table:
    """All cache rows (train + validation) in ascending row order with the fields the field needs. `z` is loaded only when asked."""
    def __init__(self, cache='prod_geo_detached', with_z=False, out=OUT, log=print):
        import biel_field.codes as CD
        self.cache_name = cache; folder = CACHE_ROOT / cache; c = CD.Cache(folder)
        if not c.complete(): raise ValueError(f'cache incomplete: {folder}')
        keys = list(TARGET_KEYS) + list(RELATION_KEYS) + (['z'] if with_z else [])
        C = c.load(keys)   # payload digests verified per chunk by the certified reader (biel_field.codes.Cache.load)
        self.manifest = C['manifest']; self.content_sha256 = C.get('content_sha256') or self.manifest.get('content_sha256')
        for k in keys: setattr(self, k, C[k])
        from .relations import relation_profiles
        self.y_rel = relation_profiles(self.relations, self.pair_a, self.pair_b, self.part_geometry); self.relations = self.pair_a = self.pair_b = self.part_geometry = None
        if not with_z: self.z = None
        self.coords_normalised = np.asarray(C['coords'], np.float64); self.n = len(self.rows); self.V = int(self.manifest['V']); self.D = int(self.manifest['D'])
        if not np.all(np.diff(self.rows) > 0): raise ValueError('cache rows are not strictly ascending')
        if not np.all(self.coords_ok): raise ValueError('rows without camera coordinates: the field needs exact coordinates for every row')
        sc, self.sidecar_meta = build_sidecar(self.rows, out, log)
        if not np.array_equal(sc.row.values, self.rows): raise ValueError('sidecar row order differs from the cache')
        # exact LV95 camera positions (metres) from the frozen partition; the cache's coordinates are normalised by the footprint half-width:
        # the two must agree to the float32 rounding of the cache (checked on every row) before any distance in metres is computed
        from .common import FOOTPRINT
        fp = load_json(FOOTPRINT); hw = fp['width_m'] / 2; self.coords = np.stack([sc.camera_e.values, sc.camera_n.values], 1).astype(np.float64)
        dev = np.abs(self.coords_normalised * hw + np.asarray(fp['center'], np.float64) - self.coords).max()
        if not np.isfinite(dev) or dev > 0.05: raise ValueError(f'camera positions disagree with the cache coordinates ({dev:.4f} m)')
        self.coords_check_max_abs_m = float(dev)
        self.observation_id = sc.observation_id.values; self.captured_at = sc.captured_at.values; self.campaign_key = sc.campaign_key.values
        self.campaign = pd.factorize(pd.Series(self.campaign_key), sort=True)[0].astype(np.int64); self.provider_name = sc.provider.values
        self.identity = dict(cache=cache, cache_content_sha256=self.content_sha256, cache_version=self.manifest.get('version'), code_support=self.manifest.get('code_support'),
                             rows=int(self.n), rows_sha256=sha_array(self.rows), data_identity=self.manifest.get('data_identity', {}).get('partition_sha256'),
                             sidecar_sha256=self.sidecar_meta['sidecar_sha256'], sidecar_sources=self.sidecar_meta['sources'], targets=self.manifest.get('targets'), V=self.V, D=self.D,
                             coordinates=dict(source='frozen partition camera_e / camera_n (EPSG:2056, metres)', max_abs_vs_cache_m=self.coords_check_max_abs_m),
                             outer_test_rows=0)
        log(f'table: {self.n} rows from {cache} (content {str(self.content_sha256)[:12]}), campaigns {int(self.campaign.max()) + 1}')

    def bands(self, idx): return np.asarray(self.y_bands[idx], np.float32)
    def img(self, idx): return np.asarray(self.y_img[idx], np.float32)
    def rel(self, idx): return np.asarray(self.y_rel[idx], np.float32)
    def space(self, name): return {'bands': self.y_bands, 'img': self.y_img, 'rel': self.y_rel}[name]


def capture_weights(capture, idx):
    """Equal total weight per capture within idx (1 / views of that capture in idx); mean weight 1."""
    idx = np.asarray(idx); _, inv, cnt = np.unique(capture[idx], return_inverse=True, return_counts=True); w = 1.0 / cnt[inv]; return (w / w.mean()).astype(np.float64)


def load_folds(path=FOLDS): return dict(np.load(path)), sha_file(path)


def campaign_units(T, dev):
    """Independence units for campaign-disjoint protocols: provider x capture-day campaigns (Google: provider x month, the date precision
    Google publishes) merged when a capture spans two of them (connected components of the campaign-capture graph), over the development
    rows dev. Returns a unit id per table row (-1 outside dev) and a report."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    dev = np.asarray(dev, np.int64); camp = T.campaign[dev]; cap = pd.factorize(T.capture[dev])[0]; nc = int(T.campaign.max()) + 1; nk = int(cap.max()) + 1
    G = coo_matrix((np.ones(len(dev)), (camp, nc + cap)), shape=(nc + nk, nc + nk)).tocsr(); ncomp, lab = connected_components(G, directed=False)
    unit = np.full(T.n, -1, np.int64); unit[dev] = pd.factorize(lab[camp])[0]; spans = int(len(np.unique(camp)) - len(np.unique(unit[dev])))
    return unit, dict(campaigns=int(len(np.unique(camp))), units=int(len(np.unique(unit[dev]))), campaigns_merged_by_shared_captures=spans)


def campaign_folds(T, dev, k=5, seed=20261016):
    """Balanced campaign folds: units sorted by capture count (descending; ties in a seeded order) and each assigned to the fold holding the
    fewest captures so far. One provider-day can exceed 1/k of the captures; it then forms a fold of its own (reported)."""
    unit, rep = campaign_units(T, dev); dv = np.asarray(dev, np.int64); u = unit[dv]; ncap = pd.Series(T.capture[dv]).groupby(u).nunique().sort_index().values
    order = np.lexsort((np.random.default_rng(seed).permutation(len(ncap)), -ncap)); load = np.zeros(k, np.int64); fold_of_unit = np.zeros(len(ncap), np.int64)
    for i in order: f = int(np.argmin(load)); fold_of_unit[i] = f; load[f] += ncap[i]
    fold = np.full(T.n, -1, np.int64); fold[dv] = fold_of_unit[u]
    rep.update(k=k, seed=seed, captures_per_fold=load.tolist(), units_per_fold=np.bincount(fold_of_unit, minlength=k).tolist(), largest_unit_captures=int(ncap.max()),
               rows_per_fold=np.bincount(fold[dv], minlength=k).tolist(), fold_sha256=sha_array(fold))
    return fold, unit, rep


def resolve_protocol(T, protocol, folds=None, stop_share=0.1, seed=20261016):
    """Identical to biel_field.readout.resolve_protocol (same fold arrays, same capture-grouped stop draw, same seed), plus 'descriptive':
    every frozen training row on the fit side with a capture-grouped stop slice, nothing scored out of sample (in-sample description,
    leave-own-capture-out). Returns fit / stop / scored index arrays into the table and their row hashes."""
    rows, split, cap = T.rows, T.split, T.capture; g = np.random.default_rng(seed)
    if protocol.startswith('campaign_fold:'):
        # review F1: fit, stop and scored rows disjoint at the CAMPAIGN unit (provider x capture day, merged over shared captures); the stop
        # set is campaign-grouped too. Development rows only (the frozen training side inside the development folds; the outer test sealed).
        k = int(protocol.split(':')[1]); fr = folds['rows']; pos = np.searchsorted(fr, rows); inside = (pos < len(fr)) & (fr[np.minimum(pos, len(fr) - 1)] == rows) & (split == 0)
        dev = np.flatnonzero(inside); fold, unit, rep = campaign_folds(T, dev, 5, seed); train_side = np.flatnonzero(inside & (fold != k)); scored = np.flatnonzero(inside & (fold == k))
        tu = np.unique(unit[train_side]); ncap = pd.Series(T.capture[train_side]).groupby(unit[train_side]).nunique(); target = stop_share * pd.Series(T.capture[train_side]).nunique(); got = 0; stop_units = []
        for uu in tu[g.permutation(len(tu))]:
            c = int(ncap[uu])
            if got + c > 1.5 * target: continue
            stop_units.append(uu); got += c
            if got >= target: break
        is_stop = np.isin(unit[train_side], stop_units); fit, stop = train_side[~is_stop], train_side[is_stop]
        if not len(fit) or not len(stop) or not len(scored): raise ValueError(f'protocol {protocol}: empty fit, stop or scored set')
        separation(T, fit, stop, scored, unit=unit)
        disc = (f'campaign fold {k}: whole provider x capture-day campaigns held out (Google: provider x month), merged when a capture spans two; fit, '
                'stop and scored rows disjoint at that unit. Proxy, not proven independence: the same operator or rig on another day, and photographs '
                'of the same place by other campaigns, remain on the fit side by design (that is the transfer being tested). Recorded sequences '
                'cover ~0.2 % of rows and are nested in this unit.')
        return dict(protocol=protocol, fit=fit, stop=stop, scored=scored, disclosure=disc, stop_share=stop_share, seed=seed, campaign_folds=rep, stop_units=int(len(stop_units)),
                    fit_rows_sha256=sha_array(rows[fit]), stop_rows_sha256=sha_array(rows[stop]), scored_rows_sha256=sha_array(rows[scored]), sizes=dict(fit=int(len(fit)), stop=int(len(stop)), scored=int(len(scored))))
    if protocol in ('readout_only', 'descriptive'):
        train_side = np.flatnonzero(split == 0); scored = np.flatnonzero(split == 1) if protocol == 'readout_only' else np.zeros(0, np.int64)
        disc = ('readout-only: scored = the frozen validation rows (block-disjoint 500 m blocks); not capture persistence inside seen territory' if protocol == 'readout_only'
                else 'descriptive: all frozen training rows describe the observed field (in-sample; each row is scored leave-own-capture-out); not a held-out test')
    else:
        kind, k = protocol.split(':'); kind = kind.replace('_fold', ''); k = int(k)
        if folds is None: raise ValueError('fold protocols need development_folds.npz')
        fr = folds['rows']; ids = folds[kind]; pos = np.searchsorted(fr, rows); inside = (pos < len(fr)) & (fr[np.minimum(pos, len(fr) - 1)] == rows) & (split == 0)
        fid = np.full(len(rows), -1, np.int64); fid[inside] = ids[pos[inside]]; train_side = np.flatnonzero(inside & (fid != k)); scored = np.flatnonzero(inside & (fid == k))
        disc = {'capture': f'capture fold {k}: complete held-out capture groups inside seen territory (persistence); neighbours of other captures remain in the fit set',
                'territory': f'territory fold {k}: scattered 2 km patches held out (separate stress test)', 'region': f'region fold {k}: a connected footprint quadrant held out (whole-district stress test)'}[kind]
    ucap = np.unique(cap[train_side]); stop_caps = set(ucap[g.permutation(len(ucap))[:max(1, int(round(stop_share * len(ucap))))]].tolist()); is_stop = np.isin(cap[train_side], list(stop_caps))
    fit, stop = train_side[~is_stop], train_side[is_stop]
    if not len(fit) or not len(stop): raise ValueError(f'protocol {protocol}: empty fit or stop set')
    separation(T, fit, stop, scored)
    return dict(protocol=protocol, fit=fit, stop=stop, scored=scored, disclosure=disc, stop_share=stop_share, seed=seed, fit_rows_sha256=sha_array(rows[fit]), stop_rows_sha256=sha_array(rows[stop]),
                scored_rows_sha256=sha_array(rows[scored]), sizes=dict(fit=int(len(fit)), stop=int(len(stop)), scored=int(len(scored))))


def separation(T, fit, stop, scored, unit=None):
    """Row sets disjoint; captures of fit / stop / scored pairwise disjoint (a held-out capture never informs fit or stopping); with `unit`
    (campaign protocols) the campaign units pairwise disjoint as well."""
    for a, b, name in ((fit, stop, 'fit/stop'), (fit, scored, 'fit/scored'), (stop, scored, 'stop/scored')):
        if np.intersect1d(a, b).size: raise ValueError(f'row leakage {name}')
        if np.intersect1d(T.capture[a], T.capture[b]).size: raise ValueError(f'capture leakage {name}')
        if unit is not None and np.intersect1d(unit[a], unit[b]).size: raise ValueError(f'campaign leakage {name}')
