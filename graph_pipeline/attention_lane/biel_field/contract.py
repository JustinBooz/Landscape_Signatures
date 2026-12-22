"""Data contract of the Biel field: split-enforced row access with a persisted read ledger, identity and coordinate joins, capture-
balanced weights with explicit unknown / weak capture treatment, availability and reliability masks from the derived arrays, training-
only statistics, and the language / correspondence inventory. The outer test (55,321 rows) and the excluded rows are never readable
through this module: every row request passes `Contract.guard`, which raises before any tensor is touched."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from .common import (FOOTPRINT, ACQUISITION, IMAGES, CAPTIONS, MEASURED_VOCAB, CORRESPONDENCE, BUNDLE, PART_TARGETS, sha_file, sha_array, save_json, load_json, now)

ALLOWED = ('train', 'val')


class ForbiddenSplitRead(RuntimeError): pass


class Contract:
    """Row-level contract over the frozen partition. `coords` are camera positions normalised to the registered 15 km footprint
    ([-1, 1] per axis, half-width 7,500 m); the footprint is a registered constant, not a data-fitted statistic."""
    def __init__(self, part, tr, va, footprint=None):
        fp = footprint or load_json(FOOTPRINT); self.footprint = fp
        self.part = part.reset_index(drop=True); self.n = len(part); self.split = self.part.split.to_numpy().astype(str)
        self.tr, self.va = np.asarray(tr), np.asarray(va)
        if (self.split[self.tr] != 'train').any() or (self.split[self.va] != 'val').any(): raise ValueError('row sets disagree with the partition')
        self.allowed = np.isin(self.split, ALLOWED)
        e, n = self.part.camera_e.to_numpy(float), self.part.camera_n.to_numpy(float)
        cx, cy = fp['center']; hw = fp['width_m'] / 2.0
        self.coords = np.stack([(e - cx) / hw, (n - cy) / hw], 1).astype(np.float32)
        self.coords_ok = np.isfinite(self.coords).all(1) & (np.abs(self.coords) <= 1.0 + 1e-6).all(1)
        self.camera_en = np.stack([e, n], 1)
        cap = self.part.source_capture_group.astype(object).where(self.part.source_capture_group.notna(), '').astype(str).to_numpy()
        self.capture_unknown = (cap == '') | (cap == 'None') | (cap == 'nan')
        keyed = np.where(self.capture_unknown, np.char.add('unknown_row:', np.arange(self.n).astype(str)), cap)   # unknown capture = its own singleton
        self.capture_code, self.capture_key = pd.factorize(pd.Series(keyed), sort=True)[0].astype(np.int64), None
        self.block_code = pd.factorize(self.part.block.astype(str), sort=True)[0].astype(np.int64)
        self.provider_code, self.providers = pd.factorize(self.part.provider.astype(str), sort=True)
        self.provider_code = self.provider_code.astype(np.int64); self.providers = [str(p) for p in self.providers]
        self.sequence_known = self.part.sequence_known.to_numpy().astype(bool)
        self.w_train = self.capture_weights(self.tr); self.w_val = self.capture_weights(self.va)
        self.weight = np.zeros(self.n, np.float32); self.weight[self.tr] = self.w_train; self.weight[self.va] = self.w_val
        self.ledger = {}

    # ------------------------------------------------------------------------------------------------------ guards
    def guard(self, idx, stage='unknown'):
        idx = np.asarray(idx)
        if idx.ndim != 1 or idx.dtype.kind not in 'iu' or (idx < 0).any() or (idx >= self.n).any(): raise ForbiddenSplitRead(f'invalid row request in {stage}')
        bad = ~self.allowed[idx]
        if bad.any(): raise ForbiddenSplitRead(f'{stage}: {int(bad.sum())} rows outside train/val requested (first split {self.split[idx[bad][0]]})')
        L = self.ledger.setdefault(stage, dict(train=0, val=0, requests=0, rows=set()))
        s = self.split[idx]; L['train'] += int((s == 'train').sum()); L['val'] += int((s == 'val').sum()); L['requests'] += 1; L['rows'].update(idx.tolist())
        return idx

    def guarded(self, idx_list, stage):
        for idx in idx_list: yield self.guard(idx, stage)

    def ledger_record(self):
        rec = {}
        for stage, L in self.ledger.items():
            rows = np.array(sorted(L['rows']), np.int64)
            rec[stage] = dict(train_rows_read=L['train'], val_rows_read=L['val'], test_rows_read=0, excluded_rows_read=0, requests=L['requests'],
                              unique_rows=int(len(rows)), unique_rows_sha256=sha_array(rows), unique_observation_ids_sha256=sha_array(self.part.observation_id.to_numpy()[rows].astype('U64')))
        return rec

    # ------------------------------------------------------------------------------------------------------ weights
    def capture_weights(self, idx):
        """Equal total weight per capture group within `idx` (1 / views of that capture in idx), then rescaled so the mean weight is 1.
        Unknown captures are singletons (weight of one full capture) and are counted separately."""
        idx = np.asarray(idx); codes = self.capture_code[idx]; _, inv, cnt = np.unique(codes, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]; return (w / w.mean()).astype(np.float32)

    def weight_report(self, idx, name):
        idx = np.asarray(idx); codes = self.capture_code[idx]; w = self.capture_weights(idx); u, inv, cnt = np.unique(codes, return_inverse=True, return_counts=True)
        per_capture = np.bincount(inv, weights=w); unk = self.capture_unknown[idx]
        return dict(rows=int(len(idx)), captures=int(len(u)), views_per_capture=dict(mean=float(cnt.mean()), max=int(cnt.max()), share_multi_view=float((cnt > 1).mean())),
                    weight_total_per_capture=dict(min=float(per_capture.min()), max=float(per_capture.max()), expected=float(w.sum() / len(u))),
                    mean_weight=float(w.mean()), unknown_capture_rows=int(unk.sum()), sequence_known_rows=int(self.sequence_known[idx].sum()),
                    recorded_sequences=int(self.part.recorded_sequence_group.iloc[idx].dropna().nunique()),
                    note='capture groups are the bundle\'s source_capture_group (recorded capture point per provider); recorded sequences are known for few rows, '
                         'so adjacent frames of unknown sequences are not treated as independent evidence beyond the capture grouping; reported, not corrected', set=name)

    # ------------------------------------------------------------------------------------------------------ batch extras
    def extras(self, rows):
        rows = np.asarray(rows)
        return dict(coords=self.coords[rows], coords_ok=self.coords_ok[rows], weight=self.weight[rows], capture=self.capture_code[rows], block=self.block_code[rows], provider=self.provider_code[rows])


# ============================================================================================================== availability
def availability(T, rows, chunk=4096, log=print):
    """Per-row availability over the derived arrays (no teacher archive reads): exterior cells, finite-depth share and tier mix,
    orientation / horizon knowledge, relation label counts, finite attention pairs, usable part targets."""
    rows = np.sort(np.asarray(rows)); n = len(rows); out = dict(exterior=np.zeros(n, np.int32), depth_valid_share=np.zeros(n, np.float32), tier_metric=np.zeros(n, np.int32), tier_rough=np.zeros(n, np.int32),
                                                             tier_order=np.zeros(n, np.int32), normal_known=np.zeros(n, np.int32), horizon_known=np.zeros(n, np.int32), rel_depth=np.zeros(n, np.int16), rel_occl=np.zeros(n, np.int16),
                                                             rel_touch=np.zeros(n, np.int16), attention_pairs=np.zeros(n, np.int16), parts_usable=np.zeros(n, np.int8), parts_present=np.zeros(n, np.int8))
    for s in range(0, n, chunk):
        ii = rows[s:s + chunk]; e = np.asarray(T['e_cell'][ii]).astype(bool); ld = np.asarray(T['logd'][ii]); tier = np.asarray(T['tier'][ii]); fin = np.isfinite(ld) & e
        out['exterior'][s:s + len(ii)] = e.sum(1); out['depth_valid_share'][s:s + len(ii)] = fin.sum(1) / np.maximum(e.sum(1), 1)
        for k, t in (('tier_metric', 0), ('tier_rough', 1), ('tier_order', 2)): out[k][s:s + len(ii)] = ((tier == t) & fin).sum(1)
        out['normal_known'][s:s + len(ii)] = ((np.asarray(T['normal'][ii]) < 4) & e).sum(1); out['horizon_known'][s:s + len(ii)] = ((np.asarray(T['horizon'][ii]) < 3) & e).sum(1)
        for k in ('rel_depth', 'rel_occl', 'rel_touch'): out[k][s:s + len(ii)] = (np.asarray(T[k][ii]) >= 0).sum(1)
        out['attention_pairs'][s:s + len(ii)] = np.isfinite(np.asarray(T['pair_attention'][ii])).sum(1)
        out['parts_usable'][s:s + len(ii)] = np.asarray(T['part_raw_ok'][ii]).sum(1); out['parts_present'][s:s + len(ii)] = (np.asarray(T['part_labels'][ii])[..., None] == np.arange(8)).any(1).sum(1)
        if (s // chunk) % 10 == 0: log(f'availability {s + len(ii)}/{n}')
    return out


def summarize_availability(av):
    def q(x): x = np.asarray(x, float); return dict(mean=float(x.mean()), min=float(x.min()), p10=float(np.percentile(x, 10)), median=float(np.median(x)), max=float(x.max()))
    return {k: q(v) for k, v in av.items()} | dict(rows_without_depth=int((av['depth_valid_share'] == 0).sum()), rows_without_relations=int((av['rel_depth'] + av['rel_occl'] + av['rel_touch'] == 0).sum()),
                                               rows_without_usable_parts=int((av['parts_usable'] == 0).sum()))


# ============================================================================================================== language
def language_inventory(part, tr, va, log=print):
    """What paired text exists for the pilot's train / validation observations, with provenance. Nothing is generated."""
    tv = np.concatenate([tr, va]); sub = part.iloc[tv]; rec = dict(rows_considered=int(len(tv)), status={})
    # 1. measured vocabulary + DINO.txt patch-space text matrix (the inherited, sha-stamped language interface)
    vp, mp, mm = MEASURED_VOCAB / 'vocabulary.parquet', MEASURED_VOCAB / 'text_patch_matrix.npy', MEASURED_VOCAB / 'text_patch_matrix_meta.json'
    if vp.exists() and mp.exists() and mm.exists():
        v = pd.read_parquet(vp); meta = load_json(mm)
        rec['measured_vocabulary'] = dict(path=str(vp), terms=int(len(v)), bridge_top400=int(v.bridge_top400.sum()) if 'bridge_top400' in v else None, matrix=str(mp), matrix_sha256=sha_file(mp),
                                          vocab_sha1=meta.get('vocab_sha1'), dim=meta.get('dim'), provenance=meta.get('provenance'), templates=meta.get('templates'),
                                          role='inherited DINO.txt alignment: term vectors in the teacher patch space; text queries compare against distilled aligned read-outs, not against new independent concept learning')
        rec['status']['measured_vocabulary'] = 'available'
    else: rec['status']['measured_vocabulary'] = 'unavailable'
    # 2. generated corpus captions (national caption campaign) reachable through native_global_index
    ngi = sub.native_global_index.dropna().astype(np.int64).to_numpy(); joined = 0; captioned = 0
    try:
        im = pd.read_parquet(CAPTIONS / 'images_manifest.parquet', columns=['row', 'image_uid']); hit = im[im.row.isin(ngi)]; joined = int(len(hit))
        if joined:
            ct = pd.read_parquet(CAPTIONS / 'caption_terms_cache.parquet', columns=['image_uid', 'model']); captioned = int(ct.image_uid.isin(hit.image_uid).sum())
        rec['generated_captions'] = dict(source=str(CAPTIONS), rows_with_native_index=int(len(ngi)), rows_joined_to_caption_campaign=joined, caption_records=captioned,
                                         kind='model-generated captions (four caption families), image-level terms; not independent human descriptions',
                                         status='negligible_coverage' if joined < 0.01 * len(tv) else 'available')
    except Exception as exc: rec['generated_captions'] = dict(status='join_failed', error=repr(exc))
    # 3. human-written text: Flickr carries no title/description/tags in the acquisition ledger; Commons carries file titles only
    try:
        fl = pd.read_parquet(ACQUISITION / 'flickr.parquet'); cols = [c for c in fl.columns if c in ('title', 'description', 'tags')]
        rec['flickr_text'] = dict(ledger_rows=int(len(fl)), text_columns_present=cols, pilot_rows=int((sub.provider == 'flickr').sum()), status='unavailable' if not cols else 'available',
                                  note='the acquisition ledger stores licence / accuracy notes only; no human description was harvested')
        co = pd.read_parquet(ACQUISITION / 'commons.parquet'); titles = co.notes.astype(str).str.extract(r'(File:.*)$')[0].dropna()
        rec['commons_titles'] = dict(ledger_rows=int(len(co)), titles=int(len(titles)), pilot_rows=int((sub.provider == 'commons').sum()), joined_to_pilot_rows=None, status='candidate_not_admitted',
                                     note='Wikimedia file names are human-assigned titles, not descriptions; term extraction and admission are a user decision; the join to observation ids needs the images manifest')
        if IMAGES.exists():
            cols_im = [f.name for f in __import__('pyarrow.parquet', fromlist=['read_schema']).read_schema(IMAGES)]
            rec['commons_titles']['images_manifest_columns'] = cols_im[:20]; rec['commons_titles']['join_key_present'] = 'observation_id' in cols_im
    except Exception as exc: rec['human_text_error'] = repr(exc)
    rec['paired_text_for_training'] = dict(status='unavailable', verified_pairs=0, consequence='L_text (multi-positive paired-text alignment) is built and tested on synthetic pairs but inactive on the pilot; '
                                           'the first trained semantic connection is the inherited DINO.txt alignment (distillation of aligned read-outs at patch / part / scene level)')
    return rec


def correspondence_inventory():
    r = dict(root=str(CORRESPONDENCE), status='unavailable')
    try:
        m = load_json(CORRESPONDENCE / 'match.json'); c = load_json(CORRESPONDENCE / 'candidates.json')
        r.update(candidates_rows=c.get('rows'), capture_point_pairs=c.get('pairs'), view_pairs=c.get('view_pairs'), established=m.get('established'), enough_for_statistics=m.get('enough_for_statistics'),
                 established_by_providers=m.get('established_by_providers'), median_depth_error_established=m.get('median_depth_error_established'), sha256=dict(match=sha_file(CORRESPONDENCE / 'match.json'), candidates=sha_file(CORRESPONDENCE / 'candidates.json')),
                 status='unavailable_for_training', consequence='L_correspondence is omitted; the cross-capture invariance claim is unsupported (RESULTS 2026-10-12: 8 established pairs of 1,631 on the development rows, 30,000-row cohort, not the full population)')
    except Exception as exc: r['error'] = repr(exc)
    return r


# ============================================================================================================== stage
def inventory(T, tr, va, identity, part, out, log=print):
    """Stage `inventory`: joins, weights, availability, language and correspondence status; a bound receipt; zero teacher-archive reads."""
    out = Path(out); c = Contract(part, tr, va)
    rec = dict(generation='biel_field_engineering_20261014', written=now(), identity=identity, footprint=c.footprint,
               rows=dict(train=int(len(tr)), val=int(len(va)), test_sealed=int((c.split == 'test').sum()), excluded=int((c.split == 'excluded').sum()), total=int(c.n)),
               coordinates=dict(finite_train=int(c.coords_ok[tr].sum()), finite_val=int(c.coords_ok[va].sum()), inside_footprint_train=int(c.coords_ok[tr].sum()), easting_range=[float(c.camera_en[c.allowed, 0].min()), float(c.camera_en[c.allowed, 0].max())],
                                northing_range=[float(c.camera_en[c.allowed, 1].min()), float(c.camera_en[c.allowed, 1].max())], crs='EPSG:2056', meaning='recorded camera position; not the world coordinate of every visible object'),
               identity_join=dict(observation_id_unique=bool(part.observation_id.is_unique), global_index_is_row=bool(np.array_equal(part.global_index.to_numpy(), np.arange(c.n))), student_row_id_equals_global_index=bool((part.student_row_id == part.global_index).all()),
                                  native_global_index_known_train_val=int(part.native_global_index.iloc[np.concatenate([tr, va])].notna().sum()), pixel_sha256_unique_train_val=int(part.pixel_sha256.iloc[np.concatenate([tr, va])].nunique())),
               weights=dict(train=c.weight_report(tr, 'train'), val=c.weight_report(va, 'val')), providers=dict(zip(c.providers, np.bincount(c.provider_code[c.allowed], minlength=len(c.providers)).tolist())),
               blocks=dict(train=int(len(np.unique(c.block_code[tr]))), val=int(len(np.unique(c.block_code[va]))), shared=int(len(np.intersect1d(c.block_code[tr], c.block_code[va]))), block_m=int(part.block_m.iloc[0])))
    log('availability over train rows (derived arrays only)'); av_tr = availability(T, tr, log=log); log('availability over validation rows'); av_va = availability(T, va, log=log)
    rec['availability'] = dict(train=summarize_availability(av_tr), val=summarize_availability(av_va))
    np.savez(out / 'availability_train.npz', rows=np.sort(tr), **av_tr); np.savez(out / 'availability_val.npz', rows=np.sort(va), **av_va)
    log('language inventory'); rec['language'] = language_inventory(part, tr, va, log); rec['correspondence'] = correspondence_inventory()
    log('development folds'); folds, frec = development_folds(part, tr); np.savez(out / 'development_folds.npz', rows=np.asarray(tr), **folds); rec['development_folds'] = frec
    log('weak-text inventory (Commons titles)'); ct = commons_title_inventory(part, tr, va, log); tbl = ct.pop('table', None)
    if tbl is not None and len(tbl): (out / 'weak_text').mkdir(exist_ok=True); tbl.to_parquet(out / 'weak_text' / 'commons_titles_not_admitted.parquet', index=False); ct['table'] = str(out / 'weak_text' / 'commons_titles_not_admitted.parquet')
    rec['language']['commons_titles_weak_text'] = ct
    rec['read_ledger'] = dict(teacher_archive_rows_read=0, derived_array_rows_read=dict(train=int(len(tr)), val=int(len(va))), test_rows_read=0)
    save_json(out / 'inventory.json', rec); log(f'inventory written: {out / "inventory.json"}'); return rec


# ============================================================================================================== development folds
def development_folds(part, tr, seed=20261014, n_folds=5, super_block_m=2000):
    """Capture-safe development splits over the TRAINING rows, bound before any model selection (Codex review 2026-10-14):
    `territory`: contiguous-territory folds = the 500 m blocks grouped into `super_block_m` super-blocks, super-blocks assigned to folds at
    random (held-out fold = unseen contiguous territory); `capture`: random capture-group folds (held-out captures inside seen territory =
    interpolation). Both are checked capture-safe (no capture spans two folds). The frozen validation split is NOT relabelled as unseen
    territory. Returns fold ids per training row and a record with sizes and hashes."""
    tr = np.asarray(tr); p = part.iloc[tr]; g = np.random.default_rng(seed)
    bx = p.block.astype(str).str.split(':', expand=True).astype(int).to_numpy(); sb = bx // max(int(super_block_m // int(p.block_m.iloc[0])), 1); sb_key = sb[:, 0] * 100000 + sb[:, 1]
    usb = np.unique(sb_key); assign = g.permutation(len(usb)) % n_folds; territory = assign[np.searchsorted(usb, sb_key)].astype(np.int16)
    raw = [x if isinstance(x, str) else '' for x in p.source_capture_group.tolist()]; cap = np.array([c if c not in ('', 'None', 'nan') else f'unknown_row:{r}' for c, r in zip(raw, tr)], dtype=str)   # unknown captures are singletons, as in Contract
    ucap, inv = np.unique(cap, return_inverse=True); capfold = (g.permutation(len(ucap)) % n_folds)[inv].astype(np.int16)
    fp = load_json(FOOTPRINT); e_, n_ = p.camera_e.to_numpy(float), p.camera_n.to_numpy(float); region = ((e_ >= fp['center'][0]).astype(np.int16) * 2 + (n_ >= fp['center'][1]).astype(np.int16))   # four CONNECTED quadrants of the footprint (contiguous unseen territory)
    def safe(fold):
        d = pd.DataFrame(dict(c=cap, f=fold)).groupby('c').f.nunique(); return int((d > 1).sum())
    rec = dict(seed=seed, n_folds=n_folds, super_block_m=super_block_m, rows=int(len(tr)), super_blocks=int(len(usb)), captures=int(len(ucap)),
               territory=dict(kind='scattered 2 km spatial patches (random super-block assignment); NOT one connected region', rows_per_fold=np.bincount(territory, minlength=n_folds).tolist(), super_blocks_per_fold=np.bincount(assign, minlength=n_folds).tolist(), captures_spanning_folds=safe(territory), sha256=sha_array(territory)),
               capture=dict(kind='random capture groups inside seen territory (interpolation)', rows_per_fold=np.bincount(capfold, minlength=n_folds).tolist(), captures_spanning_folds=safe(capfold), sha256=sha_array(capfold)),
               region=dict(kind='four connected footprint quadrants (0 SW, 1 NW, 2 SE, 3 NE by easting / northing against the footprint centre): contiguous unseen territory', rows_per_fold=np.bincount(region, minlength=4).tolist(), captures_spanning_folds=safe(region), sha256=sha_array(region)), rows_sha256=sha_array(tr),
               stop_rule_set='in a development fit the held-out fold is the stop-rule set and the scored set; the frozen validation split is not used in development fits and is not unseen territory',
               use='model selection on a fixed teacher measurement space (energy score) with operational gates; spatial-patch, capture and connected-region holdouts answer different questions and are reported separately')
    return dict(territory=territory, capture=capfold, region=region), rec


# ============================================================================================================== weak text (Commons titles)
def commons_title_inventory(part, tr, va, log=print):
    """Optional weak-text experiment input (NOT admitted to the primary fit): Wikimedia Commons file titles joined to pilot rows through the
    images manifest (observation_id -> source_id -> acquisition ledger title). Tokens are split into measured-vocabulary fragments
    (descriptive candidates) and out-of-vocabulary tokens (place names, identifiers, source leakage); nothing is invented or normalised."""
    import re
    rec = dict(status='unavailable')
    try:
        tv = np.concatenate([tr, va]); sub = part.iloc[tv][['observation_id', 'provider', 'split']]; sub = sub[sub.provider == 'commons']
        im = pd.read_parquet(IMAGES, columns=['observation_id', 'source', 'source_id']); im = im[im.source == 'commons'].drop_duplicates('observation_id')
        led = pd.read_parquet(ACQUISITION / 'commons.parquet', columns=['source_id', 'notes', 'license']); led['title'] = led.notes.astype(str).str.extract(r'File:(.*?)(?:\.[A-Za-z0-9]+)?$')[0]
        j = sub.merge(im, on='observation_id', how='left').merge(led, on='source_id', how='left'); j = j[j.title.notna()]
        vocab = set(pd.read_parquet(MEASURED_VOCAB / 'vocabulary.parquet', columns=['term']).term.str.lower())
        tok = lambda s: [t for t in re.split(r'[^A-Za-zÀ-ÿ]+', str(s)) if len(t) > 1]
        rows = []; inv_counts = {}; oov_counts = {}
        for _, r in j.iterrows():
            toks = tok(r.title); inv = [t for t in toks if t.lower() in vocab]; oov = [t for t in toks if t.lower() not in vocab]
            for t in inv: inv_counts[t.lower()] = inv_counts.get(t.lower(), 0) + 1
            for t in oov: oov_counts[t] = oov_counts.get(t, 0) + 1
            rows.append(dict(observation_id=r.observation_id, split=r.split, source_id=r.source_id, title=r.title, license=r.license, in_vocabulary=' '.join(inv), out_of_vocabulary=' '.join(oov), n_tokens=len(toks), n_in_vocabulary=len(inv)))
        df = pd.DataFrame(rows)
        rec = dict(status='inventoried_not_admitted', pilot_commons_rows=int(len(sub)), rows_with_title=int(len(df)), rows_with_any_vocabulary_fragment=int((df.n_in_vocabulary > 0).sum()) if len(df) else 0,
                   tokens=dict(total=int(df.n_tokens.sum()) if len(df) else 0, in_vocabulary=int(df.n_in_vocabulary.sum()) if len(df) else 0), top_vocabulary_fragments=sorted(inv_counts.items(), key=lambda x: -x[1])[:40], top_out_of_vocabulary=sorted(oov_counts.items(), key=lambda x: -x[1])[:40],
                   licenses=j.license.value_counts().to_dict() if len(j) else {}, by_split=df.split.value_counts().to_dict() if len(df) else {},
                   qualification='file titles are human-assigned names, not descriptions; out-of-vocabulary tokens are mostly place names / identifiers / source words that would leak location and provenance; admission to any fit is a user decision; this inventory does not create targets')
        rec['table'] = df
    except Exception as exc: rec['error'] = repr(exc)
    return rec
