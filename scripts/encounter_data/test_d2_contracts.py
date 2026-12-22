"""Contract tests of recipe d2 (Codex d1 final review, delivery predictive-data-d1-final-review-20261026): F2 verified-campaign readiness gate, F3
upstream / feature / later-store / cache-provenance trust chain, F4 teacher row and batch authentication, F5 inherited train / validation roles
through the metadata and duplicate closures, F6 stage-root-relative receipt paths with exact nested resume, plus consumable support and example
selection by the final qualification. Synthetic fixtures unless marked real (those read the d2 output root and skip when it is absent). CPU only."""
import copy, importlib.util, json, math, shutil, sys, types
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from encounter_data import common as CO, inventory as IV, camera as CM, cohorts as CH, qualify as QU, later_features as LF

D2 = CO.BULK / 'd2'
D3 = CO.BULK / 'd3'   # recipe d3: cohorts rerun; inventory / camera / qualify (d2) and teacher (d1a) linked and consumed through compatibility receipts


def _stage(folder, name, rsha, outputs, code=None, extra=None):
    folder.mkdir(parents=True, exist_ok=True); paths = {}
    for k, (rel, content) in outputs.items(): q = folder / rel; q.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(dict(x=[content])).to_parquet(q, index=False); paths[k] = q
    rec = dict(stage=name, recipe_sha256=rsha, **(extra or {}), receipt=CO.stage_receipt(name, rsha, {}, paths, code or CO.CODE['inventory'], root=folder)); CO.save_json(folder / f'{name}.json', rec); return rec


# ------------------------------------------------------------------------------------------------------------------------ F6 receipt paths
def test_receipts_record_stage_root_relative_nested_paths_and_exact_resume_works(tmp_path):
    rec = _stage(tmp_path / 'cohorts', 'cohorts', 'r1', dict(views=('manifest/views.parquet', 1), preflight=('preflight.json.parquet', 2)), code=CO.CODE['cohorts'])
    assert rec['receipt']['outputs']['views']['path'] == 'manifest/views.parquet'   # d1 recorded the bare name 'views.parquet' and resume refused
    assert CO.stage_complete(tmp_path / 'cohorts', 'cohorts', 'r1', {}, lambda m: None) is not None                                 # exact no-op resume of a nested output
    pd.DataFrame(dict(x=[9])).to_parquet(tmp_path / 'cohorts' / 'manifest' / 'views.parquet', index=False)
    with pytest.raises(RuntimeError, match='differs from its recorded identity'): CO.stage_complete(tmp_path / 'cohorts', 'cohorts', 'r1', {}, lambda m: None)   # corrupted nested output refuses
    (tmp_path / 'outside.parquet').write_bytes(b'x')
    with pytest.raises(RuntimeError, match='outside the stage root'): CO.stage_receipt('cohorts', 'r1', {}, dict(o=tmp_path / 'outside.parquet'), CO.CODE['cohorts'], root=tmp_path / 'cohorts')
    with pytest.raises(RuntimeError, match='stage root is required'): CO.stage_receipt('cohorts', 'r1', {}, dict(o=tmp_path / 'outside.parquet'), CO.CODE['inventory'])


# ------------------------------------------------------------------------------------------------------------------------ F3 upstream authentication
def test_upstream_authentication_refuses_changed_outputs_or_code_and_accepts_only_a_declared_compatibility_receipt(tmp_path, monkeypatch):
    out = tmp_path / 'out'; rsha = 'r1'; recipe = {}; _stage(out / 'inventory', 'inventory', rsha, dict(later_records=('later_records.parquet', 1)))
    rec, auth = CO.authenticate_upstream(out, 'inventory', recipe, rsha, lambda m: None); assert auth['code_identical'] and set(auth['outputs']) == {'later_records'}
    with pytest.raises(RuntimeError, match='outside this lineage'): CO.authenticate_upstream(out, 'inventory', recipe, 'other', lambda m: None)
    real = CO.code_hashes; changed = 'encounter_data/inventory.py'
    monkeypatch.setattr(CO, 'code_hashes', lambda names=None: {k: ('f' * 64 if k == changed else v) for k, v in real(names).items()})
    with pytest.raises(RuntimeError, match='another code identity'): CO.authenticate_upstream(out, 'inventory', recipe, rsha, lambda m: None)   # a first downstream run is protected by the upstream's OWN code check
    comp = dict(stage_record_sha256=CO.sha_file(out / 'inventory' / 'inventory.json'), outputs=auth['outputs'], files={'later_records.parquet': CO.sha_file(out / 'inventory' / 'later_records.parquet')}, code_changes={changed: dict(**{'from': rec['receipt']['code'][changed], 'to': 'f' * 64}, effect='resume authentication only')})
    rec2, auth2 = CO.authenticate_upstream(out, 'inventory', dict(recipe, compatibility=dict(inventory=comp)), rsha, lambda m: None); assert auth2['compatibility']['declared'] and list(auth2['compatibility']['code_changes']) == [changed]
    for bad in (dict(comp, stage_record_sha256='0' * 64), dict(comp, code_changes={changed: dict(comp['code_changes'][changed], **{'from': '0' * 64})}), dict(comp, code_changes={}), dict(comp, files={'later_records.parquet': '0' * 64}), dict(comp, code_changes={changed: dict(comp['code_changes'][changed], effect='')})):
        with pytest.raises(RuntimeError, match='refused'): CO.authenticate_upstream(out, 'inventory', dict(recipe, compatibility=dict(inventory=bad)), rsha, lambda m: None)
    monkeypatch.setattr(CO, 'code_hashes', real); pd.DataFrame(dict(x=[7])).to_parquet(out / 'inventory' / 'later_records.parquet', index=False)
    with pytest.raises(RuntimeError, match='differs from its recorded identity'): CO.authenticate_upstream(out, 'inventory', recipe, rsha, lambda m: None)


# ------------------------------------------------------------------------------------------------------------------------ F3 feature binding (dependencies, direct reader, certified store)
def _shard(folder, name, keys, binding):
    folder.mkdir(parents=True, exist_ok=True); n = len(keys)
    np.savez(folder / name, keys=np.array(keys, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=np.arange(0, 2 * n + 1, 2), kp=np.zeros((2 * n, 2), np.float32), desc=np.zeros((2 * n, 128), np.uint8), size=np.zeros(2 * n, np.float32), item_sha=np.array(['i'] * n, dtype=str))
    (folder / name).with_suffix('.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=CO.sha_file(folder / name), binding=binding, keys=list(keys), items={k: 'i' for k in keys})))


def test_feature_binding_covers_imported_dependencies_and_the_direct_reader_refuses_stale_or_uncertified_shards(tmp_path, monkeypatch):
    rt = dict(python=CM.PINNED_PYTHON, pillow='12.3.0'); b0 = CM.feature_binding(rt); assert set(b0['code']) == {'scripts/encounter_data/feature_produce.py', 'scripts/cloud/biel/pixels.py', 'gravity_inventory.py'}
    fake = tmp_path / 'pixels.py'; fake.write_text(CM.FEATURE_CODE['scripts/cloud/biel/pixels.py'].read_text() + '\n# changed decoder\n')
    monkeypatch.setitem(CM.FEATURE_CODE, 'scripts/cloud/biel/pixels.py', fake); b1 = CM.feature_binding(rt); assert b1['sha256'] != b0['sha256'] and b1['code']['scripts/encounter_data/feature_produce.py'] == b0['code']['scripts/encounter_data/feature_produce.py']   # the entry script is unchanged: d1's producer digest alone would have reused the shard
    folder = tmp_path / 'feat'; _shard(folder, 'features_000.npz', ['k0', 'k1'], b0)
    with pytest.raises(RuntimeError, match='another feature binding'): CM.Features(folder, {'k0'}, admitted={'k0', 'k1'}, identities={'k0': 'i'}, binding=b1)   # direct reader under a changed dependency (the qualify path)
    with pytest.raises(ValueError, match='requires the expected feature binding'): CM.Features(folder, {'k0'})
    have, rec = CM.audit_shards(folder, {'k0', 'k1'}, {'k0': 'i', 'k1': 'i'}, b1, lambda m: None); assert not have and len(rec['stale']) == 1 and not list(folder.glob('features_*.npz'))   # resume: retired unread
    _shard(folder, 'features_001.npz', ['k0'], b0); store = dict(binding=b0, shards={'features_009.npz': dict(npz='x', sidecar='y')})
    with pytest.raises(RuntimeError, match='not the one the producing stage certified'): CM.Features(folder, {'k0'}, identities={'k0': 'i'}, binding=b0, store=store)
    store = dict(binding=b0, shards={'features_001.npz': dict(npz=CO.sha_file(folder / 'features_001.npz'), sidecar=CO.sha_file(folder / 'features_001.json'))}); assert CM.Features(folder, {'k0'}, identities={'k0': 'i'}, binding=b0, store=store)['k0'][3]
    with pytest.raises(RuntimeError, match='names another feature binding'): CM.Features(folder, {'k0'}, identities={'k0': 'i'}, binding=b1, store=store)


# ------------------------------------------------------------------------------------------------------------------------ F3 later store + cache provenance
def _store(root, tag=0):
    root = Path(root); (root / 'checkpoints').mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(tag)
    np.savez(root / 'checkpoints' / 'k.npz', **{'0/al_q': rng.integers(-127, 128, (CO.N, 1024)).astype(np.int8), '0/support33': np.ones(CO.N, np.float32)}); CO.save_json(root / 'teacher_index.json', [dict(file='checkpoints/k.npz', array_row=0, observation_id='o0', status='measured')])
    man = dict(dataset=CO.DATASET, status='complete', recipe_sha256=f'recipe{tag}', binding=dict(assets=f'a{tag}'), files={'checkpoints/k.npz': dict(sha256=CO.sha_file(root / 'checkpoints' / 'k.npz'), bytes=1)}, teacher_index_sha256=CO.sha_file(root / 'teacher_index.json')); CO.save_json(root / 'manifest.json', man); return CO.sha_file(root / 'manifest.json')


def test_later_store_opens_only_against_the_authenticated_manifest_identity(tmp_path):
    h = _store(tmp_path / 's'); exp = dict(manifest_sha256=h, dataset=CO.DATASET); assert LF.LaterBundle(tmp_path / 's', exp).rows([0], ['o0'])[0]['Q'].shape == (CO.N, 1024)
    m = CO.load_json(tmp_path / 's' / 'manifest.json'); m['recipe_sha256'] = 'replaced'; m['binding'] = dict(assets='other'); CO.save_json(tmp_path / 's' / 'manifest.json', m)   # the review's case: a self-consistent manifest with another recipe / assets binding
    with pytest.raises(ValueError, match='differs from the expected authenticated manifest'): LF.LaterBundle(tmp_path / 's', exp)
    shutil.rmtree(tmp_path / 's'); _store(tmp_path / 's', tag=1)   # a whole replaced, internally consistent store (new checkpoint, index and manifest)
    with pytest.raises(ValueError, match='differs from the expected authenticated manifest'): LF.LaterBundle(tmp_path / 's', exp)
    tea = dict(manifest_sha256=h, dataset=CO.DATASET, teacher_index_sha256='t'); assert LF.expected_identity(tea, dict(outputs=dict(manifest=h)))['manifest_sha256'] == h
    with pytest.raises(ValueError, match='different store manifests'): LF.expected_identity(tea, dict(outputs=dict(manifest='0' * 64)))


class _Inner:
    def __init__(self, root): self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True); self.index = dict(records={}); self.reads = 0
    def path(self, c): return self.root / f'{c}.npz'
    def has(self, c): return c in self.index['records']
    def materialise(self, caps, views, reader, log=print):
        todo = [c for c in caps if not self.has(c)]
        for c in todo: np.savez(self.path(c), x=np.array([len(c)])); self.index['records'][c] = dict(sha256=CO.sha_file(self.path(c)))
        return len(todo), len(caps) - len(todo)
    def read(self, c): self.reads += 1; return dict(c=c)


def test_merged_cache_carries_dataset_store_and_mapping_provenance_verified_on_read_and_resume(tmp_path):
    V = pd.DataFrame(dict(source_capture_group=['r4cap', 'r4cap', 'later:p'], observation_id=['a', 'b', 'c'], bundle_row=[5, 6, 300007])); stores = {LF.R4_DATASET: 'r4man', CO.DATASET: 'laterman'}
    pc = LF.ProvenancedCache(_Inner(tmp_path / 'cache'), V, 300000, stores); pc.materialise(['r4cap', 'later:p'], V, None)
    p = CO.load_json(tmp_path / 'cache' / 'provenance.json'); assert p['records']['later:p']['dataset'] == CO.DATASET and p['records']['later:p']['store_manifest_sha256'] == 'laterman' and p['records']['later:p']['views'] == [dict(observation_id='c', bundle_row=300007, dataset_row=7)] and p['records']['r4cap']['dataset'] == LF.R4_DATASET
    assert pc.read('later:p') == dict(c='later:p')
    pc2 = LF.ProvenancedCache(pc.c, V, 300000, stores); pc2.materialise(['later:p'], V, None)   # resume: existing records are verified against their provenance
    np.savez(pc.c.path('later:p'), x=np.array([99])); pc.c.index['records']['later:p']['sha256'] = CO.sha_file(pc.c.path('later:p'))   # record rewritten with a matching r4 index entry
    with pytest.raises(ValueError, match='provenance'): pc2.read('later:p')
    with pytest.raises(ValueError, match='another offset / store identity'): LF.ProvenancedCache(pc.c, V, 300000, {LF.R4_DATASET: 'r4man', CO.DATASET: 'other'})
    V2 = V.copy(); V2.loc[2, 'bundle_row'] = 300008; pc3 = LF.ProvenancedCache(_Inner(tmp_path / 'c2'), V, 300000, stores); pc3.materialise(['later:p'], V, None); pc3.views = V2
    with pytest.raises(ValueError, match='provenance'): pc3.read('later:p')   # merged-index mapping changed
    Vm = pd.DataFrame(dict(source_capture_group=['m', 'm'], observation_id=['x', 'y'], bundle_row=[1, 300001])); pcm = LF.ProvenancedCache(_Inner(tmp_path / 'c3'), Vm, 300000, stores)
    with pytest.raises(ValueError, match='mixes datasets'): pcm.materialise(['m'], Vm, None)


# ------------------------------------------------------------------------------------------------------------------------ F4 teacher rows / batches
def _teacher_fixture(tmp_path, monkeypatch, n=5):
    from encounter_data import teacher as TC
    monkeypatch.setattr(TC, 'runtime_identity', lambda recipe: dict(python='pinned', torch='t'))
    out = tmp_path / 'out'; inv = out / 'inventory'; inv.mkdir(parents=True); rsha = 'r-teacher'
    rows = [dict(observation_id=f'o{i}', pixel_sha256=f'p{i}', jpeg_sha256=f'j{i}', image_type='img1', view='face0_face2.img1', fov_deg=65.0, width=518, height=518, tar='t.tar', offset_data=512 * i, size=100, pano_id=f'P{i}', face=0, tranche=1, archive_image_uid=f'u{i}', heading=0.1, pitch=0.01, roll=0.02, raw_yaw=0.0, raw_pitch=0.0, raw_roll=0.0,
                 suffix='face0_face2', resolve='metadata', meta_capture_date='2025-10-01', lat=47.1, lon=7.2, sample_key=f's{i}', record_admitted=True) for i in range(n)]
    def write_inv(R):
        CO.save_parquet(pd.DataFrame(R), inv / 'later_records.parquet'); CO.save_json(inv / 'inventory.json', dict(stage='inventory', recipe_sha256=rsha, outputs=dict(later_records_parquet=CO.sha_file(inv / 'later_records.parquet')), receipt=CO.stage_receipt('inventory', rsha, {}, dict(later_records=inv / 'later_records.parquet'), CO.CODE['inventory'], root=inv)))
    write_inv(rows); return TC, dict(teacher=dict(batch=2, moge_batch=1, cpu_workers=1, assets_json_sha256='a')), rsha, out, rows, write_inv


def test_teacher_resume_authenticates_rows_and_batches_and_refuses_changed_same_id_metadata(tmp_path, monkeypatch):
    TC, recipe, rsha, out, rows, write_inv = _teacher_fixture(tmp_path, monkeypatch); td = out / 'teacher'
    R0, B0, b = TC.prepare(recipe, rsha, out, lambda m: None); assert b['binding_version'] == 2 and b['rows_parquet_sha256'] == CO.sha_file(td / 'rows.parquet') and b['batches_sha256'] == CO.sha_file(td / 'batches.json') and B0 == [['o0', 'o1'], ['o2', 'o3'], ['o4']]
    R1, B1, b1 = TC.prepare(recipe, rsha, out, lambda m: None); assert b1 == b and B1 == B0 and R1.equals(R0)   # unchanged recovery
    t = R0.copy(); t.loc[t.observation_id == 'o1', 'pixel_sha256'] = 'changed'; t.loc[t.observation_id == 'o1', 'metadata_json'] = t.loc[t.observation_id == 'o1', 'metadata_json'].str.replace('"resolve": "metadata"', '"resolve": "other"'); CO.save_parquet(t, td / 'rows.parquet')
    with pytest.raises(RuntimeError, match='differ from their bound digests'): TC.prepare(recipe, rsha, out, lambda m: None)   # the review's case: same observation id, changed pixel digest and camera metadata
    bb = dict(b, rows_parquet_sha256=CO.sha_file(td / 'rows.parquet')); CO.save_json(td / 'binding.json', bb)
    with pytest.raises(RuntimeError, match='differ from those of the authenticated inventory'): TC.prepare(recipe, rsha, out, lambda m: None)   # even with a re-forged binding digest, the rows rebuilt from the inventory disagree
    CO.save_parquet(R0, td / 'rows.parquet'); CO.save_json(td / 'batches.json', [['o1', 'o0'], ['o2', 'o3'], ['o4']]); CO.save_json(td / 'binding.json', dict(b, batches_sha256=CO.sha_file(td / 'batches.json')))
    with pytest.raises(RuntimeError, match='differ from those of the authenticated inventory'): TC.prepare(recipe, rsha, out, lambda m: None)   # changed order
    CO.save_json(td / 'batches.json', B0); CO.save_json(td / 'binding.json', b); r2 = copy.deepcopy(rows); r2[2]['pitch'] = 0.5; write_inv(r2)
    with pytest.raises(RuntimeError, match='binding differs'): TC.prepare(recipe, rsha, out, lambda m: None)   # changed camera metadata in the inventory itself
    write_inv(rows[:4]); CO.save_json(td / 'binding.json', dict(b, inventory_records_sha256=CO.sha_file(out / 'inventory' / 'later_records.parquet')))
    with pytest.raises(RuntimeError, match='differ from those of the authenticated inventory'): TC.prepare(recipe, rsha, out, lambda m: None)   # changed population
    write_inv(rows); legacy = {k: v for k, v in b.items() if k not in ('binding_version', 'rows_parquet_sha256', 'batches_sha256')}; CO.save_json(td / 'binding.json', legacy)
    with pytest.raises(RuntimeError, match='binding-v1'): TC.prepare(recipe, rsha, out, lambda m: None)   # a legacy binding never resumes; the completed d1a store is read only through its compatibility receipt


def test_teacher_checkpoints_and_driver_admission_bind_row_and_batch_identities(tmp_path, monkeypatch):
    TC, recipe, rsha, out, rows, write_inv = _teacher_fixture(tmp_path, monkeypatch); R0, B0, b = TC.prepare(recipe, rsha, out, lambda m: None); ck = tmp_path / 'ck'; ck.mkdir(); td = out / 'teacher'
    key = CO.digest(B0[0]); np.savez(ck / f'{key}.npz', x=np.zeros(1)); CO.save_json(ck / f'{key}.json', dict(dependencies=dict(binding=b, observations=B0[0]), sha256=CO.sha_file(ck / f'{key}.npz'), rows=[dict(observation_id=o, status='measured') for o in B0[0]]))
    assert set(TC.verified_checkpoints(ck, B0, b)) == {key}   # interrupted run: the completed batch is reusable under the identical binding
    with pytest.raises(RuntimeError, match='another binding'): TC.verified_checkpoints(ck, B0, dict(b, rows_parquet_sha256='0' * 64))   # rows changed -> every checkpoint is stale
    CO.save_json(ck / f'{key}.json', dict(dependencies=dict(binding=b, observations=B0[0]), sha256=CO.sha_file(ck / f'{key}.npz'), rows=[dict(observation_id=o, status='measured') for o in reversed(B0[0])]))
    with pytest.raises(RuntimeError, match='rows differ from the batch'): TC.verified_checkpoints(ck, B0, b)
    spec = importlib.util.spec_from_file_location('teacher_driver_d2', CO.REPO / 'scripts/encounter_data/teacher_driver.py'); D = importlib.util.module_from_spec(spec); spec.loader.exec_module(D)
    assert D.inputs_bound(td / 'rows.parquet', td / 'batches.json', b) == '' and 'not executable' in D.inputs_bound(td / 'rows.parquet', td / 'batches.json', {k: v for k, v in b.items() if k != 'binding_version'})   # d2 accepted a missing version here (Codex d2 review R2); d3 refuses it
    t = R0.copy(); t.loc[0, 'pixel_sha256'] = 'x'; t.to_parquet(tmp_path / 'rows_tampered.parquet', index=False); assert 'rows' in D.inputs_bound(tmp_path / 'rows_tampered.parquet', td / 'batches.json', b)   # refused before any admission


# ------------------------------------------------------------------------------------------------------------------------ F5 inherited roles through the closures (real eligible blocks)
@pytest.fixture(scope='module')
def real_blocks():
    anchors, allow, pix, ident, block_split = IV.anchors_table(lambda m: None)
    tr = sorted(b for b, s in block_split.items() if s == 'train'); va = sorted(b for b, s in block_split.items() if s == 'val'); assert tr and va and 'mixed' not in set(block_split.values())
    return block_split, tr[:3], va[:2]


def test_duplicate_closure_excludes_components_spanning_inherited_train_and_validation_roles(real_blocks):
    block_split, tr, va = real_blocks; base = dict(jpeg_sha256='', pixel_sha256='', archive_image_uid='', lv95_e=np.nan, lv95_n=np.nan, captured_at='')
    spec = [('A', tr[0], 'px1', ''), ('B', va[0], 'px1', ''), ('C', tr[1], 'px2', ''), ('D', tr[2], 'px2', ''), ('E', tr[0], '', 'uidE'), ('F', tr[1], 'px3', 'uidE'), ('G', va[1], 'px3', ''), ('H', va[0], 'px4', '')]
    R = pd.DataFrame([dict(base, pano_id=p, block=b, pixel_sha256=px, archive_image_uid=u, jpeg_sha256=f'j{p}') for p, b, px, u in spec])
    P = pd.DataFrame(dict(pano_id=[p for p, *_ in spec], role='admissible', reasons='', inherited_split=[block_split[b] for _, b, *_ in spec]))
    P2, R2, rec = IV.close_roles(P, R); role = dict(zip(P2.pano_id, P2.role))
    assert role['A'] == role['B'] == 'excluded' and role['E'] == role['F'] == role['G'] == 'excluded'   # direct and transitive (image_uid then pixel) cross-role components excluded whole
    assert role['C'] == role['D'] == role['H'] == 'admissible' and rec['components_crossing_inherited_splits'] == 2 and rec['panoramas_excluded'] == 5   # the positive same-role duplicate stays
    assert all('inherited train / validation' in r for r in P2[P2.role == 'excluded'].reasons)


def test_metadata_closure_never_decodes_a_component_spanning_inherited_roles(real_blocks, tmp_path):
    block_split, tr, va = real_blocks; base = dict(tar='x.tar', archive_path='/nonexistent/protected.tar', in_lookaround=True, tar_header_ok=True, sidecar_ok=True, own_block_allowlisted=True, lv95_n=0.0, captured_at='2025-10-01T10:00:00Z', offset_data=0, size=10)
    R = pd.DataFrame([dict(base, member='t0', pano_id='T', archive_image_uid='shared', lv95_e=1.0, inherited_split=block_split[tr[0]]), dict(base, member='v0', pano_id='V', archive_image_uid='shared', lv95_e=900.0, inherited_split=block_split[va[0]]),
                      dict(base, member='s0', pano_id='S1', archive_image_uid='same', lv95_e=2000.0, inherited_split='train'), dict(base, member='s1', pano_id='S2', archive_image_uid='same', lv95_e=3000.0, inherited_split='train')])
    gate, linked, cross = IV.payload_gate(R, dict(T='admissible', V='no_candidate', S1='admissible', S2='admissible'))
    assert not gate[R.pano_id.isin(['T', 'V'])].any() and cross[R.pano_id.isin(['T', 'V'])].all() and gate[R.pano_id.isin(['S1', 'S2'])].all() and not cross[R.pano_id.isin(['S1', 'S2'])].any()


# ------------------------------------------------------------------------------------------------------------------------ F2 verified independent campaigns gate readiness
def _campaign_fixture(verified):
    views, caps, pairs = [], [], []; level = 'apple_pano_orientation_plus_face_verified_level_20261026'
    def cap(name, s, split, day):
        n = len(views); views.append(dict(observation_id=name + 'v', source_capture_group=name, bundle_row=n if n < 100 else 300000 + n, provider_id=name, split=split, heading_rad=0.0, hfov_deg=65.0, heading_source=level))
        caps.append(dict(capture=name, capture_component=name, setting=s, group=s, split=split, campaign_key='apple|' + day, campaign_identity=f'trip-{name}' if verified else '', campaign_identity_verified=verified)); return name
    def pair(a, b, s):
        ca = next(x for x in caps if x['capture'] == a); cb = next(x for x in caps if x['capture'] == b)
        pairs.append(dict(pair_id=a + '>' + b, context=a, target=b, context_split=ca['split'], target_split=cb['split'], context_component=a, target_component=b, context_campaign=ca['campaign_key'], target_campaign=cb['campaign_key'], setting=s, group=s, qualification='established', corr_view_context=a + 'v', corr_view_target=b + 'v', direction='metadata', providers='apple-apple', dist_m=1.0, date_gap_days=300.0))
    for s in range(20):
        a = cap(f'a{s}', s, 'train', f'2021-01-{1 + s % 5:02}'); b = cap(f'b{s}', s, 'train', f'2022-01-{1 + s % 5:02}'); c = cap(f'c{s}', s, 'val', f'2023-01-{1 + s % 5:02}'); pair(a, b, s); pair(b, a, s); pair(a, c, s)
    for s in range(20, 40):
        a = cap(f'd{s}', s, 'val', f'2024-01-{1 + s % 5:02}'); b = cap(f'e{s}', s, 'val', f'2025-01-{1 + s % 5:02}'); pair(a, b, s)
    V = pd.DataFrame(views); C = pd.DataFrame(caps); O = pd.DataFrame(pairs); V.loc[V.index[-1], 'bundle_row'] = 300000
    fit = O[O.context_split.eq('train') & O.target_split.eq('train')].pair_id.tolist(); prot = dict(principal_qualification=['established'])
    for p, e in (('represented', O[O.target_split.eq('val') & O.setting.lt(20)].pair_id.tolist()), ('excluded_settings', O[O.setting.ge(20)].pair_id.tolist())): prot[p] = dict(fit=fit, eval=e, principal_fit=fit, principal_eval=e, held_out_groups=list(range(20, 40)) if p == 'excluded_settings' else [], held_out_target_captures=[])
    return dict(views=V, captures=C, ordered=O, protocols=prot, ident={'r4_offset': 300000})


class _PassCache:
    SCHEMA = 'stub'
    def __new__(cls, c, *a): return c


def _run_campaign_preflight(tmp_path, monkeypatch, verified):
    M = _campaign_fixture(verified); MF, FE, A, EV, ST, EC, FT = CH.ef(); V = M['views']
    class Cache:
        def __init__(self, *a): pass
        def materialise(self, cs, v, rd, *a): return len(cs), 0
        def read(self, k): g = V[V.source_capture_group.eq(k)]; return dict(S=np.ones((len(g), CO.N), bool), observation_id=g.observation_id.values, heading=g.heading_rad.values, hfov=g.hfov_deg.values, heading_source=g.heading_source.values)
    class Reader:
        trusted = {}; identity = dict(manifest_sha256='m')
        def __init__(self, *a): pass
    recs = dict(camera=dict(convention=dict(tilt_map_supported=True, qualified_faces=['front', 'back'])), qualify=dict(anchor_convention=dict(faces_qualified=['front', 'back'])), teacher=dict(manifest_sha256='m'))
    monkeypatch.setattr(CH, 'load_manifest', lambda _: M); monkeypatch.setattr(CH, 'LaterBundle', Reader); monkeypatch.setattr(CH, 'MergedFeatures', lambda *a: Reader()); monkeypatch.setattr(CH, 'ProvenancedCache', _PassCache); monkeypatch.setattr(CH, 'expected_identity', lambda *a: {})
    monkeypatch.setattr(CH, 'authenticate_upstream', lambda out, n, *a: (recs[n], dict(outputs={}))); monkeypatch.setattr(CH, 'sha_file', lambda p: 'bundle'); monkeypatch.setattr(CH, 'ef', lambda: (MF, types.SimpleNamespace(BundleFeatures=Reader, TokenCache=Cache), A, EV, ST, EC, FT))
    recipe = json.load(open(CO.WORK / 'data_recipe_d1g.json')); (tmp_path / 'cohorts').mkdir(exist_ok=True); return CH.preflight(recipe, 'synthetic', tmp_path, lambda m: None)


def test_proxy_campaigns_never_make_the_data_ready_and_verified_independent_campaigns_do(tmp_path, monkeypatch):
    """The review's reproduction (100 captures, every campaign identity unknown, dated proxies above the minimums) through the real preflight, selector,
    items, admission and split: d1 declared it ready; d2 keeps the proxies as diagnostics and leaves the verified-campaign prerequisite unmet."""
    r = _run_campaign_preflight(tmp_path, monkeypatch, verified=False); assert not r['qualified_recapture_data_ready'] and not r['blockers']
    for p in ('represented', 'excluded_settings'):
        s = r['principal'][p]; assert s['status'] == 'not_evaluable' and s['shortfall']['verified_independent_eval_campaigns'] == dict(required=5, available=0) and s['shortfall']['verified_campaign_evidence_eval_captures'] == dict(required=40, available=0) and not s['campaign_gate']['met'] and s['campaign_gate']['eval']['proxy_campaigns'] >= 5
    assert any('verified campaign evidence unmet' in u for u in r['unmet_constraints']) and any('campaign metadata' in m['input'] for m in r['missing_inputs'])
    r2 = _run_campaign_preflight(tmp_path, monkeypatch, verified=True); assert r2['qualified_recapture_data_ready'] and r2['inferential_claims_supported'] and all(s['campaign_gate']['met'] and s['status'] == 'ok' for s in r2['principal'].values())   # the gate is not a constant false
    C = CH.campaign_evidence(pd.DataFrame(dict(capture=['later:x', 'apple:y'], campaign_key=['apple|2025-10-01', 'apple|2021-08-30']))); assert not C.campaign_identity_verified.any() and C.campaign_evidence.str.startswith('unknown').iloc[0] and C.campaign_evidence.str.startswith('proxy_only').iloc[1]


# ------------------------------------------------------------------------------------------------------------------------ consumable support, example selection
def test_geometry_on_a_feature_less_view_is_evidence_not_consumable_support():
    P = pd.DataFrame(dict(qualification=['geometric_only', 'established', 'geometric_failed'], corr_view_a=['later_masked', 'la', None], corr_view_b=['an', 'an', None])); V = pd.DataFrame(dict(observation_id=['la', 'an']))
    Q = CH.consumable_support(P, V); assert list(Q.qualification) == ['not_checked', 'established', 'geometric_failed'] and list(Q.image_correspondence) == ['geometric_only', 'established', 'geometric_failed'] and list(Q.corr_features_available) == [False, True, True] and list(Q.geometry_qualified) == [False, True, False]


def test_examples_are_selected_by_the_final_qualification_never_the_raw_status():
    S = pd.DataFrame(dict(pair_id=[1, 2, 3], r4_status=['established', 'established', 'geometric_failed'], qualification=['geometric_failed', 'established', 'geometric_failed'], demoted_by_effective_support=[True, False, False]))
    g = QU.example_groups(S); assert list(g['established'].pair_id) == [2] and list(g['demoted_by_effective_support'].pair_id) == [1] and not len(g['geometric_only'])


# ------------------------------------------------------------------------------------------------------------------------ real d2 outputs (skip when absent)
REPEATED = [('17678889792975650289', '12554742166547522185'), ('17678889792975687141', '13684524449398383492'), ('17678889792975749079', '12554742166565103379'), ('7510464422379613436', '12554742166565229759'), ('7510464422379614324', '12554742166565170391')]


@pytest.mark.skipif(not (D2 / 'qualify' / 'qualify.json').exists(), reason='d2 qualify stage not built on this machine')
def test_real_requalification_applies_effective_support_and_demotes_the_repeated_target_pairs():
    q = json.load(open(D2 / 'qualify' / 'qualify.json')); S = pd.read_parquet(D2 / 'qualify' / 'pairs.parquet'); V = pd.read_parquet(D2 / 'qualify' / 'view_pairs.parquet')
    assert q['effective_support']['version'] == 'effective-support-v1' and q['raw_replica_mismatches'] == 0 and len(S) > 0
    for lp, ap in REPEATED:   # the review's five severely repeated-target pairs (7-8 distinct targets among 40-45 raw inliers): never established under one-to-one support
        r = S[(S.later_pano == lp) & (S.anchor_pano == ap)].iloc[0]; assert r.r4_status == 'established' and r.qualification != 'established' and r.demoted_by_effective_support
    E = S[S.qualification.isin(['established', 'geometric_only'])]; ev = V.set_index(['later_obs', 'anchor_obs'])
    for r in E.itertuples(index=False):
        v = ev.loc[(r.corresponding_later_obs, r.corresponding_anchor_obs)]; assert v.eff_geometric and v.eff_inliers >= 40 and min(v.eff_cells_a, v.eff_cells_b) >= 6 and min(v.eff_extent_a_px, v.eff_extent_b_px) >= 64.75
    assert (S[S.qualification == 'established'].unique_depth_cells >= 15).all() and (S.consumable_support == (S.qualification.isin(['established', 'geometric_only']) & S.corresponding_later_measured)).all()
    names = {p.name.rsplit('_', 1)[0] for p in (D2 / 'qualify' / 'examples').glob('*.jpg')}; assert names <= {'established', 'geometric_only', 'depth_failed', 'demoted_by_effective_support'}


@pytest.mark.skipif(not (D3 / 'cohorts' / 'cohorts.json').exists(), reason='d3 cohorts stage not built on this machine')
def test_real_cohorts_resume_exactly_refuse_a_corrupted_nested_output_and_stay_unready(tmp_path):
    c = json.load(open(D3 / 'cohorts' / 'cohorts.json')); assert c['receipt']['outputs']['views']['path'] == 'manifest/views.parquet'
    assert CO.stage_complete(D3 / 'cohorts', 'cohorts', c['recipe_sha256'], c['receipt']['inputs'], lambda m: None) is not None   # the d1 no-op resume refused here
    cp = tmp_path / 'cohorts'; (cp / 'manifest').mkdir(parents=True); shutil.copy2(D3 / 'cohorts' / 'cohorts.json', cp)
    for k, ent in c['receipt']['outputs'].items(): shutil.copy2(D3 / 'cohorts' / ent['path'], cp / ent['path'])
    assert CO.stage_complete(cp, 'cohorts', c['recipe_sha256'], c['receipt']['inputs'], lambda m: None) is not None
    raw = bytearray((cp / 'manifest' / 'captures.parquet').read_bytes()); raw[len(raw) // 2] ^= 0xFF; (cp / 'manifest' / 'captures.parquet').write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match='differs from its recorded identity'): CO.stage_complete(cp, 'cohorts', c['recipe_sha256'], c['receipt']['inputs'], lambda m: None)
    pf = json.load(open(D3 / 'cohorts' / 'preflight.json')); assert not pf['qualified_recapture_data_ready'] and not pf['inferential_claims_supported'] and not pf['experiment_authorized'] and all(not s['campaign_gate']['met'] and not s['inferential_support']['met'] for s in pf['principal'].values())
    prov = json.load(open(D3 / 'cohorts' / 'cache' / 'provenance.json')) if (D3 / 'cohorts' / 'cache' / 'provenance.json').exists() else dict(records={})
    for cap, ent in prov['records'].items(): assert ent['dataset'] == (CO.DATASET if cap.startswith('later:') else LF.R4_DATASET)
    C = pd.read_parquet(D3 / 'cohorts' / 'manifest' / 'captures.parquet'); assert not C.campaign_identity_verified.any() and set(C.campaign_evidence.str.split(':').str[0]) <= {'unknown', 'proxy_only'}


@pytest.mark.skipif(not (D3 / 'compat' / 'teacher.json').exists(), reason='d3 teacher compatibility receipt not written on this machine')
def test_real_teacher_store_is_consumed_only_through_its_compatibility_receipt():
    recipe, rsha = CO.load_recipe(CO.WORK / 'data_recipe_d3.json'); rec, auth = CO.authenticate_upstream(D3, 'teacher', recipe, rsha, lambda m: None)
    assert auth['compatibility']['declared'] and rec['rows'] == 9956 and rec['measured'] == 4765 and (D3 / 'teacher').resolve() == (CO.BULK / 'd1a' / 'teacher').resolve()
    m = CO.load_json(D3 / 'teacher' / 'manifest.json'); assert m['rows_parquet_sha256'] == auth['compatibility']['files']['rows.parquet'] and m['batches_sha256'] == auth['compatibility']['files']['batches.json']
