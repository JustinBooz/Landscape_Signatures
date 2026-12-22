#!/usr/bin/env python3
"""Fail-closed verification for generations assembled by scene_graph_assemble_fast.py (sparse part x atom matrices).
Identical to scene_graph_verify for identity, coverage, dependencies, store shapes, node / pair / triple coverage, depth
validity, words and boundary measurements; the atom checks re-run the full archive join (`full_atom_join`) for a random
sample of images per shard (all images of a shard when it holds <= sample) and compare activation, overlap area, firing
area and support-cell count exactly; every image's row count and firing-area row must be present.
Modes: --root R --rule U8E8 [--sample 3] [--no-shas]
"""
import argparse, itertools, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scene_graph_contract import SCHEMA, LAYERS, FAMILIES, sha_file, code_hashes, require_current, cells_of, boundary_evidence, digest
from scene_graph_verify import STORE_SHAPES, FIELDS, CAMP
from scene_graph_assemble_fast import load_part_atoms, ATOMS_FORMAT
ROOT = Path('/home/jubooz/landscape_signatures')


def validate_shard(z, sc, tables, words, part_atoms, sample, rng):
    from scene_graph_pass import overlap_matrix, AtomArchive, full_atom_join
    W, area = overlap_matrix(); n = len(sc); archive = AtomArchive() if (sc.status == 'ok').any() else None
    for key, shape in STORE_SHAPES.items():
        if key not in z or z[key].shape != (n, *shape): raise ValueError(f'missing/wrong-shaped store field {key}')
    if not np.array_equal(z['global_index'], sc.global_index): raise ValueError('store/sidecar identity mismatch')
    if not np.array_equal(z['row_ok'], sc.status == 'ok'): raise ValueError('row status mismatch')
    for name, fields in FIELDS.items():
        if name == 'atoms': continue
        missing = fields - set(tables[name].columns)
        if missing: raise ValueError(f'{name} missing required fields {sorted(missing)}')
    scenes = tables['scenes']; nodes = tables['nodes']; edges = tables['edges']; relations = tables['relations']
    idx, act, ov, cnt = part_atoms; rowpos = {tuple(k): i for i, k in enumerate(map(tuple, idx))}
    g_nodes = {k: v for k, v in nodes.groupby(['global_index', 'layer'], sort=False)}; g_edges = {k: v for k, v in edges.groupby(['global_index', 'layer'], sort=False)}; g_rel = {k: v for k, v in relations.groupby(['global_index', 'layer'], sort=False)}   # grouped once: filtering the whole tables per row and layer was O(rows²) per shard (2026-09-30)
    e_nodes, e_edges, e_rel = nodes.iloc[0:0], edges.iloc[0:0], relations.iloc[0:0]
    if scenes.global_index.duplicated().any() or set(scenes.global_index) != set(sc.global_index): raise ValueError('scene coverage/duplicates')
    aligned = scenes.set_index('global_index').loc[sc.global_index]
    if not np.array_equal(aligned.image_uid, sc.image_uid) or not np.array_equal(aligned.status, sc.status): raise ValueError('scene identity/status mismatch')
    if not np.array_equal(words['global_index'], z['global_index']): raise ValueError('word identity mismatch')
    for fam in FAMILIES:
        for key in ('ids', 'score', 'p_node', 'share_vocab'):
            if fam + '/' + key not in words or words[fam + '/' + key].shape[:3] != (n, 4, 8): raise ValueError(f'missing word field {fam}/{key}')
    ok_rows = [i for i, r in sc.iterrows() if r.status == 'ok']; sampled = set(rng.choice(ok_rows, min(sample, len(ok_rows)), replace=False).tolist()) if ok_rows else set()
    for i, r in sc.iterrows():
        gi = int(r.global_index)
        if r.status != 'ok':
            if r.status != 'undecodable' or not str(r.reason).strip(): raise ValueError(f'{gi}: unresolved failure {r.status}')
            if (nodes.global_index == gi).any(): raise ValueError('failed row has nodes')
            continue
        if (gi, -1, -1) not in rowpos: raise ValueError('missing firing-area row in the part-atom store')
        cells = archive.cells(gi)
        if digest({str(c): [ids.tolist(), v.tolist()] for c, (ids, v) in cells.items()}) != r.atom_codes_sha256: raise ValueError('atom input hash changed')
        expected = W[:, cells_of(r.E_bits_hex)].sum(1) >= .5
        if not np.array_equal(np.unpackbits(z['support'][i])[:1089].astype(bool), expected): raise ValueError('mask support differs from ledger integer bits')
        if not np.isfinite(r.stream_identity_cos) or r.stream_identity_cos < .995: raise ValueError('missing/failing stream identity')
        camera = json.loads(r.camera_json)
        for key in ('gravity_source', 'gravity_source_code', 'gravity_up', 'gravity_reason', 'moge_horizon', 'up_qualifying_pixels', 'intrinsics', 'fov_src'):
            if key not in camera: raise ValueError(f'missing camera field {key}')
        if camera['gravity_source_code'] == 0 and not camera['gravity_reason']: raise ValueError('unexplained gravity null')
        for field in ('pixel_sha256', 'atom_codes_sha256'):
            if len(str(r[field])) != 64: raise ValueError(f'missing {field}')
        for li, L in enumerate(LAYERS):
            nd = g_nodes.get((gi, L), e_nodes); ed = g_edges.get((gi, L), e_edges)
            if len(nd) != 8 or set(nd.heap_id) != set(range(7, 15)): raise ValueError('node coverage must be eight unique slots')
            if len(ed) != 28 or set(zip(ed.node_a, ed.node_b)) != set(itertools.combinations(range(7, 15), 2)): raise ValueError('pair coverage must be 28 unique pairs')
            slot = z['labels'][i, li]; present = z['cnt'][i, li] > 0
            for key in ('al_q', 'raw_q'):
                if (np.linalg.norm(z[key][i, li, present].astype(float), axis=-1) == 0).any(): raise ValueError('missing node embedding')
            for key in ('al_s', 'raw_s'):
                values = z[key][i, li, present]
                if not np.isfinite(values).all() or (values <= 0).any(): raise ValueError('invalid vector quantization scales')
            for key in ('pp', 'pp_sd', 'cls_part', 'nonE_share', 'cls_removed', 'patch_removed'):
                if not np.isfinite(z[key][i, li]).all(): raise ValueError(f'missing attention measurement {key}')
            mass = z['pp'][i, li].astype(float).sum(-1) + z['nonE_share'][i, li].astype(float)
            if not np.allclose(mass[present], 1, atol=.002): raise ValueError('attention/support conservation')
            if not np.array_equal(slot != 255, expected) or not np.isin(slot, [*range(8), 255]).all(): raise ValueError('label/support mismatch')
            expected_atoms = None
            if i in sampled:
                expected_atoms = {(a['slot'], a['atom']): a for a in full_atom_join(cells, [np.flatnonzero(slot == j) for j in range(8)], W, area, archive)}
            for j in range(8):
                node = nd[nd.heap_id == j + 7].iloc[0]; count = int((slot == j).sum())
                if bool(node.exists) != (count > 0) or int(z['cnt'][i, li, j]) != count: raise ValueError('node existence/count mismatch')
                if (gi, L, j + 7) not in rowpos: raise ValueError('missing part-atom row')
                if not count:
                    if not node.reason_missing: raise ValueError('missing node without reason')
                    continue
                v = float(z['node_valid_share'][i, li, j]); dist = float(z['node_dist'][i, li, j]); tier = int(z['node_tier'][i, li, j])
                if not 0 <= v <= 1 or np.isfinite(dist) != (v >= .5) or (tier == 255) != (v < .5): raise ValueError('depth validity violated')
                if (pd.isna(node.dist_m) != (not np.isfinite(dist))) or (np.isfinite(dist) and not np.isclose(node.dist_m, dist)): raise ValueError('graph/store depth mismatch')
                if v >= .5 and (not np.isfinite(z['node_logdepth_mad'][i, li, j]) or not np.isfinite(z['node_logdepth_iqr'][i, li, j])): raise ValueError('missing depth dispersion')
                if node.word_reference_count <= 0 or pd.isna(node.word_reference_underpowered): raise ValueError('missing word-reference reliability')
                if (v < .5 and not node.depth_reason) or (pd.isna(node.surface_orientation) and not node.reason_orientation) or (pd.isna(node.above_below_horizon) and not node.reason_horizon): raise ValueError('unexplained missing node measurement')
                row = act.getrow(rowpos[(gi, L, j + 7)])
                if row.nnz != node.all_atom_count: raise ValueError('atom association count mismatch')
                if expected_atoms is not None:
                    truth = {a: t for (s_, a), t in expected_atoms.items() if s_ == j}
                    if set(row.indices.tolist()) != set(truth): raise ValueError('missing firing-atom associations')
                    fa = act.getrow(rowpos[(gi, -1, -1)]); ovr = ov.getrow(rowpos[(gi, L, j + 7)]); cr = cnt.getrow(rowpos[(gi, L, j + 7)])
                    for a, t in truth.items():
                        if not np.isclose(row[0, a], t['activation'], rtol=1e-5, atol=1e-8) or not np.isclose(ovr[0, a], t['overlap_area_px'], rtol=1e-5) or not np.isclose(fa[0, a], t['firing_area_px'], rtol=1e-6) or int(round(cr[0, a])) != len(t['support_cells']): raise ValueError('part-atom matrix differs from the full archive join')
                for fam in FAMILIES:
                    ids = words[fam + '/ids'][i, li, j]; evidence = json.loads(node[f'term_evidence_{fam}'])
                    if not len(evidence) or len(evidence) != int((ids >= 0).sum()) or any(not x.get('term') for x in evidence): raise ValueError('missing verbatim terms')
                    for key in ('score', 'p_node', 'share_vocab'):
                        vals = words[fam + '/' + key][i, li, j][ids >= 0]
                        if not np.isfinite(vals).all() or (key != 'score' and ((vals < 0) | (vals > 1)).any()): raise ValueError('invalid word score/null')
            for e in ed.itertuples():
                if not e.both_exist: continue
                measured = boundary_evidence(slot, z['cell_depth'][i], int(e.node_a) - 7, int(e.node_b) - 7)
                if e.boundary_valid_pairs != measured['boundary_valid_pairs'] or e.boundary_jump_pairs != measured['boundary_jump_pairs']: raise ValueError('boundary measurement mismatch')
                if e.occludes in ('a_occludes_b', 'b_occludes_a') and measured['boundary_relation'] != 'occlusion_boundary': raise ValueError('unsupported occlusion')
            nr = int(nd.exists.sum()); rel = g_rel.get((gi, L), e_rel)
            if len(rel) != nr * (nr - 1) * (nr - 2) // 2: raise ValueError('ternary relation coverage')
    ok_ids = set(sc.loc[sc.status == 'ok', 'global_index'])
    for table in (nodes, edges, relations):
        if not set(table.global_index).issubset(ok_ids): raise ValueError('graph records for absent/failed scene')
    if sc.loc[sc.status == 'ok', 'stream_identity_cos'].median() < .999: raise ValueError('stream identity median below .999')
    return len(sampled)


_G = {}
def _verify_stem(job):
    """One shard: receipts, dependency and checksum checks, then validate_shard. Returns (stem, seen rows, sampled count, error)."""
    stem, rt = job; rt = Path(rt); led, ref, refp, check_shas, sample, start = _G['led'], _G['ref'], _G['refp'], _G['check_shas'], _G['sample'], _G['start']
    rng = np.random.default_rng([_G['seed'], int(digest(stem)[:8], 16)]); sc_seen = None; n_sampled = 0
    try:
        store = rt / 'store'; rec = json.loads((store / f'{stem}.receipt.json').read_text()); require_current(rec)
        if rec['dependencies']['code'] != code_hashes(): raise ValueError('stale extraction code')
        if not rec['dependencies']['models']['dinotxt'].get('head_sha256') or not rec['dependencies']['models']['dinotxt'].get('backbone_sha256') or not rec['dependencies']['models']['moge'].get('ckpt_sha256'): raise ValueError('missing model hashes')
        for name, sha in rec['dependencies']['atom_inputs'].items():
            if check_shas and sha_file(name) != sha: raise ValueError('changed atom/mask provenance')
        sc = pd.read_parquet(store / f'{stem}.sidecar.parquet'); sc_seen = sc[['global_index', 'image_uid', 'status']]
        frozen = led[led.global_index.isin(sc.global_index)].sort_values('row_index_in_file').reset_index(drop=True)
        if digest(frozen.to_dict('records')) != rec['dependencies']['ledger_rows']: raise ValueError('ledger input fingerprint changed')
        for key, path in (('npz_sha256', store / f'{stem}.npz'), ('sidecar_sha256', store / f'{stem}.sidecar.parquet')):
            if check_shas and sha_file(path) != rec[key]: raise ValueError(f'{key} mismatch')
        if ref and ref['dependencies']['stores'].get(stem) != rec['npz_sha256']: raise ValueError('reference/store dependency mismatch')
        wr = json.loads((rt / 'words' / f'{stem}.receipt.json').read_text()); gr = json.loads((rt / 'graphs' / f'{stem}.receipt.json').read_text())
        for receipt in (wr, gr):
            require_current(receipt)
            if receipt['dependencies']['code'] != code_hashes() or receipt['dependencies']['store_sha256'] != rec['npz_sha256']: raise ValueError('stale words/graph dependency')
        if gr.get('atoms_format') != ATOMS_FORMAT or gr['dependencies'].get('fast_assembler') != sha_file(Path(__file__).with_name('scene_graph_assemble_fast.py')): raise ValueError('graph assembled by another assembler version')
        if wr['dependencies']['reference_sha256'] != sha_file(refp): raise ValueError('stale word reference')
        if check_shas and sha_file(rt / 'words' / f'{stem}.npz') != wr['npz_sha256']: raise ValueError('word checksum mismatch')
        if gr['dependencies']['words_sha256'] != wr['npz_sha256']: raise ValueError('stale graph words')
        tables = {}
        for name in ('scenes', 'nodes', 'edges', 'relations'):
            path = rt / 'graphs' / f'{stem}.{name}.parquet'
            if check_shas and sha_file(path) != gr[name + '_sha256']: raise ValueError(f'{name} checksum mismatch')
            tables[name] = pd.read_parquet(path)
        pap = rt / 'graphs' / f'{stem}.part_atoms.npz'
        if check_shas and sha_file(pap) != gr['part_atoms_sha256']: raise ValueError('part_atoms checksum mismatch')
        with np.load(store / f'{stem}.npz') as zf, np.load(rt / 'words' / f'{stem}.npz', allow_pickle=True) as wf: z = {k: zf[k] for k in zf.files}; words = {k: wf[k] for k in wf.files}   # materialise once: lazy npz access inside the per-row loop was O(rows) per row (2026-09-30)
        n_sampled = validate_shard(z, sc, tables, words, load_part_atoms(pap), sample, rng); print(f'verified {stem}: {len(sc)} rows, {time.time() - start:.0f}s', flush=True)
    except Exception as exc: return stem, sc_seen, 0, f'{stem}: {type(exc).__name__}: {exc}'
    return stem, sc_seen, n_sampled, None


def verify(root, rule, check_shas=True, sample=3, seed=20260929, workers=1, big_rows=5000, big_workers=1):
    start = time.time(); dest = Path(root); bad = []; seen = []; sampled_total = 0; rng = np.random.default_rng(seed)
    pending = dest / 'verify_complete.json.tmp'; pending.write_text(json.dumps(dict(complete=False, production_complete=False, schema=SCHEMA, scope='gallery', atoms_format=ATOMS_FORMAT, reason='verification started; not complete'))); pending.replace(dest / 'verify_complete.json')
    led = pd.read_parquet(CAMP / f'ledger_{rule}.parquet', filters=[('eligible', '==', True)]); full_n = len(led)
    spec = json.loads((dest / 'scope.json').read_text())
    if spec.get('kind') != 'gallery' or spec.get('rule') != rule: raise ValueError('invalid explicit analysis scope')
    ids = spec['global_indices']
    if len(ids) != len(set(ids)) or not ids or not set(ids).issubset(set(led.global_index)): raise ValueError('invalid scoped population')
    led = led[led.global_index.isin(ids)]
    where = {p.name.removesuffix('.receipt.json'): dest for p in (dest / 'store').glob('*.receipt.json')}
    refp = dest / 'reference/reference_complete.json'
    try:
        ref = json.loads(refp.read_text()); require_current(ref)
        if ref['dependencies']['code'] != code_hashes(): raise ValueError('stale reference code')
        if set(ref['dependencies']['stores']) != set(where): raise ValueError('reference shard coverage differs')
        for name, sha in ref['checkpoint_shas'].items():
            if check_shas and sha_file(refp.parent / name) != sha: raise ValueError('reference checksum mismatch')
    except Exception as exc: bad.append('reference: ' + str(exc)); ref = None
    _G.update(led=led, ref=ref, refp=refp, check_shas=check_shas, sample=sample, seed=seed, start=start)
    jobs = [(stem, str(rt)) for stem, rt in sorted(where.items())]
    if workers > 1:                                                     # shards at or above big_rows run big_workers at a time (peak memory about 3.7 MB per row, 2026-09-30), the rest workers-wide
        rows = {stem: json.loads((Path(rt) / 'store' / f'{stem}.receipt.json').read_text()).get('rows', 0) for stem, rt in jobs}
        big = sorted([j for j in jobs if rows[j[0]] >= big_rows], key=lambda j: -rows[j[0]]); small = [j for j in jobs if rows[j[0]] < big_rows]
        from multiprocessing import get_context
        results = []
        for phase, n_workers in ((small, workers), (big, big_workers)):
            if not phase: continue
            print(f'verifying {len(phase)} shards holding {sum(rows[j[0]] for j in phase)} rows with {n_workers} workers', flush=True)
            with get_context('fork').Pool(n_workers) as pool: results += list(pool.imap_unordered(_verify_stem, phase))
    else: results = [_verify_stem(j) for j in jobs]
    for stem, sc_seen, n_sampled, err in sorted(results):
        if err: bad.append(err)
        if sc_seen is not None: seen.append(sc_seen)
        sampled_total += n_sampled
    seen = pd.concat(seen, ignore_index=True) if seen else pd.DataFrame(columns=['global_index', 'image_uid', 'status'])
    dup = int(seen.global_index.duplicated().sum()); expected = set(led.global_index); actual = set(seen.global_index)
    match = led[['global_index', 'image_uid']].merge(seen, on='global_index', suffixes=('', '_actual'))
    uid = int((match.image_uid != match.image_uid_actual).sum()); missing = len(expected - actual); extra = len(actual - expected)
    if not check_shas: bad.append('checksums disabled: diagnostic only, cannot certify')
    ok = bool(len(expected) > 0 and not bad and not dup and not uid and not missing and not extra)
    rep = dict(complete=ok, schema=SCHEMA, scope='gallery', atoms_format=ATOMS_FORMAT, atom_join_sampled_images=sampled_total, sample_per_shard=sample, production_complete=False, all_rows_covered=not missing and not extra, corpus_rows_eligible=full_n, rows_expected=len(expected), rows_covered=len(actual & expected), rows_missing_from_store=missing, rows_not_in_scope=extra, duplicates=dup, uid_mismatches=uid, status_counts=seen.status.value_counts().to_dict(), bad=bad[:200], bad_count=len(bad), code=code_hashes(), verifier_sha256=sha_file(__file__), seconds=time.time() - start)
    tmp = dest / 'verify_complete.json.tmp'; tmp.write_text(json.dumps(rep, indent=2)); tmp.replace(dest / 'verify_complete.json')
    print(json.dumps({k: rep[k] for k in ('complete', 'rows_expected', 'rows_covered', 'bad_count', 'atom_join_sampled_images', 'seconds')}), flush=True); return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--rule', default='U8E8'); ap.add_argument('--sample', type=int, default=3); ap.add_argument('--no-shas', action='store_true'); ap.add_argument('--workers', type=int, default=1); ap.add_argument('--big-rows', type=int, default=5000); ap.add_argument('--big-workers', type=int, default=1); a = ap.parse_args()
    sys.exit(0 if verify(a.root, a.rule, not a.no_shas, a.sample, workers=a.workers, big_rows=a.big_rows, big_workers=a.big_workers) else 1)
