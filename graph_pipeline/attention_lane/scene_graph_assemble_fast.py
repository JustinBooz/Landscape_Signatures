#!/usr/bin/env python3
"""City-scale assembler (2026-09-29, phase-1 city representations). Same scenes / nodes / edges / relations tables as
scene_graph_assemble.py (its geometry, boundary and relation code is imported and reused unchanged); the exploded
atom-association table (one row per node x atom x cell list; ~12,000 rows and ~30 s per image) is replaced by a sparse
part x atom matrix per shard with the SAME quantities: activation (area-weighted activation over the atom's firing area,
restricted to the part), overlap_area_px, firing_area_px and support-cell count. The per-cell hit lists are not stored;
they are reproducible on demand from the frozen atom archive (`scene_graph_pass.full_atom_join`). Certification:
`certify --root <generation with exploded tables>` compares every quantity against the exploded tables exactly.
Modes: certify --root R | assemble --root R --shard-range a:b [--workers N]
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
ROOT = Path('/home/jubooz/landscape_signatures'); sys.path[:0] = [str(ROOT / 'graph_pipeline/attention_lane'), str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/archive_ingestion'), str(ROOT / 'scripts/one_off')]
import scene_graph_assemble as SA
from scene_graph_assemble import CAMP, LAYERS, G, NP, BAND, TIER_NAMES, ROLES, save_json, heap_id, node_geometry, touches
from scene_graph_contract import SCHEMA, require_current, resume_matches, code_hashes, digest, boundary_evidence, sha_file
VERSION = 'sg_assemble_fast_v1_20260929'; ATOMS_FORMAT = 'part_atom_csr_v1'; N_ATOMS = 32768; CROP = 518; CE_AREA = (CROP / 8) ** 2


def part_atom_matrices(cells, labels, W, A):
    """cells: {cell: (atom ids, activations)}; labels: (4, 1089) slots. Returns per layer (8 x 32768) CSR of activation
    and overlap area, plus firing_area (32768,) and support-cell counts, computed with sparse products:
    activation[j, a] = sum_c inter_j[c] * act[c, a] / firing_area[a];  overlap[j, a] = sum_c inter_j[c] * fires[c, a]."""
    if not cells: return None
    rows, cols, vals = [], [], []
    for c, (ids, acts) in cells.items(): rows.extend([c] * len(ids)); cols.extend(ids.tolist()); vals.extend(acts.tolist())
    F = sparse.csr_matrix((np.asarray(vals, np.float64), (rows, cols)), shape=(64, N_ATOMS)); B = F.copy(); B.data[:] = 1.0
    nfire = np.asarray(B.sum(0)).ravel(); firing_area = nfire * CE_AREA
    out = []
    for li in range(len(LAYERS)):
        slot = np.asarray(labels[li]); P = np.zeros((8, 64))
        for j in range(8):
            m = np.flatnonzero(slot == j)
            if len(m): P[j] = (W[m] * A[m, None]).sum(0)
        act = sparse.csr_matrix(P) @ F; ov = sparse.csr_matrix(P) @ B
        act = act.multiply(1.0 / np.where(firing_area > 0, firing_area, 1.0)[None, :]).tocsr(); act.eliminate_zeros(); ov = ov.tocsr(); ov.eliminate_zeros()
        cnt = (sparse.csr_matrix(P > 0).astype(np.float64) @ B).tocsr(); cnt.eliminate_zeros()
        out.append((act, ov, cnt))
    return out, firing_area


def assemble_shard(stem, root, rule, log=print):
    root = Path(root); out = root / 'graphs'; out.mkdir(parents=True, exist_ok=True); rec_p = out / f'{stem}.receipt.json'
    t0 = time.time(); z = np.load(root / 'store' / f'{stem}.npz'); sc = pd.read_parquet(root / 'store' / f'{stem}.sidecar.parquet'); wp = root / 'words' / f'{stem}.npz'
    srec = json.loads((root / 'store' / f'{stem}.receipt.json').read_text()); assert (z['global_index'] == sc.global_index.to_numpy()).all(), 'store / sidecar identity mismatch'
    require_current(srec)
    if not wp.exists(): raise ValueError('word stage is required before graph assembly')
    wz = np.load(wp, allow_pickle=True); wrec = json.loads((root / 'words' / f'{stem}.receipt.json').read_text()); require_current(wrec)
    z = {k: z[k] for k in z.files}; wz = {k: wz[k] for k in wz.files}      # materialise once: a lazy NpzFile re-reads and decompresses the whole array on every access, which made the per-node loops O(rows) per scene (2026-09-30, 1.7 s vs 0.25 s per scene on 1,000-row shards)
    word_index = {(int(row), int(layer), int(slot)): k for k, (row, layer, slot) in enumerate(zip(wz['node_row'], wz['node_layer'], wz['node_heap']))}
    from scene_graph_pass import AtomArchive, overlap_matrix
    import corpus_pass as CP
    archive = AtomArchive(); W, A = overlap_matrix()
    vocab = {fam: CP.load_terms(fam.split('.')[0]) for fam in ('measured.templated', 'open.bare')}
    import pyarrow.dataset as ds
    meta_path = ROOT / 'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
    context = ds.dataset(meta_path, format='parquet').to_table(filter=ds.field('embedding_file') == stem + '.pt').to_pandas().set_index('global_index')
    dependencies = dict(code=code_hashes(), fast_assembler=sha_file(__file__), atoms_format=ATOMS_FORMAT, store_sha256=sha_file(root / 'store' / f'{stem}.npz'), words_sha256=sha_file(wp), sidecar_sha256=sha_file(root / 'store' / f'{stem}.sidecar.parquet'), atom_inputs=archive.provenance, context=digest(context.reset_index().to_dict('records')), vocabulary={k: digest(v) for k, v in vocab.items()})
    outputs = {name + '_sha256': out / f'{stem}.{name}.parquet' for name in ('scenes', 'nodes', 'edges', 'relations')}; outputs['part_atoms_sha256'] = out / f'{stem}.part_atoms.npz'
    if resume_matches(rec_p, dependencies, outputs): return 'done'
    led = pd.read_parquet(CAMP / f'ledger_{rule}.parquet', filters=[('embedding_file', '==', stem + '.pt'), ('eligible', '==', True)]).set_index('global_index')
    assert set(sc.global_index).issubset(set(led.index)) and (led.loc[sc.global_index, 'image_uid'].to_numpy() == sc.image_uid.to_numpy()).all(), 'ledger identity mismatch'
    scenes = []; nodes = []; edges = []; relations = []; pa_rows = []; pa_act = []; pa_ov = []; pa_cnt = []; pa_index = []
    for i, r in sc.iterrows():
        gi = int(r.global_index); base = dict(global_index=gi, image_uid=r.image_uid, embedding_file=r.embedding_file, row_index_in_file=int(r.row_index_in_file), sample_key=r.sample_key, image_type=r.image_type, source=r.source, place=int(r.place), E=int(r.E), U=int(r.U), C=int(r.C), status=r.status, reason=r.reason)
        ctx = context.loc[gi]
        for key in ('lv95_easting', 'lv95_northing', 'stl_type', 'capture_date', 'camera_make', 'camera_model', 'fov_variant'):
            value = ctx[key]; base[key] = None if pd.isna(value) else value
        base.update(context_missing_json=json.dumps({k: 'absent in frozen manifest context' for k in ('lv95_easting', 'lv95_northing', 'stl_type', 'capture_date', 'camera_make', 'camera_model', 'fov_variant') if base[k] is None}), schema=SCHEMA, provenance_json=json.dumps(dependencies, default=str), camera_json=r.camera_json, pixel_sha256=r.pixel_sha256, atom_codes_sha256=r.atom_codes_sha256)
        if r.status != 'ok': scenes.append(dict(base, support_patches=None, stream_identity_cos=None, fov_known=None, fov_x_out=None, mass_landscape=None, mass_mixed=None, mass_capture=None, mass_weak=None, mass_tunnel=None, top_atoms='', reason_missing='extraction not ok')); continue
        ar = int(r.array_row); li12 = LAYERS.index(12); mass = z['atom_mass'][ar, li12].astype(np.float32).sum(0)
        cl = archive.cells(gi)
        if digest({str(c): [ids.tolist(), v.tolist()] for c, (ids, v) in cl.items()}) != r.atom_codes_sha256: raise ValueError('atom archive changed since extraction')
        mats, firing_area = part_atom_matrices(cl, z['labels'][ar], W, A)
        act12 = mats[li12][0]; total = np.asarray(act12.sum(0)).ravel(); order = np.argsort(-total, kind='stable')[:10]
        scenes.append(dict(base, support_patches=int(r.support_patches), stream_identity_cos=(None if np.isnan(r.stream_identity_cos) else float(r.stream_identity_cos)), fov_known=bool(z['fov_known'][ar]), fov_x_out=(None if np.isnan(float(z['fov_x_out'][ar])) else float(z['fov_x_out'][ar])), mass_landscape=float(mass[0]), mass_mixed=float(mass[1]), mass_capture=float(mass[2]), mass_weak=float(mass[3]), mass_tunnel=float(mass[4]), top_atoms=' '.join(f'a{a}:{total[a]:.6f}' for a in order if total[a] > 0), reason_missing='', extractor_version=srec.get('version'), moge=srec.get('moge'), store_sha256=srec.get('npz_sha256'), mass_total=float(total.sum())))
        camera = json.loads(r.camera_json)
        for li, L in enumerate(LAYERS):
            slot = z['labels'][ar, li]; act, ov, cnt = mats[li]
            for j in range(8):
                pa_index.append((gi, L, j + 7)); pa_rows.append(act.getrow(j)); pa_ov.append(ov.getrow(j)); pa_cnt.append(cnt.getrow(j))
            atoms_by_node = {j: set(act.getrow(j).indices.tolist()) for j in range(8)}
            for j in range(8):
                g = node_geometry(slot, 3, j); h = heap_id(3, j)
                if g is None: nodes.append(dict(global_index=gi, layer=L, depth=3, heap_id=h, group_d2=j // 2, group_d1=j // 4, exists=False, reason_missing='no patches (early-stopped cut)')); continue
                rec = dict(global_index=gi, layer=L, depth=3, heap_id=h, group_d2=j // 2, group_d1=j // 4, exists=True, reason_missing='', store_ref=f'{stem}:{ar}:{L}:{j}', **g)
                rec.update(cls_attention_heads=z['cls_part'][ar, li, :, j].astype(np.float32).tolist(), head_dispersion_mean=float(np.nanmean(z['pp_sd'][ar, li, j].astype(np.float32))), nonE_attention_share=float(z['nonE_share'][ar, li, j]), boundary_share=float(z['boundary_share'][ar, li, j]),
                           dist_m=(None if np.isnan(float(z['node_dist'][ar, li, j])) else float(z['node_dist'][ar, li, j])), dist_tier=TIER_NAMES.get(int(z['node_tier'][ar, li, j]), 'no_depth'), logdepth_mad=(None if np.isnan(float(z['node_logdepth_mad'][ar, li, j])) else float(z['node_logdepth_mad'][ar, li, j])), logdepth_iqr=(None if np.isnan(float(z['node_logdepth_iqr'][ar, li, j])) else float(z['node_logdepth_iqr'][ar, li, j])),
                           left_right=('left' if g['centroid_col'] < (G - 1) / 2 else 'right'), above_below_horizon={0: 'above', 1: 'below', 2: 'straddles', 3: None}[int(z['node_horizon'][ar, li, j])], reason_horizon='' if int(z['node_horizon'][ar, li, j]) != 3 else 'no rendered horizon; estimated horizon retained separately in camera record',
                           surface_orientation=['sideways', 'up', 'down', 'towards', 'mixed', None][int(z['node_orientation'][ar, li, j])], reason_orientation='' if int(z['node_orientation'][ar, li, j]) != 5 else 'fewer than 50 percent valid normal pixels',
                           orientation_shares=z['node_orientation_shares'][ar, li, j].tolist(), orientation_frame=camera['gravity_source'], valid_depth_share=float(z['node_valid_share'][ar, li, j]), normal_valid_share=float(z['node_normal_valid_share'][ar, li, j]), depth_reason='' if int(z['node_tier'][ar, li, j]) != 255 else 'fewer than 50 percent valid depth pixels',
                           cls_removed_heads=z['cls_removed'][ar, li].tolist(), patch_removed_heads=z['patch_removed'][ar, li, :, j].tolist(), all_atom_count=len(atoms_by_node[j]),
                           atoms=' '.join(f'a{int(a)}:{float(w):.4f}' for a, w in zip(z['atom_id'][ar, li, j], z['atom_w'][ar, li, j].astype(np.float32)) if a >= 0), **{f'mass_{n}': float(v) for n, v in zip(ROLES, z['atom_mass'][ar, li, j].astype(np.float32))})
                distance = rec['dist_m']; wi = word_index[(ar, L, j)]
                rec['word_reference_count'] = int(wz['reference_count'][wi]); rec['word_reference_underpowered'] = bool(wz['reference_underpowered'][wi])
                rec['distance_zone'] = None if distance is None else ('near' if distance < 24 else ('far' if distance > 37.5 else '30m_transition'))
                rec['distance_band_m'] = None if distance is None else [distance / BAND, distance * BAND]; rec['distance_band_interpretation'] = 'multiplicative sensitivity band, not a calibrated confidence interval'
                rec['depth_reliability_json'] = json.dumps(CP.decode_distance(distance if distance is not None else np.inf, int(z['node_tier'][ar, li, j]) + 1 if distance is not None else CP.TIER['no_depth'], bool(z['fov_known'][ar])))
                rec['ground_geometry_m'] = float(z['node_ground_geometry_m'][ar, li, j]); rec['ground_moge_m'] = float(z['node_ground_moge_m'][ar, li, j]); rec['ground_reason'] = '' if np.isfinite(rec['ground_geometry_m']) else 'no reliable ground cells or no rendered horizon'
                for fam in ('measured.templated', 'open.bare'):
                    ids = wz[f'{fam}/ids'][ar, li, j]; scv = wz[f'{fam}/score'][ar, li, j].astype(np.float32); pn = wz[f'{fam}/p_node'][ar, li, j].astype(np.float32); sv = wz[f'{fam}/share_vocab'][ar, li, j].astype(np.float32)
                    rec[f'terms_{fam}'] = ' '.join(f'{int(t)}:{s:.3f}:{p:.3f}:{q:.3f}' for t, s, p, q in zip(ids, scv, pn, sv) if t >= 0) if (ids >= 0).any() else None
                    rec[f'term_evidence_{fam}'] = json.dumps([dict(id=int(t), term=vocab[fam][int(t)], rank=rank + 1, score=float(s), node_null=float(p), term_null=float(q), family=fam, naming_status='association, not validated name') for rank, (t, s, p, q) in enumerate(zip(ids, scv, pn, sv)) if t >= 0])
                nodes.append(rec)
            b4, b8 = touches(slot); pp = z['pp'][ar, li].astype(np.float32); sd = z['pp_sd'][ar, li].astype(np.float32); dist = z['node_dist'][ar, li].astype(np.float32); tier = z['node_tier'][ar, li]; al = z['al_q'][ar, li].astype(np.float32) * z['al_s'][ar, li].astype(np.float32)[:, None]
            geo = {j: node_geometry(slot, 3, j) for j in range(8)}
            for a in range(8):
                for b in range(a + 1, 8):
                    ha, hb = heap_id(3, a), heap_id(3, b); ea = geo[a] is not None; eb = geo[b] is not None
                    rec = dict(global_index=gi, layer=L, node_a=ha, node_b=hb, both_exist=bool(ea and eb), reason='' if (ea and eb) else 'a part has no patches (early-stopped cut)')
                    if ea and eb:
                        ca = al[a]; cb = al[b]; sa = set(int(x) for x in z['atom_id'][ar, li, a] if x >= 0); sb = set(int(x) for x in z['atom_id'][ar, li, b] if x >= 0)
                        rec.update(attention_a_to_b=float(pp[a, b]), attention_a_to_b_head_sd=float(sd[a, b]), attention_b_to_a=float(pp[b, a]), attention_b_to_a_head_sd=float(sd[b, a]),
                                   touches=bool(b8[a, b]), shared_boundary_4c=int(b4[a, b]), contact_8c_only=bool(b8[a, b] and b4[a, b] == 0),
                                   semantic_cos=float(ca @ cb / max(np.linalg.norm(ca) * np.linalg.norm(cb), 1e-9)), shared_top_atoms=int(len(sa & sb)), shared_atoms=sorted(atoms_by_node[a] & atoms_by_node[b]),
                                   shared_terms_json=json.dumps({fam: sorted((set(map(int, wz[f'{fam}/ids'][ar, li, a])) & set(map(int, wz[f'{fam}/ids'][ar, li, b]))) - {-1}) for fam in vocab}),
                                   a_left_of_b=bool(geo[a]['centroid_col'] < geo[b]['centroid_col']), a_above_b_in_image=bool(geo[a]['centroid_row'] < geo[b]['centroid_row']), above_below_horizon=[int(z['node_horizon'][ar, li, a]), int(z['node_horizon'][ar, li, b])], horizon_reason='3 denotes no rendered horizon',
                                   dist_a_m=(None if np.isnan(dist[a]) else float(dist[a])), dist_b_m=(None if np.isnan(dist[b]) else float(dist[b])), tier_a=TIER_NAMES.get(int(tier[a]), 'no_depth'), tier_b=TIER_NAMES.get(int(tier[b]), 'no_depth'))
                        if not (np.isnan(dist[a]) or np.isnan(dist[b])) and tier[a] <= 1 and tier[b] <= 1:
                            lab = 'a_nearer' if dist[a] * BAND < dist[b] else ('b_nearer' if dist[b] * BAND < dist[a] else 'indeterminate'); rec.update(relative_depth=lab, depth_reason='')
                            boundary = boundary_evidence(slot, z['cell_depth'][ar], a, b, BAND); rec.update(boundary)
                            rec['occludes'] = ('a_occludes_b' if lab == 'a_nearer' else ('b_occludes_a' if lab == 'b_nearer' else 'undetermined')) if boundary['boundary_relation'] == 'occlusion_boundary' else ('none' if boundary['boundary_relation'] == 'touching' else None)
                            rec['front_behind'] = 'a_in_front_of_b' if lab == 'a_nearer' else ('b_in_front_of_a' if lab == 'b_nearer' else 'undetermined')
                            ga, gb = z['node_ground_geometry_m'][ar, li, [a, b]]
                            conflict = (np.isfinite(ga) and np.isfinite(gb) and ((lab == 'a_nearer' and gb * BAND < ga) or (lab == 'b_nearer' and ga * BAND < gb)))
                            if conflict and rec['occludes'] not in ('a_occludes_b', 'b_occludes_a'): rec['front_behind'] = 'undetermined'; rec['depth_reason'] = 'ground geometry contradicts depth order'
                        else: rec.update(relative_depth=None, depth_reason='no depth or order-only tier', occludes=None, front_behind=None)
                        rec.update(boundary_evidence(slot, z['cell_depth'][ar], a, b, BAND))
                        rec['occlusion_reason'] = rec.get('depth_reason') or rec['boundary_reason'] or ('depth sign unresolved' if rec.get('relative_depth') == 'indeterminate' else '')
                        rec['boundary_sensitivity_json'] = json.dumps({str(k): boundary_evidence(slot, z['cell_depth'][ar], a, b, k) for k in (1.25, 1.5, 2.)})
                    edges.append(rec)
            for middle in range(8):
                for a in range(8):
                    for b in range(a + 1, 8):
                        if middle in (a, b) or any(geo[j] is None for j in (a, b, middle)): continue
                        p = np.array([geo[middle]['centroid_col'], geo[middle]['centroid_row']]) / 32; u = np.array([geo[a]['centroid_col'], geo[a]['centroid_row']]) / 32; v = np.array([geo[b]['centroid_col'], geo[b]['centroid_row']]) / 32
                        den = float((v - u) @ (v - u)); t = float((p - u) @ (v - u) / den) if den else None
                        valid = all(tier[j] <= 1 and np.isfinite(dist[j]) for j in (a, b, middle))
                        between = bool(min(dist[a], dist[b]) * BAND < dist[middle] and dist[middle] * BAND < max(dist[a], dist[b])) if valid else None
                        relations.append(dict(global_index=gi, layer=L, node_middle=middle + 7, node_a=a + 7, node_b=b + 7, depth_between=between, depth_reason='' if valid else 'missing depth or order-only tier', image_segment_t=t, image_line_residual=float(np.linalg.norm(p - (u + t * (v - u)))) if t is not None else None, interpretation='centroid projection and depth order only; not certified 3D betweenness'))
        # firing area per image (atoms x 1) goes to the sparse store as a row of its own
        pa_index.append((gi, -1, -1)); fa = sparse.csr_matrix(firing_area[None, :]); pa_rows.append(fa); pa_ov.append(fa); pa_cnt.append(fa)
    S = pd.DataFrame(scenes); Nd = pd.DataFrame(nodes); Ed = pd.DataFrame(edges); Rl = pd.DataFrame(relations)
    from scene_graph_verify import FIELDS
    for name, df in (('scenes', S), ('nodes', Nd), ('edges', Ed), ('relations', Rl)):
        for field in FIELDS[name] - set(df.columns): df[field] = None
        tmp = out / f'{stem}.{name}.parquet.tmp'; df.to_parquet(tmp, index=False); os.replace(tmp, out / f'{stem}.{name}.parquet')
    act = sparse.vstack(pa_rows).tocsr() if pa_rows else sparse.csr_matrix((0, N_ATOMS)); ov = sparse.vstack(pa_ov).tocsr() if pa_ov else act; cnt = sparse.vstack(pa_cnt).tocsr() if pa_cnt else act
    idx = np.array(pa_index, dtype=np.int64).reshape(-1, 3)
    tmp = out / f'{stem}.part_atoms.tmp.npz'
    np.savez_compressed(tmp, format=np.array(ATOMS_FORMAT), index=idx, act_data=act.data.astype(np.float32), act_indices=act.indices.astype(np.int32), act_indptr=act.indptr.astype(np.int64), ov_data=ov.data.astype(np.float32), ov_indices=ov.indices.astype(np.int32), ov_indptr=ov.indptr.astype(np.int64), cnt_data=cnt.data.astype(np.float32), cnt_indices=cnt.indices.astype(np.int32), cnt_indptr=cnt.indptr.astype(np.int64), n_atoms=N_ATOMS)
    os.replace(tmp, out / f'{stem}.part_atoms.npz')
    save_json(rec_p, dict(complete=True, stem=stem, scenes=int(len(S)), scenes_ok=int((S.status == 'ok').sum()), nodes=int(len(Nd)), nodes_existing=int(Nd.exists.sum()) if len(Nd) else 0, edges=int(len(Ed)), relations=int(len(Rl)), atoms_format=ATOMS_FORMAT, part_atom_rows=int(idx.shape[0]), part_atom_nnz=int(act.nnz), words_joined=True, version=VERSION, seconds=time.time() - t0, written=time.strftime('%Y-%m-%dT%H:%M:%S')))
    receipt = json.loads(rec_p.read_text()); receipt.update(schema=SCHEMA, dependencies=dependencies, **{k: sha_file(p) for k, p in outputs.items()}); save_json(rec_p, receipt)
    return 'ok'


def load_part_atoms(path):
    z = np.load(path); idx = z['index']
    mk = lambda p: sparse.csr_matrix((z[p + '_data'].astype(np.float64), z[p + '_indices'], z[p + '_indptr']), shape=(len(idx), int(z['n_atoms'])))
    return idx, mk('act'), mk('ov'), mk('cnt')


def certify(root, n_images=None):
    """Against a generation assembled by scene_graph_assemble.py (exploded atoms table): rebuild with this assembler into a
    scratch directory and compare nodes / edges / relations exactly and every (node, atom) activation, overlap area,
    firing area and support-cell count of the exploded table against the sparse matrices."""
    import tempfile, shutil
    root = Path(root); stems = sorted(p.name.removesuffix('.receipt.json') for p in (root / 'graphs').glob('*.receipt.json'))
    rule = json.loads((root / 'scope.json').read_text())['rule'] if (root / 'scope.json').exists() else 'U4E8'
    worst = dict(activation=0.0, overlap=0.0, firing=0.0, cells=0, tables={}); n_pairs = 0; n_img = 0; t0 = time.time()
    with tempfile.TemporaryDirectory(prefix='sg_fast_certify_') as tmp:
        tmp = Path(tmp)
        for d in ('store', 'words'): (tmp / d).symlink_to((root / d).resolve(), target_is_directory=True)
        (tmp / 'scope.json').write_text((root / 'scope.json').read_text()) if (root / 'scope.json').exists() else None
        for s in stems:
            assemble_shard(s, tmp, rule, log=lambda *a: None)
            for name in ('nodes', 'edges', 'relations'):
                a = pd.read_parquet(root / 'graphs' / f'{s}.{name}.parquet'); b = pd.read_parquet(tmp / 'graphs' / f'{s}.{name}.parquet')
                key = {'nodes': ['global_index', 'layer', 'heap_id'], 'edges': ['global_index', 'layer', 'node_a', 'node_b'], 'relations': ['global_index', 'layer', 'node_middle', 'node_a', 'node_b']}[name]
                a = a.sort_values(key).reset_index(drop=True); b = b.sort_values(key).reset_index(drop=True); cols = [c for c in a.columns if c in b.columns and c not in ('store_ref',)]
                for c in cols:
                    x = a[c]; y = b[c]
                    if x.dtype.kind in 'fc' and y.dtype.kind in 'fc': d = float(np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float)))) if len(x) else 0.0; d = 0.0 if np.isnan(d) else d
                    else: d = float(np.mean([str(u) != str(v) for u, v in zip(x, y)])) if len(x) else 0.0
                    worst['tables'][f'{name}.{c}'] = max(worst['tables'].get(f'{name}.{c}', 0.0), d)
            ex = pd.read_parquet(root / 'graphs' / f'{s}.atoms.parquet'); idx, act, ov, cnt = load_part_atoms(tmp / 'graphs' / f'{s}.part_atoms.npz')
            rowpos = {tuple(k): i for i, k in enumerate(map(tuple, idx))}
            fa_rows = {gi: rowpos[(gi, -1, -1)] for gi in set(ex.global_index)}
            for r in ex.itertuples():
                i = rowpos[(r.global_index, r.layer, r.heap_id)]; a = r.atom
                worst['activation'] = max(worst['activation'], abs(act[i, a] - r.activation)); worst['overlap'] = max(worst['overlap'], abs(ov[i, a] - r.overlap_area_px))
                worst['firing'] = max(worst['firing'], abs(act[fa_rows[r.global_index], a] - r.firing_area_px)); worst['cells'] = max(worst['cells'], abs(int(round(cnt[i, a])) - len(r.support_cells))); n_pairs += 1
            n_img += int((pd.read_parquet(root / 'graphs' / f'{s}.scenes.parquet').status == 'ok').sum())
            if n_images and n_img >= n_images: break
    table_worst = max(worst['tables'].values()) if worst['tables'] else 0.0
    rec = dict(complete=True, images=n_img, node_atom_pairs=n_pairs, max_abs_diff=dict(activation=worst['activation'], overlap_area_px=worst['overlap'], firing_area_px=worst['firing'], support_cell_count=worst['cells'], tables=table_worst), tables_by_column={k: v for k, v in worst['tables'].items() if v > 0}, passed=bool(worst['activation'] < 1e-6 and worst['overlap'] < 1e-3 and worst['firing'] < 1e-3 and worst['cells'] == 0 and table_worst < 1e-9), reference_root=str(root), version=VERSION, script_sha256=sha_file(__file__), seconds=time.time() - t0, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    save_json(CAMP / 'assemble_fast_certification.json', rec); print(json.dumps({k: rec[k] for k in ('passed', 'images', 'node_atom_pairs', 'max_abs_diff', 'seconds')}), flush=True); return rec['passed']


def _worker(args):
    stem, root, rule = args
    try: return stem, assemble_shard(stem, root, rule, log=lambda *a: None)
    except Exception as e: return stem, f'FAILED {type(e).__name__}: {str(e)[:160]}'


def assemble(root, rule, shard_range, workers, log=print, min_rows=None, max_rows=None):
    """min_rows / max_rows select shards by their store row count: peak worker memory is about 4.7 MB per row (988 rows: 4.7 GB;
    the 14,732-row panorama shard needs about 65 GB), so large shards must run with few workers (2026-09-30 oom-kill)."""
    from scene_graph_words import shard_files
    files = shard_files(root); stems = sorted(files); a, b = [int(v) for v in shard_range.split(':')]; todo = stems[a:b]
    if min_rows is not None or max_rows is not None:
        rows = {s: json.loads((Path(files[s][0]) / 'store' / f'{s}.receipt.json').read_text())['ok'] for s in todo}
        todo = [s for s in todo if (min_rows is None or rows[s] >= min_rows) and (max_rows is None or rows[s] < max_rows)]
        log(f'{len(todo)} shards selected by row count [{min_rows}, {max_rows}) holding {sum(rows[s] for s in todo)} rows')
    if workers <= 1:
        for s in todo: log(f'assemble {s}: {assemble_shard(s, files[s][0], rule, log)}')
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for s, r in ex.map(_worker, [(s, str(files[s][0]), rule) for s in todo]): log(f'assemble {s}: {r}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['certify', 'assemble']); ap.add_argument('--root', required=True); ap.add_argument('--rule', default='U8E8'); ap.add_argument('--min-rows', type=int, default=None); ap.add_argument('--max-rows', type=int, default=None); ap.add_argument('--shard-range', default='0:1000000'); ap.add_argument('--workers', type=int, default=1); ap.add_argument('--images', type=int, default=None); a = ap.parse_args()
    if a.mode == 'certify': sys.exit(0 if certify(a.root, a.images) else 1)
    assemble(a.root, a.rule, a.shard_range, a.workers, min_rows=a.min_rows, max_rows=a.max_rows)
