#!/usr/bin/env python3
"""Fail-closed measurement/schema/dependency/coverage gate.

Smoke requires scope.json fixed BEFORE extraction. A smoke pass never means corpus
completion. Skipping checksums is diagnostic only and cannot certify success.
"""
import argparse,itertools,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scene_graph_contract import SCHEMA,LAYERS,FAMILIES,sha_file,code_hashes,require_current,cells_of,boundary_evidence,digest
ROOT=Path('/home/jubooz/landscape_signatures')
CAMP=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign'
STORE_SHAPES={
 'labels':(4,1089),'cnt':(4,8),'al_q':(4,8,1024),'raw_q':(4,8,1024),
 'al_s':(4,8),'raw_s':(4,8),'cls_part':(4,16,8),'pp':(4,8,8),'pp_sd':(4,8,8),
 'nonE_share':(4,8),'boundary_share':(4,8),'support':(137,),
 'cls_removed':(4,16,2),'patch_removed':(4,16,8,2),
 'cell_depth':(33,33),'cell_valid':(33,33),'cell_normals':(33,33,3),
 'node_dist':(4,8),'node_logdepth_mad':(4,8),'node_logdepth_iqr':(4,8),
 'node_tier':(4,8),'node_valid_share':(4,8),'node_normal_valid_share':(4,8),
 'node_orientation':(4,8),'node_orientation_shares':(4,8,4),'node_horizon':(4,8),
 'node_ground_geometry_m':(4,8),'node_ground_moge_m':(4,8),
 'fov_known':(),'fov_x_out':(),'row_ok':(),'global_index':()}
FIELDS={
 'scenes':set('global_index image_uid status reason lv95_easting lv95_northing stl_type capture_date camera_make camera_model fov_variant context_missing_json camera_json pixel_sha256 atom_codes_sha256 schema provenance_json'.split()),
 'nodes':set('global_index layer heap_id exists reason_missing pieces_8c largest_piece_share_8c valid_depth_share normal_valid_share surface_orientation orientation_shares orientation_frame reason_orientation above_below_horizon reason_horizon depth_reason dist_m dist_tier logdepth_mad logdepth_iqr cls_removed_heads patch_removed_heads all_atom_count distance_zone distance_band_m depth_reliability_json'.split())|{f'term_evidence_{f}' for f in FAMILIES},
 'edges':set('global_index layer node_a node_b both_exist reason attention_a_to_b attention_b_to_a attention_a_to_b_head_sd attention_b_to_a_head_sd shared_atoms shared_terms_json boundary_valid_pairs boundary_jump_pairs boundary_relation boundary_reason relative_depth depth_reason occludes occlusion_reason front_behind boundary_sensitivity_json'.split()),
 'atoms':set('global_index layer heap_id atom activation firing_area_px overlap_area_px support_cells cell_activations cell_overlap_px corrected_role historical_tier L_count K_count badges tunnel_evidence'.split()),
 'relations':set('global_index layer node_middle node_a node_b depth_between depth_reason image_segment_t image_line_residual interpretation'.split())}
FIELDS['nodes'].update(('word_reference_count','word_reference_underpowered','ground_geometry_m','ground_moge_m','ground_reason'))
FIELDS['scenes'].add('mass_total')

def validate_shard(z,sc,tables,words):
    from scene_graph_pass import overlap_matrix,AtomArchive,full_atom_join
    W,area=overlap_matrix();n=len(sc)
    archive=AtomArchive() if (sc.status=='ok').any() else None
    for key,shape in STORE_SHAPES.items():
        if key not in z or z[key].shape!=(n,*shape):raise ValueError(f'missing/wrong-shaped store field {key}')
    if not np.array_equal(z['global_index'],sc.global_index):raise ValueError('store/sidecar identity mismatch')
    if not np.array_equal(z['row_ok'],sc.status=='ok'):raise ValueError('row status mismatch')
    for name,fields in FIELDS.items():
        missing=fields-set(tables[name].columns)
        if missing:raise ValueError(f'{name} missing required fields {sorted(missing)}')
    scenes=tables['scenes'];nodes=tables['nodes'];edges=tables['edges'];atoms=tables['atoms'];relations=tables['relations']
    if scenes.global_index.duplicated().any() or set(scenes.global_index)!=set(sc.global_index):raise ValueError('scene coverage/duplicates')
    aligned=scenes.set_index('global_index').loc[sc.global_index]
    if not np.array_equal(aligned.image_uid,sc.image_uid) or not np.array_equal(aligned.status,sc.status):raise ValueError('scene identity/status mismatch')
    if not np.array_equal(words['global_index'],z['global_index']):raise ValueError('word identity mismatch')
    for fam in FAMILIES:
        for key in ('ids','score','p_node','share_vocab'):
            if fam+'/'+key not in words or words[fam+'/'+key].shape[:3]!=(n,4,8):raise ValueError(f'missing word field {fam}/{key}')
    for i,r in sc.iterrows():
        gi=int(r.global_index)
        if r.status!='ok':
            if r.status!='undecodable' or not str(r.reason).strip():raise ValueError(f'{gi}: unresolved failure {r.status}')
            if (nodes.global_index==gi).any():raise ValueError('failed row has nodes')
            continue
        cells=archive.cells(gi)
        if digest({str(c):[ids.tolist(),v.tolist()] for c,(ids,v) in cells.items()})!=r.atom_codes_sha256:raise ValueError('atom input hash changed')
        expected=W[:,cells_of(r.E_bits_hex)].sum(1)>=.5
        if not np.array_equal(np.unpackbits(z['support'][i])[:1089].astype(bool),expected):raise ValueError('mask support differs from ledger integer bits')
        if not np.isfinite(r.stream_identity_cos) or r.stream_identity_cos<.995:raise ValueError('missing/failing stream identity')
        camera=json.loads(r.camera_json)
        for key in ('gravity_source','gravity_source_code','gravity_up','gravity_reason','moge_horizon','up_qualifying_pixels','intrinsics','fov_src'):
            if key not in camera:raise ValueError(f'missing camera field {key}')
        if camera['gravity_source_code']==0 and not camera['gravity_reason']:raise ValueError('unexplained gravity null')
        for field in ('pixel_sha256','atom_codes_sha256'):
            if len(str(r[field]))!=64:raise ValueError(f'missing {field}')
        for li,L in enumerate(LAYERS):
            nd=nodes[(nodes.global_index==gi)&(nodes.layer==L)];ed=edges[(edges.global_index==gi)&(edges.layer==L)]
            if len(nd)!=8 or set(nd.heap_id)!=set(range(7,15)):raise ValueError('node coverage must be eight unique slots')
            if len(ed)!=28 or set(zip(ed.node_a,ed.node_b))!=set(itertools.combinations(range(7,15),2)):raise ValueError('pair coverage must be 28 unique pairs')
            slot=z['labels'][i,li]
            present=z['cnt'][i,li]>0
            for key in ('al_q','raw_q'):
                if (np.linalg.norm(z[key][i,li,present].astype(float),axis=-1)==0).any():raise ValueError('missing node embedding')
            for key in ('al_s','raw_s'):
                values=z[key][i,li,present]
                if not np.isfinite(values).all() or (values<=0).any():raise ValueError('invalid vector quantization scales')
            for key in ('pp','pp_sd','cls_part','nonE_share','cls_removed','patch_removed'):
                if not np.isfinite(z[key][i,li]).all():raise ValueError(f'missing attention measurement {key}')
            mass=z['pp'][i,li].astype(float).sum(-1)+z['nonE_share'][i,li].astype(float)
            if not np.allclose(mass[present],1,atol=.002):raise ValueError('attention/support conservation')
            expected_atoms=full_atom_join(cells,[np.flatnonzero(slot==j) for j in range(8)],W,area,archive)
            expected_atoms={(a['slot'],a['atom']):a for a in expected_atoms}
            if not np.array_equal(slot!=255,expected) or not np.isin(slot,[*range(8),255]).all():raise ValueError('label/support mismatch')
            for j in range(8):
                node=nd[nd.heap_id==j+7].iloc[0];count=int((slot==j).sum())
                if bool(node.exists)!=(count>0) or int(z['cnt'][i,li,j])!=count:raise ValueError('node existence/count mismatch')
                if not count:
                    if not node.reason_missing:raise ValueError('missing node without reason')
                    continue
                v=float(z['node_valid_share'][i,li,j]);dist=float(z['node_dist'][i,li,j]);tier=int(z['node_tier'][i,li,j])
                if not 0<=v<=1 or np.isfinite(dist)!=(v>=.5) or (tier==255)!=(v<.5):raise ValueError('depth validity violated')
                if (pd.isna(node.dist_m) != (not np.isfinite(dist))) or (np.isfinite(dist) and not np.isclose(node.dist_m,dist)):raise ValueError('graph/store depth mismatch')
                if v>=.5 and (not np.isfinite(z['node_logdepth_mad'][i,li,j]) or not np.isfinite(z['node_logdepth_iqr'][i,li,j])):raise ValueError('missing depth dispersion')
                if node.word_reference_count<=0 or pd.isna(node.word_reference_underpowered):raise ValueError('missing word-reference reliability')
                if (v<.5 and not node.depth_reason) or (pd.isna(node.surface_orientation) and not node.reason_orientation) or (pd.isna(node.above_below_horizon) and not node.reason_horizon):raise ValueError('unexplained missing node measurement')
                at=atoms[(atoms.global_index==gi)&(atoms.layer==L)&(atoms.heap_id==j+7)]
                if at.atom.duplicated().any() or len(at)!=node.all_atom_count:raise ValueError('atom association count/duplicates')
                if set(at.atom)!={a for (s,a) in expected_atoms if s==j}:raise ValueError('missing firing-atom associations')
                for atom in at.itertuples():
                    if not len(atom.support_cells) or len(atom.support_cells)!=len(atom.cell_activations) or len(atom.support_cells)!=len(atom.cell_overlap_px):raise ValueError('missing atom support/activation evidence')
                    if not np.isclose(np.dot(atom.cell_activations,atom.cell_overlap_px)/atom.firing_area_px,atom.activation):raise ValueError('atom area-weighted activation mismatch')
                    truth=expected_atoms[(j,atom.atom)]
                    if list(atom.support_cells)!=truth['support_cells'] or not np.allclose(atom.cell_overlap_px,truth['cell_overlap_px']) or not np.allclose(atom.cell_activations,truth['cell_activations']):raise ValueError('atom support differs from full archive join')
                for fam in FAMILIES:
                    ids=words[fam+'/ids'][i,li,j];evidence=json.loads(node[f'term_evidence_{fam}'])
                    if not len(evidence) or len(evidence)!=int((ids>=0).sum()) or any(not x.get('term') for x in evidence):raise ValueError('missing verbatim terms')
                    for key in ('score','p_node','share_vocab'):
                        vals=words[fam+'/'+key][i,li,j][ids>=0]
                        if not np.isfinite(vals).all() or (key!='score' and ((vals<0)|(vals>1)).any()):raise ValueError('invalid word score/null')
            for e in ed.itertuples():
                if not e.both_exist:continue
                measured=boundary_evidence(slot,z['cell_depth'][i],int(e.node_a)-7,int(e.node_b)-7)
                if e.boundary_valid_pairs!=measured['boundary_valid_pairs'] or e.boundary_jump_pairs!=measured['boundary_jump_pairs']:raise ValueError('boundary measurement mismatch')
                if e.occludes in ('a_occludes_b','b_occludes_a') and measured['boundary_relation']!='occlusion_boundary':raise ValueError('unsupported occlusion')
            nr=int(nd.exists.sum());rel=relations[(relations.global_index==gi)&(relations.layer==L)]
            if len(rel)!=nr*(nr-1)*(nr-2)//2:raise ValueError('ternary relation coverage')
    ok_ids=set(sc.loc[sc.status=='ok','global_index'])
    for table in (nodes,edges,atoms,relations):
        if not set(table.global_index).issubset(ok_ids):raise ValueError('graph records for absent/failed scene')
    if sc.loc[sc.status=='ok','stream_identity_cos'].median()<.999:raise ValueError('stream identity median below .999')

def verify(root,rule,check_shas=True,scope='production',ledger=None):
    start=time.time();roots=[Path(r) for r in str(root).split(',') if r];dest=roots[0];bad=[];seen=[];where={}
    dest.mkdir(parents=True,exist_ok=True)
    # Invalidate any previous success before a read can fail or the process crash.
    pending=dest/'verify_complete.json.tmp';pending.write_text(json.dumps(dict(complete=False,production_complete=False,schema=SCHEMA,scope=scope,reason='verification started; not complete')));pending.replace(dest/'verify_complete.json')
    led=ledger if ledger is not None else pd.read_parquet(CAMP/f'ledger_{rule}.parquet',filters=[('eligible','==',True)])
    full_n=len(led)
    if scope in ('smoke','gallery'):
        spec=json.loads((dest/'scope.json').read_text())
        if spec.get('kind')!=scope or spec.get('rule')!=rule:raise ValueError('invalid explicit analysis scope')
        ids=spec['global_indices']
        if len(ids)!=len(set(ids)) or not ids or not set(ids).issubset(set(led.global_index)):raise ValueError('invalid smoke population')
        led=led[led.global_index.isin(ids)]
    for rt in roots:
        for p in (rt/'store').glob('*.receipt.json'):
            stem=p.name.removesuffix('.receipt.json')
            if stem in where:bad.append(f'duplicate shard {stem}')
            where[stem]=rt
    refp=dest/'reference/reference_complete.json'
    try:
        ref=json.loads(refp.read_text());require_current(ref)
        if ref['dependencies']['code']!=code_hashes():raise ValueError('stale reference code')
        if set(ref['dependencies']['stores'])!=set(where):raise ValueError('reference shard coverage differs')
        for name,sha in ref['checkpoint_shas'].items():
            if check_shas and sha_file(refp.parent/name)!=sha:raise ValueError('reference checksum mismatch')
    except Exception as exc:bad.append('reference: '+str(exc));ref=None
    for stem,rt in sorted(where.items()):
        try:
            store=rt/'store';rec=json.loads((store/f'{stem}.receipt.json').read_text());require_current(rec)
            if rec['dependencies']['code']!=code_hashes():raise ValueError('stale extraction code')
            if not rec['dependencies']['models']['dinotxt'].get('head_sha256') or not rec['dependencies']['models']['dinotxt'].get('backbone_sha256') or not rec['dependencies']['models']['moge'].get('ckpt_sha256'):raise ValueError('missing model hashes')
            for name,sha in rec['dependencies']['atom_inputs'].items():
                if check_shas and sha_file(name)!=sha:raise ValueError('changed atom/mask provenance')
            sc=pd.read_parquet(store/f'{stem}.sidecar.parquet');seen.append(sc[['global_index','image_uid','status']])
            if 'E_bits_hex' in led:
                frozen=led[led.global_index.isin(sc.global_index)].sort_values('row_index_in_file').reset_index(drop=True)
                if digest(frozen.to_dict('records'))!=rec['dependencies']['ledger_rows']:raise ValueError('ledger input fingerprint changed')
            for key,path in (('npz_sha256',store/f'{stem}.npz'),('sidecar_sha256',store/f'{stem}.sidecar.parquet')):
                if check_shas and sha_file(path)!=rec[key]:raise ValueError(f'{key} mismatch')
            if ref and ref['dependencies']['stores'].get(stem)!=rec['npz_sha256']:raise ValueError('reference/store dependency mismatch')
            wr=json.loads((rt/'words'/f'{stem}.receipt.json').read_text());gr=json.loads((rt/'graphs'/f'{stem}.receipt.json').read_text())
            for receipt in (wr,gr):
                require_current(receipt)
                if receipt['dependencies']['code']!=code_hashes() or receipt['dependencies']['store_sha256']!=rec['npz_sha256']:raise ValueError('stale words/graph dependency')
            if wr['dependencies']['reference_sha256']!=sha_file(refp):raise ValueError('stale word reference')
            if check_shas and sha_file(rt/'words'/f'{stem}.npz')!=wr['npz_sha256']:raise ValueError('word checksum mismatch')
            if gr['dependencies']['words_sha256']!=wr['npz_sha256']:raise ValueError('stale graph words')
            tables={}
            for name in FIELDS:
                path=rt/'graphs'/f'{stem}.{name}.parquet'
                if check_shas and sha_file(path)!=gr[name+'_sha256']:raise ValueError(f'{name} checksum mismatch')
                tables[name]=pd.read_parquet(path)
            with np.load(store/f'{stem}.npz') as z,np.load(rt/'words'/f'{stem}.npz',allow_pickle=True) as words:validate_shard(z,sc,tables,words)
        except Exception as exc:bad.append(f'{stem}: {type(exc).__name__}: {exc}')
    seen=pd.concat(seen,ignore_index=True) if seen else pd.DataFrame(columns=['global_index','image_uid','status'])
    dup=int(seen.global_index.duplicated().sum());expected=set(led.global_index);actual=set(seen.global_index)
    match=led[['global_index','image_uid']].merge(seen,on='global_index',suffixes=('','_actual'))
    uid=int((match.image_uid!=match.image_uid_actual).sum());missing=len(expected-actual);extra=len(actual-expected)
    if not check_shas:bad.append('checksums disabled: diagnostic only, cannot certify')
    ok=bool(len(expected)>0 and not bad and not dup and not uid and not missing and not extra)
    rep=dict(complete=ok,schema=SCHEMA,scope=scope,production_complete=ok and scope=='production',all_rows_covered=not missing and not extra,corpus_rows_eligible=full_n,rows_expected=len(expected),rows_covered=len(actual&expected),rows_missing_from_store=missing,rows_not_in_scope=extra,duplicates=dup,uid_mismatches=uid,status_counts=seen.status.value_counts().to_dict(),bad=bad,code=code_hashes(),seconds=time.time()-start)
    dest.mkdir(parents=True,exist_ok=True);tmp=dest/'verify_complete.json.tmp';tmp.write_text(json.dumps(rep,indent=2));tmp.replace(dest/'verify_complete.json')
    print(json.dumps(rep),flush=True);return ok

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default=str(CAMP));ap.add_argument('--rule',default='U4E8');ap.add_argument('--scope',choices=['production','smoke','gallery'],default='production');ap.add_argument('--no-shas',action='store_true');a=ap.parse_args()
    sys.exit(0 if verify(a.root,a.rule,not a.no_shas,a.scope) else 1)
