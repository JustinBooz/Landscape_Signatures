#!/usr/bin/env python3
"""Independent identity, arithmetic and artifact checks for the review handoff."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
REL=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
CACHE=Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')
INPUT_CACHE=Path('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/READY.json')
staged_inputs=None
def input_path(source):
    global staged_inputs
    if staged_inputs is None:
        staged_inputs=json.loads(INPUT_CACHE.read_text()) if INPUT_CACHE.exists() else {}
        if staged_inputs:
            assert staged_inputs['model']==json.loads((REL/'release/freeze.json').read_text())['primary']
            assert digest(staged_inputs['manifest'])==staged_inputs['manifest_sha256']
    entry=staged_inputs.get('files',{}).get(str(Path(source).absolute()))
    if entry is None:return source
    source_stat=Path(source).stat();expected=entry['source_identity']
    assert source_stat.st_size==expected['size'] and source_stat.st_mtime_ns==expected['mtime_ns']
    destination=Path(entry['destination']);st=destination.stat()
    assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['destination_mtime_ns']
    assert digest(destination)==entry['sha256']
    return destination
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def main():
    scores=json.loads((REL/'release/scores.json').read_text());freeze=json.loads((REL/'release/freeze.json').read_text())
    full=pd.read_parquet(OUT/'all_capture_coverage.parquet');reference=pq.read_table(input_path(REL/'release/places/capture_locations.parquet'),columns=['capture_id','capture_e','capture_n']).to_pandas().sort_values('capture_id');ref=reference.capture_id.to_numpy()
    assert len(full)==scores['captures'] and full.capture_id.is_unique and np.isfinite(full.distance_to_prototype).all()
    assert np.array_equal(np.sort(full.capture_id.to_numpy()),np.sort(ref))
    ledger=pd.read_parquet(OUT/'candidate_model_support.parquet');assert len(ledger)==9945391 and ledger.capture_id.is_unique
    assert np.array_equal(np.sort(ledger.loc[ledger.frozen_model_supported,'capture_id']),np.sort(ref))
    position=ledger[ledger.frozen_model_supported].sort_values('capture_id');coordinate_error=float(np.max(np.abs(position[['capture_e','capture_n']].to_numpy()-reference[['capture_e','capture_n']].to_numpy())));assert coordinate_error<1e-7
    opts=pd.read_parquet(OUT/'review_options.parquet');ids=np.unique(opts.capture_id);assert np.isin(ids,ref).all()
    state=json.loads((OUT/'coverage/state.json').read_text());centres=np.load(OUT/'coverage'/state['centres']);assert centres.shape==(12,2112)
    history=np.array([x['mean_nearest_distance'] for x in state['history']]);assert np.all(np.diff(history)<=1e-10)
    counts=full.coverage_group.value_counts().sort_index().to_numpy();receipt=json.loads((OUT/'coverage/OPTIONS.json').read_text());assert np.array_equal(counts,receipt['group_counts'])
    assert abs(full.distance_to_prototype.astype(np.float64).mean()-receipt['mean_nearest_prototype_distance'])<1e-7
    # Stratified numerical check against an independent Euclidean implementation,
    # plus all nominated identities, using the unchanged native arrays.
    checked=0;f=full.set_index('capture_id');vectors={}
    for part in scores['capture_shards']:
        with np.load(input_path(part)) as z:cid=z['capture_id'];mean=Path(str(z['mean_path']))
        x=np.load(CACHE/mean.name,mmap_mode='r');take=np.unique(np.r_[np.linspace(0,len(cid)-1,8,dtype=int),np.flatnonzero(np.isin(cid,ids))])
        dd=cdist(np.asarray(x[take],np.float64),centres);group=dd.argmin(1);nearest=dd.min(1)
        assert np.array_equal(group,f.loc[cid[take]].coverage_group.to_numpy());assert np.allclose(nearest,f.loc[cid[take]].distance_to_prototype,rtol=1e-6,atol=1e-7);checked+=len(take)
        for a in np.flatnonzero(np.isin(cid,ids)):vectors[int(cid[a])]=np.array(x[a])
    saved=np.load(OUT/'option_model_coordinates.npz');assert set(map(int,saved['capture_id']))==set(map(int,ids))
    for cid,z in zip(saved['capture_id'],saved['scores']):assert np.array_equal(z,vectors[int(cid)])
    for radius in [512,1024,2048]:
        meta=pd.read_parquet(OUT/f'option_metadata_r{radius}.parquet');assert meta.capture_id.is_unique and np.array_equal(np.sort(meta.capture_id),ids)
        for p in sorted((OUT/f'metadata_r{radius}').glob('part-*.parquet')):
            block=int(p.stem.split('-')[-1]);wanted=ids[ids//50000==block]
            if not len(wanted):continue
            source=pq.read_table(p,filters=[('capture_id','in',wanted)]).to_pandas().sort_values('capture_id').reset_index(drop=True)
            selected=meta[meta.capture_id.isin(wanted)].sort_values('capture_id').reset_index(drop=True)
            pd.testing.assert_frame_equal(source,selected)
    web=OUT/'review';data=json.loads((web/'data.json').read_text());build=json.loads((web/'BUILD.json').read_text());assert data['single_complete'] and data['temporal_complete'] and data['model']==freeze['primary']
    assert set(r['id'] for r in data['single'])==set(map(str,ids));assert len(data['temporal'])==json.loads((OUT/'temporal_places/MENU_EXPANDED.json').read_text())['temporal_locations']
    for name,expected in build['files'].items():assert digest(web/name)==expected
    assert digest(web/'data.json')==build['data_sha256']
    pics=json.loads((OUT/'single_photo_receipt.json').read_text());frame=pq.read_table(OUT/'option_frames.parquet').to_pandas();assert set(frame.global_index)==set(r['global_index'] for r in pics['images'])
    identity=frame.set_index('global_index')
    for r in pics['images']:
        row=identity.loc[r['global_index']];assert r['image_uid']==row.image_uid and r['member']==f'{row.sample_key}.{row.image_type}.jpg'
        path=web/'images'/f"{r['global_index']}.png";assert digest(path)==r['png_sha256']
        with Image.open(path) as im:
            assert im.size==(518,518);assert hashlib.sha256(np.asarray(im.convert('RGB')).transpose(2,0,1).tobytes()).hexdigest()==r['pixel_sha256']
    diag=json.loads((OUT/'option_view_diagnostics.json').read_text());vs=np.load(OUT/'option_view_coordinates.npz');assert vs['scores'].shape==(len(diag),2112) and np.isfinite(vs['scores']).all()
    assert set(map(str,vs['global_index']))==set(diag)
    # Compare every displayed scored view with its original frozen source row.
    vi={int(g):i for i,g in enumerate(vs['global_index'])};fr=frame.set_index('global_index');sources={}
    for gid,d in diag.items():sources.setdefault(d['source_score_file']['path'],[]).append(int(gid))
    for path,gids in sources.items():
        with np.load(input_path(path)) as original:
            positions={int(g):i for i,g in enumerate(original['global_index'])}
            for gid in gids:
                at=positions[gid];value=original['scores'][at].astype(np.float32)
                assert np.array_equal(value,vs['scores'][vi[gid]])
                assert int(original['capture_id'][at])==int(fr.at[gid,'capture_id'])
                assert int(original['support_bits'][at])==int(fr.at[gid,'usable_bits'])
                assert int(original['observed_cells'][at])==int(fr.at[gid,'n_usable'])
                cid=int(fr.at[gid,'capture_id']);group=int(opts[opts.capture_id==cid].coverage_group.iloc[0])-1
                assert abs(np.linalg.norm(value.astype(np.float64)-centres[group])-diag[str(gid)]['distance_to_capture_group_prototype'])<1e-10
    for row in data['single']:
        for view in row['views']:assert view['scored']==(view['id'] in diag)
        local=row['profile']['local'];assert local['512']['other_captures']<=local['1024']['other_captures']<=local['2048']['other_captures']
        assert all(v['rms_distance_from_local_mean'] is None or v['rms_distance_from_local_mean']>=0 for v in local.values())
    temporal=json.loads((OUT/'temporal_places/INDEPENDENT_REVIEW_VERIFICATION.json').read_text());assert temporal['passed'] and temporal['unique_review_locations']==len(data['temporal']);assert temporal['all_pairs_at_review_locations']==sum(len(r['pairs']) for r in data['temporal'])
    for row in data['temporal']:
        for ep in [row['before']]+[p['after'] for p in row['pairs']]:
            pano=ep['panorama'];assert digest(web/pano['image'])==pano['source_sha256'] and pano['north_centered'] and pano['level_corrected']
    result=dict(passed=True,model=freeze['primary'],all_canonical_captures=len(ledger),supported_captures=len(full),unscored_captures=int((~ledger.frozen_model_supported).sum()),axes=2112,maximum_canonical_to_model_coordinate_error_m=coordinate_error,numerically_crosschecked_profiles=checked,single_review_locations=len(data['single']),single_canonical_photos=len(pics['images']),single_scored_photos=len(diag),temporal_review_locations=len(data['temporal']),temporal_pair_alternatives=sum(len(r['pairs']) for r in data['temporal']),selected_metadata_full_value_checks=True,source_pixels_and_model_identities_verified=True,browser_validation='DOM-free budget/filter/export checks; interactive local-browser preview was blocked',final_design_certified=False,code_sha256=digest(__file__))
    (OUT/'REVIEW_VERIFIED.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
