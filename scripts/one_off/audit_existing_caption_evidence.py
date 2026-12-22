#!/usr/bin/env python
"""Publish existing full-scene caption evidence; no new captions, fit or labels."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

REPO=Path(__file__).resolve().parents[2];GP=REPO/'graph_pipeline'
BASE=GP/'outputs_v2_7b/landscape_content_separation_20260923'
OUT=BASE/'caption_evidence';OLD=GP/'outputs_v2_vitl/regional_atoms'
STORE=REPO/'v2_data/caption_campaign';POOL=GP/'outputs_v2_7b/stl_visual_features_20260923'
ATOMS=[1314,2615,2985,3077,2148,3496,13760,31096];FAMILIES=['gemma4','molmo2']

def identity(path):
    path=Path(path);before=path.stat();h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return dict(path=str(path),bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=h.hexdigest())

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write_json(path,x):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n');tmp.replace(path)

def raw_records(family,wanted):
    path=STORE/'captions'/f'arm-empty_{family}.jsonl';before=path.stat();h=hashlib.sha256()
    found={};occurrences=Counter();headers=[];footers=[]
    with path.open('rb') as f:
        for line_number,line in enumerate(f,1):
            h.update(line);record=json.loads(line)
            if record.get('type')=='header':headers.append(record)
            elif record.get('type')=='footer':footers.append(record)
            elif record.get('type')=='caption':
                uid=record['image_uid'];occurrences[uid]+=1
                if uid in wanted:
                    assert record.get('model')==family and record.get('user_text')=='', 'Unexpected model or nonempty prompt'
                    found[uid]=dict(source_line=line_number,record=record)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    ident=dict(path=str(path),bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=h.hexdigest())
    marker=path.with_suffix('.DONE.json');done=json.loads(marker.read_text())
    assert done['model']==family and done['n_captions']==len(occurrences)==55971
    for uid,r in found.items():r['raw_record_occurrences']=occurrences[uid]
    return found,dict(source=ident,done_marker=identity(marker),done=done,headers=headers,footers=footers,
       unique_caption_uids=len(occurrences),caption_records=sum(occurrences.values()),retry_records=sum(occurrences.values())-len(occurrences),
       done_marker_newer_than_raw=marker.stat().st_mtime_ns>=after.st_mtime_ns,
       status=('Completed main UID coverage; stable raw snapshot includes appended retries newer than DONE.' if marker.stat().st_mtime_ns<after.st_mtime_ns else 'Completed main scene-caption family, with current DONE marker.'),
       retry_policy='Last caption record for each UID wins, matching legc_corpus_extract.py. Appended retries can follow the original completion footer.')

def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    photos=json.loads((BASE/'localization_geography/photo_evidence.json').read_text());assert len(photos)==12
    wanted={p['image_uid'] for p in photos};assert len(wanted)==12
    pool=pd.read_parquet(POOL/'pool.parquet');uids=np.load(OLD/'fields/caption_uids.npy')
    assert np.array_equal(uids,pool.image_uid.to_numpy()) and pool.image_uid.is_unique
    frames=pd.read_parquet(STORE/'frames.parquet').set_index('image_uid').reindex(uids)
    assert np.array_equal(frames.row,pool.native_7b_row) and np.array_equal(frames.source,pool.source)
    codes=sparse.load_npz(POOL/'region_codes.npz');assert codes.shape==(35825,32768)
    response=codes[:,ATOMS].toarray();del codes
    decoded=np.load(GP/'outputs_v2_7b/landscape_signal_index_20260923/patch_decode_valid.npy',mmap_mode='r')
    assert decoded[pool.native_7b_row.to_numpy()].all()
    terms=pd.read_parquet(OLD/'terms.parquet',filters=[('atom','in',ATOMS)])
    language=pd.read_parquet(OLD/'language.parquet',filters=[('atom','in',ATOMS)]).set_index('atom')
    membership=pd.read_parquet(OLD/'membership.parquet',columns=['atom','member','log2_lift','z'])
    rank=membership[membership.member&(membership.log2_lift>=.5)].groupby('atom').z.max().sort_values(ascending=False)
    rank_position={int(a):i+1 for i,a in enumerate(rank.index)};del membership
    # Read completed cached terms as recorded; do not invoke the extractor.
    cache_ids=pd.read_parquet(STORE/'caption_terms_cache.parquet',columns=['image_uid','model'])
    assert not cache_ids.duplicated(['image_uid','model']).any()
    coverage={m:len(set(uids)&set(d.image_uid)) for m,d in cache_ids.groupby('model')}
    photo_terms=pd.read_parquet(STORE/'caption_terms_cache.parquet',filters=[('image_uid','in',list(wanted)),('model','in',FAMILIES)])
    term_lookup={(r.image_uid,r.model):dict(lang=r.lang,terms=r.terms.tolist()) for r in photo_terms.itertuples()}
    raw={};family_meta={}
    for family in FAMILIES:raw[family],family_meta[family]=raw_records(family,wanted)
    identities={}
    paths=[Path(__file__),OLD/'terms.parquet',OLD/'language.parquet',OLD/'language_meta.json',OLD/'terms_scope.json',OLD/'registration.json',
      OLD/'fields/fields_meta.json',OLD/'fields/caption_uids.npy',STORE/'frames.parquet',STORE/'caption_terms_cache.parquet',
      STORE/'caption_terms_cache.provenance.json',STORE/'identity_check.json',POOL/'pool.parquet',POOL/'features.json',POOL/'region_codes.npz',
      BASE/'localization_geography/photo_evidence.json',BASE/'within_capture_pilot/joined_rows.parquet',REPO/'graph_pipeline/legc_corpus_extract.py']
    for path in paths:identities[str(path)]=identity(path)
    dictionary=json.loads((POOL/'features.json').read_text())['region_dictionary']
    assert identities[str(POOL/'region_codes.npz')]['sha256']==dictionary['cache']['sha256']
    rows=[]
    for photo in photos:
        uid=photo['image_uid'];g=int(photo['native_row']);p=pool.loc[pool.image_uid==uid].iloc[0]
        assert g==p.native_7b_row and photo['source']==p.source
        metadata=GP/'outputs_v2_7b/landscape_signal_index_20260923/metadata'/f'{g//131072:04d}.parquet'
        m=pd.read_parquet(metadata,filters=[('global_index','==',g)],columns=['global_index','image_uid','source','sample_key','image_type','embedding_file','row_index_in_file']).iloc[0]
        assert m.image_uid==uid and m.source==p.source
        if str(metadata) not in identities:identities[str(metadata)]=identity(metadata)
        item={k:photo[k] for k in ['atom','image_uid','native_row','source','stl_type','path']}
        item.update(original_source_fields=m.to_dict(),illustrated_image=identity(photo['path']),captions={})
        for family in FAMILIES:
            item['captions'][family]=dict(status='available' if uid in raw[family] else 'missing',
                **raw[family].get(uid,{}),cached_terms=term_lookup.get((uid,family)),source_file_sha256=family_meta[family]['source']['sha256'])
        rows.append(item)
    atom_rows=[]
    for j,atom in enumerate(ATOMS):
        selected=terms[terms.atom==atom];position=rank_position.get(atom);in_scope=position is not None and position<=8000
        atom_rows.append(dict(atom=atom,caption_pool_active_images=int((response[:,j]>0).sum()),
          original_positive_geography_rank=position,in_original_top8000_scope=in_scope,
          recorded_language_row=language.loc[atom].to_dict(),retained_term_rows=selected.to_dict('records'),
          per_family_top_retained_terms={family:selected.sort_values('z_'+family,ascending=False)[['term','z_'+family]].head(5).to_dict('records') for family in FAMILIES},
          missing_term_status='Stored term rows available' if len(selected) else ('Not tested: removed by positive-geographic-member selector, despite >=30 active caption images' if not in_scope and (response[:,j]>0).sum()>=30 else 'No retained table rows'),
          illustrated_photo_uids=[p['image_uid'] for p in photos if p['atom']==atom]))
    # Feasibility/support counts only: no new caption association, coefficient or fit.
    joined=pd.read_parquet(BASE/'within_capture_pilot/joined_rows.parquet')
    eligible=joined[joined.patch_decode_valid&joined.physical_id_valid&joined.sequence_valid&joined.creator_valid&joined.canonical_physical]
    feasibility=dict(scope='Completed main captions; native Mapillary only for actual creator balancing; no geography/time eligibility filter.',
      images=len(eligible),sequences=eligible.sequence_id.nunique(),creators=eligible.creator_id.nunique(),by_atom=[])
    for atom in ATOMS:
        active=eligible[eligible[f'atom_{atom}']>0]
        groups=eligible.groupby(['source','creator_id'])[f'atom_{atom}'].agg(['size',lambda x:(x>0).sum()]);on=groups.iloc[:,1];both=(on>0)&(on<groups['size'])
        feasibility['by_atom'].append(dict(atom=atom,active_images=len(active),active_sequences=active.sequence_id.nunique(),active_creators=active.creator_id.nunique(),
          source_creator_groups_with_on_and_off=int(both.sum()),creators_with_on_and_off=groups[both].reset_index().creator_id.nunique(),
          supported_images=int(groups[both]['size'].sum()),supported_positive_images=int(on[both].sum())))
    evidence=dict(scope='Read-only evidence audit of existing converged-region-atom × full-scene caption tables; no new captions, statistical fit, semantic classification or filtering.',
      inputs=identities,dictionary=dictionary,families=family_meta,atoms=atom_rows,photos=rows,
      identity_checks=dict(exact_uid_order=True,exact_main_native_row_join=True,exact_source_join=True,pool_decode_valid=True,
        pool_images=35825,caption_coverage_by_family=coverage,photos=12,available_requested_captions=sum(x['captions'][f]['status']=='available' for x in rows for f in FAMILIES)),
      existing_scope=json.loads((OLD/'terms_scope.json').read_text()),existing_language_method=json.loads((OLD/'language_meta.json').read_text()),
      extraction_provenance=json.loads((STORE/'caption_terms_cache.provenance.json').read_text()),
      original_sampled_image_identity_gate=json.loads((STORE/'identity_check.json').read_text()),feasibility=feasibility,
      unused_live_backfill=dict(store=str(STORE/'targeted/fd_atoms'),consumed=False,
        term_cache_exists=(STORE/'targeted/fd_atoms/caption_terms_cache.parquet').exists(),
        family_done_markers={f:(STORE/'targeted/fd_atoms/captions'/f'arm-empty_{f}.DONE.json').exists() for f in FAMILIES}),
      qualifications=[
       'Terms are copied verbatim from existing extracted-term tables, which contain normalized extracted terms; they are not necessarily literal substrings of captions.',
       'Per-family top terms are ranked only within rows retained by the historical consensus>=2/top50 report; these are not complete independent family vocabularies or separate-family hypothesis tests.',
       'Historical associations use maximum regional response to select up to 300 positive images versus source × zone39 matched non-firing images; they do not balance actual creator or sequence.',
       'The old positive-geographic-member top 8,000 gate excludes 3496, 13760, 31096 despite sufficient active captions. Their stored underpowered badge does not diagnose a lack of caption support.',
       'The stored atom-level q values do not supply per-term significance, validated names, localization, or landscape-versus-capture classification.',
       'Full-scene term presence supports scene-level content context only. A named object may lie outside the activating regions; this bridge cannot label image parts or justify masking them.',
       'The historical dictionary configuration and exact current cache/UID identities are recorded; no unrecorded historical decoder hash is asserted.',
       'The original image identity gate sampled 200 images; the present audit checks exact identifiers, not every underlying image pixel.',
       'Gemma main UID coverage is complete, but its DONE marker predates appended retry records. This audit pins the stable raw snapshot and uses last-record supersession; it does not claim that the older DONE marker certifies the retry tail.',
       'The active fd_atoms caption campaign has no completed current family receipts/term cache and is not consumed here. No square-crop campaign was used or resumed.'],
      elapsed_seconds=time.perf_counter()-start)
    write_json(OUT/'evidence.json',evidence)
    write_json(OUT/'complete.json',dict(status='PASS',script=identities[str(Path(__file__))],output=identity(OUT/'evidence.json'),
      source_caption_files={f:family_meta[f]['source'] for f in FAMILIES}))
    print(json.dumps(dict(output=str(OUT/'evidence.json'),atoms=len(atom_rows),illustrated_photos=len(rows),captions=24,native_creator_eligible_images=len(eligible),seconds=time.perf_counter()-start)),flush=True)

if __name__=='__main__':main()
