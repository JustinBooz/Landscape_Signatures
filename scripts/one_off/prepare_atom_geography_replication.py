#!/usr/bin/env python3
"""Metadata-only creator-disjoint, capture-balanced atom geographic replication.

No responses, embeddings, atom scores or photographic meanings are read. Full runs
must enter through _gated_run.sh. The frozen protocol owns membership and weights;
the downstream estimator owns fixed bounded spatial pairs and effect uncertainty.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO=Path(__file__).resolve().parents[2]
BASE=REPO/'graph_pipeline/outputs_v2_7b'
ROOT=BASE/'landscape_content_separation_20260923'
META=ROOT/'capture_metadata'
DEFAULT_OUT=ROOT/'geographic_replication/metadata'
CELL_PATH=REPO/'v2/partition/cells.parquet'
FRAME_CELL=REPO/'v2/partition/frame_cell.npy'
DECODE=BASE/'landscape_signal_index_20260923/patch_decode_valid.npy'
INDEX=BASE/'landscape_signal_index_20260923'
SPEC=REPO/'v2/atom_geographic_replication_prereg.md'
SEEDS=[20260923,20260924,20260925]
SEASONS=['DJF','MAM','JJA','SON']
SOURCES=['mapillary_expansion','mapillary_sequence']
REASONS={'not_native_mapillary':1,'invalid_physical_id':2,'unknown_sequence':4,
 'unknown_creator':8,'invalid_capture_time':16,'patch_decode_failed':32,
 'invalid_coordinates':64,'unknown_adaptive_cell':128,'sequence_creator_conflict':256,
 'noncanonical_physical_duplicate':512,'no_valid_regions':1024}
COLUMNS=['global_index','source','physical_id_u64','physical_id_valid','sequence_id','sequence_valid',
 'creator_id','creator_valid','captured_at_ms','captured_at_valid','adaptive_cell_id',
 'patch_decode_valid','coordinates_valid']


def ident(path,hashed=False):
    path=Path(path);st=path.stat();d=dict(path=str(path.resolve()),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    if hashed:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        d['sha256']=h.hexdigest()
    return d


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def atomic_parquet(path,table):
    if isinstance(table,pd.DataFrame):table=pa.Table.from_pandas(table,preserve_index=False)
    tmp=path.with_suffix(path.suffix+'.tmp');pq.write_table(table,tmp,compression='zstd');tmp.replace(path)


def save_npy(path,array):
    tmp=path.with_suffix('.tmp.npy');np.save(tmp,array);tmp.replace(path)


def half_for(creators,seed):
    """Stable decimal uint64 identity, no platform hash and no float conversion."""
    assert np.asarray(creators).dtype==np.uint64
    return np.array([int.from_bytes(hashlib.sha256(
        f'atom-geography-creator|{seed}|{int(c)}'.encode('ascii')).digest()[:8],'little')&1
        for c in creators],np.int8)


def utc_seasons(ms,valid):
    out=np.full(len(ms),-1,np.int8);month=np.full(len(ms),-1,np.int8);year=np.full(len(ms),-1,np.int16)
    good=np.flatnonzero(valid)
    dates=np.asarray(ms,np.int64)[good].astype('datetime64[ms]')
    mm=dates.astype('datetime64[M]').astype(np.int64)
    month[good]=(mm%12+1).astype(np.int8);year[good]=(mm//12+1970).astype(np.int16)
    out[good]=((month[good]%12)//3).astype(np.int8)
    return out,month,year


def canonical_rows(global_index,physical,eligible):
    """Choose the lowest native global index among eligible copies of each physical image."""
    assert physical.dtype==np.uint64
    candidates=np.flatnonzero(eligible)
    order=np.lexsort((global_index[candidates],physical[candidates]))
    candidates=candidates[order];ids=physical[candidates]
    first=np.ones(len(ids),bool);first[1:]=ids[1:]!=ids[:-1]
    return np.sort(candidates[first])


def capture_groups(sequence,creator_code,cell,season,ncell):
    packed=(sequence.astype(np.int64)*ncell+cell)*4+season
    keys,inverse,counts=np.unique(packed,return_inverse=True,return_counts=True)
    group_sequence=keys//(ncell*4);group_cell=(keys//4)%ncell;group_season=keys%4
    nseq=int(sequence.max())+1 if len(sequence) else 0
    minimum=np.full(nseq,np.iinfo(np.int32).max,np.int32);maximum=np.full(nseq,-1,np.int32)
    np.minimum.at(minimum,sequence,creator_code);np.maximum.at(maximum,sequence,creator_code)
    used=maximum>=0;assert np.array_equal(minimum[used],maximum[used]),'Sequence crosses creator identities'
    return dict(keys=keys,inverse=inverse,counts=counts,sequence=group_sequence.astype(np.int32),
        cell=group_cell.astype(np.int32),season=group_season.astype(np.int8),creator=maximum[group_sequence])


def field_statistics(groups,creator_halves,ncell,ncreator):
    group_half=creator_halves[groups['creator']]
    field=((groups['season'].astype(np.int64)*2+group_half)*ncell+groups['cell']).astype(np.int32)
    nfield=8*ncell
    captures=np.bincount(field,minlength=nfield).astype(np.int32)
    frames=np.zeros(nfield,np.int64);np.add.at(frames,field,groups['counts'])
    creator_fields=field.astype(np.int64)*ncreator+groups['creator']
    cf,cf_inverse,cf_captures=np.unique(creator_fields,return_inverse=True,return_counts=True)
    cf_field=(cf//ncreator).astype(np.int32)
    cf_frames=np.zeros(len(cf),np.int64);np.add.at(cf_frames,cf_inverse,groups['counts'])
    creators=np.bincount(cf_field,minlength=nfield).astype(np.int32)
    max_captures=np.zeros(nfield,np.int64);max_frames=np.zeros(nfield,np.int64)
    np.maximum.at(max_captures,cf_field,cf_captures);np.maximum.at(max_frames,cf_field,cf_frames)
    capture_share=np.divide(max_captures,captures,out=np.zeros(nfield,float),where=captures>0)
    frame_share=np.divide(max_frames,frames,out=np.zeros(nfield,float),where=frames>0)
    mass=cf_captures/captures[cf_field]
    concentration=np.bincount(cf_field,weights=mass**2,minlength=nfield)
    effective=np.divide(1.,concentration,out=np.zeros(nfield,float),where=concentration>0)
    return dict(group_field=field,captures=captures,frames=frames,creators=creators,
        max_creator_capture_share=capture_share,max_creator_image_share=frame_share,
        effective_creators_capture_mass=effective)


def image_weights(groups,statistics):
    denominator=groups['counts']*statistics['captures'][statistics['group_field']].astype(np.int64)
    return 1./denominator[groups['inverse']].astype(np.float64)


def region_validity(paths,native_count,decode):
    """Read only already-persisted valid-region counts, never coefficients or responses."""
    valid_regions=np.full(native_count,255,np.uint8)
    for path in paths:
        table=pq.read_table(path,columns=['global_index','patch_decode_valid','valid_regions'])
        gi=table['global_index'].to_numpy().astype(np.int64,copy=False)
        count=table['valid_regions'].to_numpy()
        assert np.all((count>=0)&(count<=64)),'Invalid region denominator count'
        assert len(np.unique(gi))==len(gi) and np.all(valid_regions[gi]==255),'Repeated global index in region validity'
        assert np.array_equal(table['patch_decode_valid'].to_numpy(),decode[gi]),'Indexed decode flag mismatch'
        valid_regions[gi]=count.astype(np.uint8)
    assert np.all(valid_regions<=64),'Missing native frame in valid-region sidecars'
    return valid_regions


def battery():
    checks=[]
    def yes(name,condition):assert condition,name;checks.append(name)
    creators=np.array([1,9007199254740992,9007199254740993,18446744073709551615],np.uint64)
    h=half_for(creators,SEEDS[0])
    yes('stable exact uint64 creator identities independent of array order',np.array_equal(h[::-1],half_for(creators[::-1],SEEDS[0])))
    yes('whole creator assignments identical across repeated seasons',np.array_equal(half_for(np.repeat(creators,4),SEEDS[0]),np.repeat(h,4)))
    gi=np.array([9,1,2,3]);physical=np.array([9007199254740993,9007199254740993,9007199254740992,7],np.uint64)
    yes('physical dedup prefers lowest eligible native row without float collisions',canonical_rows(gi,physical,np.array([True,False,True,True])).tolist()==[0,2,3])
    yes('physical dedup lowest valid native row independent of input order',canonical_rows(gi,physical,np.ones(4,bool)).tolist()==[1,2,3])
    stamps=np.array(['2020-12-31T23:59:59.999','2021-03-01T00:00:00','2021-06-01T00:00:00','2021-09-01T00:00:00','2021-01-01'],dtype='datetime64[ms]').astype(np.int64)
    season,month,year=utc_seasons(stamps,np.array([True,True,True,True,False]))
    yes('UTC season boundaries and unknown remain explicit',season.tolist()==[0,1,2,3,-1] and month[-1]==year[-1]==-1)
    groups=capture_groups(np.array([0,0,0,1]),np.array([0,0,0,1],np.int32),np.zeros(4,np.int32),np.zeros(4,np.int8),2)
    stats=field_statistics(groups,np.zeros(2,np.int8),2,2);weight=image_weights(groups,stats)
    yes('image weights yield equal captures despite unequal image counts',np.allclose(weight,[1/6,1/6,1/6,1/2]) and np.isclose(weight@np.array([0,0,0,4]),2.))
    yes('field weight sums exactly normalized within tolerance',np.isclose(weight.sum(),1.))
    yes('creator concentration based on equal acquisition masses',stats['creators'][0]==2 and np.isclose(stats['max_creator_capture_share'][0],.5) and np.isclose(stats['effective_creators_capture_mass'][0],2.))
    stats2=field_statistics(groups,np.array([0,1],np.int8),2,2)
    yes('field flattening is season half cell with disjoint creator groups',stats2['group_field'].tolist()==[0,2])
    refused=False
    try:capture_groups(np.array([0,0]),np.array([0,1],np.int32),np.array([0,0]),np.array([0,0]),2)
    except AssertionError:refused=True
    yes('conflicting creator identity within sequence rejected',refused)
    diagonal=np.hypot(np.array([3.,6.]),np.array([4.,8.]))
    yes('conservative bounding box diagonal and inclusive scale support',diagonal.tolist()==[5.,10.] and (diagonal<=5).tolist()==[True,False])
    with tempfile.TemporaryDirectory(prefix='geography-validity-battery-') as temp:
        p=Path(temp)/'tiny.frames.parquet'
        pq.write_table(pa.table({'global_index':[0,1,2],'patch_decode_valid':[True,True,False],
                                'valid_regions':[64,0,0]}),p)
        valid=region_validity([p],3,np.array([True,True,False]))
        yes('decoded frame with zero valid regions remains distinct missing response',valid.tolist()==[64,0,0])
        rejected=False
        try:region_validity([p],3,np.array([True,False,False]))
        except AssertionError:rejected=True
        yes('indexed decode identity drift rejected',rejected)
        rejected=False
        try:region_validity([p,p],3,np.array([True,True,False]))
        except AssertionError:rejected=True
        yes('duplicate native identity in region sidecars rejected',rejected)
    return dict(status='PASS',checks=len(checks),tests=checks,code=ident(__file__,True))


def frozen_protocol(out):
    source_receipt=json.loads((META/'complete.json').read_text())
    recorded=next(r for r in source_receipt['outputs'] if Path(r['path']).name=='frames.parquet')
    actual=ident(META/'frames.parquet',True);assert actual==recorded,'Capture metadata generation drift'
    frame_cells=np.load(FRAME_CELL,mmap_mode='r');decode=np.load(DECODE,mmap_mode='r')
    assert len(frame_cells)==len(decode)
    validity_paths=sorted((INDEX/'parts').glob('*.frames.parquet'));assert len(validity_paths)==2028
    protocol=dict(instrument='Metadata-only full native Mapillary geographic replication',
      population_rows=len(frame_cells),native_capture_family='mapillary',native_source_labels=SOURCES,
      inputs=[actual,ident(META/'complete.json',True),ident(CELL_PATH,True),ident(FRAME_CELL,True),ident(DECODE,True),
              ident(INDEX/'complete.json',True),ident(SPEC,True)],
      region_validity_sidecars=[ident(p) for p in validity_paths],
      code=ident(__file__,True),seeds=SEEDS,primary_seed=SEEDS[0],seasons_utc=SEASONS,
      unknown_time='Retained in eligibility reason mask; no imputation or seasonal field.',
      canonical_physical='Lowest global_index among rows meeting physical/sequence/creator/time/decode/positive-valid-region/coordinate/cell eligibility.',
      sequence_creator_conflict='All rows of an actual sequence with multiple known creators are ineligible for split fields and separately counted.',
      half_rule='First8bytes SHA256 of ASCII atom-geography-creator|seed|decimal_uint64; little-endian integer bit0. Whole creator stays in one half for every season.',
      weighting='Images equally within actual sequence x adaptive cell x UTC season, then actual sequences equally within cell x season x creator half.',
      field_layout='field_group=((season_index*2+half)*n_cells+sorted_cell_index); dense shape (4,2,n_cells,atoms). Missing eligible field is unsupported, not observed zero.',
      reason_bits=REASONS,secondary_seeds='Metadata support sensitivity only; no extra independent replication or outcome-based split selection.',
      geometry='Native adaptive cell bounding boxes and native cx/cy; bbox diagonal is a conservative footprint diameter bound.',
      bands_m=[[1000,5000],[5000,20000],[20000,80000]],
      pairing='Downstream fixed bounded KDTree stage, maximum16 deterministically hash-selected neighbors per cell and band; same pairs in halves; average directed contrasts within each cell then equal-node average. No all-pairs matrix.',
      band_cell_support='Both creator halves within same UTC season; bbox diagonal <= band lower distance. Report >=1, >=2 and >=3 distinct creators per half as support sensitivities, never semantic vetoes.',
      no_responses_read=True,geodata_role='Place support and context only; not image or pixel ground truth.')
    key=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();protocol['input_key']=key
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Input or code drift: use separate metadata generation'
    else:atomic_json(p,protocol)
    return protocol,frame_cells,decode,validity_paths


def run(out):
    out.mkdir(parents=True,exist_ok=True);start=time.time()
    protocol,frame_cells,decode,validity_paths=frozen_protocol(out)
    complete=out/'complete.json'
    if complete.exists():
        old=json.loads(complete.read_text());assert old['input_key']==protocol['input_key']
        for record in old['outputs']:assert ident(record['path'],True)==record,'Output drift'
        print('Already complete',out,flush=True);return
    atomic_json(out/'certificate.json',battery())
    cells=pd.read_parquet(CELL_PATH,columns=['cell_id','level','size_m','n_frames','n_squares','xmin','xmax','ymin','ymax','area_m2','cx','cy']).sort_values('cell_id',kind='stable').reset_index(drop=True)
    cellids=cells.cell_id.to_numpy(np.int64);assert len(np.unique(cellids))==len(cells)
    assert np.isfinite(cells[['xmin','xmax','ymin','ymax','cx','cy']].to_numpy()).all()
    cells['bbox_diagonal_m']=np.hypot(cells.xmax-cells.xmin,cells.ymax-cells.ymin)
    cells['diag']=cells['bbox_diagonal_m']
    cells['cell_index']=np.arange(len(cells),dtype=np.int32);ncell=len(cells)
    table=pq.read_table(META/'frames.parquet',columns=COLUMNS).combine_chunks()
    def col(name,dtype=None,fill=None):
        arr=table[name].combine_chunks()
        if fill is not None:arr=pc.fill_null(arr,pa.scalar(fill,type=arr.type))
        values=arr.to_numpy(zero_copy_only=False)
        return values.astype(dtype,copy=False) if dtype is not None else values
    gi=col('global_index',np.int64);assert np.all(gi[1:]>gi[:-1]) and gi.min()>=0 and gi.max()<len(frame_cells)
    source_counts={r['values']:r['counts'] for r in pc.value_counts(table['source']).to_pylist()}
    assert set(source_counts)<=set(SOURCES)
    physical=col('physical_id_u64',np.uint64,0)
    creators=col('creator_id',np.uint64,0)
    stamps=col('captured_at_ms',np.int64,0)
    sequence_dictionary=pc.dictionary_encode(table['sequence_id'].combine_chunks())
    sequence=pc.fill_null(sequence_dictionary.indices,-1).to_numpy(zero_copy_only=False).astype(np.int32)
    sequence_names=sequence_dictionary.dictionary.to_pylist();nseq=len(sequence_names)
    cellvalues=col('adaptive_cell_id',np.int64)
    assert np.array_equal(cellvalues,frame_cells[gi]),'Exact int64 native cell identity mismatch'
    decode_values=col('patch_decode_valid',bool)
    assert np.array_equal(decode_values,decode[gi]),'Decode sidecar drift'
    valid_regions=region_validity(validity_paths,len(frame_cells),decode)
    cellindex=np.searchsorted(cellids,cellvalues);known_cell=cellindex<ncell
    ok=np.flatnonzero(known_cell);known_cell[ok]=cellids[cellindex[ok]]==cellvalues[ok]
    reason=np.zeros(len(gi),np.uint16)
    for name,flag in [('physical_id_valid','invalid_physical_id'),('sequence_valid','unknown_sequence'),
        ('creator_valid','unknown_creator'),('captured_at_valid','invalid_capture_time'),
        ('patch_decode_valid','patch_decode_failed'),('coordinates_valid','invalid_coordinates')]:
        reason[~col(name,bool)]|=REASONS[flag]
    reason[~known_cell]|=REASONS['unknown_adaptive_cell']
    reason[valid_regions[gi]==0]|=REASONS['no_valid_regions']
    known=col('sequence_valid',bool)&col('creator_valid',bool)&(sequence>=0)&(creators>0)
    seqmin=np.full(nseq,np.iinfo(np.uint64).max,np.uint64);seqmax=np.zeros(nseq,np.uint64)
    np.minimum.at(seqmin,sequence[known],creators[known]);np.maximum.at(seqmax,sequence[known],creators[known])
    conflicted=(seqmax>0)&(seqmin!=seqmax)
    seqknown=np.flatnonzero(sequence>=0);reason[seqknown[conflicted[sequence[seqknown]]]]|=REASONS['sequence_creator_conflict']
    season,month,year=utc_seasons(stamps,col('captured_at_valid',bool))
    initial=reason==0
    assert np.all(season[initial]>=0) and np.all(physical[initial]>0) and np.all(creators[initial]>0)
    selected=canonical_rows(gi,physical,initial)
    canonical=np.zeros(len(gi),bool);canonical[selected]=True
    reason[initial&~canonical]|=REASONS['noncanonical_physical_duplicate']
    assert np.array_equal(np.flatnonzero(reason==0),selected)
    unique_creators,creator_codes=np.unique(creators[selected],return_inverse=True)
    creator_codes=creator_codes.astype(np.int32)
    groups=capture_groups(sequence[selected],creator_codes,cellindex[selected],season[selected],ncell)
    creators_table=pd.DataFrame({'creator_id_u64':unique_creators,'creator_index':np.arange(len(unique_creators),dtype=np.int32),
        'eligible_images':np.bincount(creator_codes,minlength=len(unique_creators))})
    group_table=pd.DataFrame({'capture_cell_season_index':np.arange(len(groups['keys']),dtype=np.int32),
        'sequence_index':groups['sequence'],'creator_index':groups['creator'],'cell_index':groups['cell'],
        'season_index':groups['season'],'images':groups['counts']})
    group_table['sequence_id']=[sequence_names[x] for x in groups['sequence']]
    group_table['cell_id']=cellids[groups['cell']]
    products=[];support_summaries=[];primary=None
    fid=np.arange(8*ncell,dtype=np.int32)
    for seed in SEEDS:
        halves=half_for(unique_creators,seed);creators_table[f'half_seed_{seed}']=halves
        stats=field_statistics(groups,halves,ncell,len(unique_creators))
        fields=pd.DataFrame({'field_group':fid,'season_index':fid//(2*ncell),'half':(fid//ncell)%2,
            'cell_index':fid%ncell,'cell_id':cellids[fid%ncell],
            **{name:stats[name] for name in ['captures','frames','creators','max_creator_capture_share','max_creator_image_share','effective_creators_capture_mass']}})
        fp=out/f'field_support_seed_{seed}.parquet';atomic_parquet(fp,fields);products.append(fp)
        both=stats['creators'].reshape(4,2,ncell).min(axis=1)
        rows=[]
        for s in range(4):
            for threshold in [1,2,3]:
                supported=both[s]>=threshold
                for lower,upper in protocol['bands_m']:
                    fit=supported&(cells.bbox_diagonal_m.to_numpy()<=lower)
                    rows.append(dict(seed=seed,season=SEASONS[s],minimum_creators_each_half=threshold,
                        band_lower_m=lower,band_upper_m=upper,common_cells=int(supported.sum()),
                        eligible_footprint_cells=int(fit.sum()),eligible_area_m2=float(cells.area_m2.to_numpy()[fit].sum())))
        support_summaries+=rows
        if seed==SEEDS[0]:
            primary=stats;group_table['field_group']=stats['group_field']
            observed=fields.loc[fields.captures>0,['field_group','season_index','half','cell_index','cell_id',
                'frames','captures','creators','max_creator_capture_share']].rename(columns={
                'season_index':'season','frames':'n_images','captures':'n_sequences','creators':'n_creators',
                'max_creator_capture_share':'max_creator_share'})
            gp=out/'groups.parquet';atomic_parquet(gp,observed);products.append(gp)
            weight=image_weights(groups,stats)
            selected_field=stats['group_field'][groups['inverse']]
            sums=np.bincount(selected_field,weights=weight,minlength=8*ncell)
            has=stats['captures']>0;error=float(np.max(np.abs(sums[has]-1)))
            assert error<1e-9,'Field normalization failed'
            fullgroup=np.full(len(frame_cells),-1,np.int32);fullgroup[gi[selected]]=selected_field
            fullweight=np.zeros(len(frame_cells),np.float64);fullweight[gi[selected]]=weight
            fullreason=np.full(len(frame_cells),REASONS['not_native_mapillary'],np.uint16);fullreason[gi]=reason
            for name,array in [('field_group.npy',fullgroup),('frame_weight.npy',fullweight),('eligibility_reasons.npy',fullreason),
                ('selected_global_index.npy',gi[selected]),('selected_capture_cell_season.npy',groups['inverse'].astype(np.int32)),
                ('cell_ids.npy',cellids),('valid_regions.npy',valid_regions)]:
                path=out/name;save_npy(path,array);products.append(path)
            del fullgroup,fullweight,fullreason
    for name,d in [('creators.parquet',creators_table),('capture_cell_season.parquet',group_table),('cells.parquet',cells),
                   ('band_support.parquet',pd.DataFrame(support_summaries))]:
        path=out/name;atomic_parquet(path,d);products.append(path)
    capture_creators=np.array([int(seqmax[s]) for s in np.unique(sequence[selected])],np.uint64)
    ucc,ucn=np.unique(capture_creators,return_counts=True)
    image_counts=creators_table.eligible_images.to_numpy()
    summary=dict(input_key=protocol['input_key'],scope='Full native Mapillary, one capture family, metadata-only',
        native_population=len(frame_cells),native_mapillary_rows=len(gi),native_source_counts=source_counts,
        base_eligible_rows=int(initial.sum()),selected_physical_images=len(selected),selected_actual_sequences=int(len(np.unique(sequence[selected]))),
        selected_creators=len(unique_creators),capture_cell_season_groups=len(group_table),adaptive_cells=ncell,
        reason_counts_overlapping={name:int(((reason&bit)!=0).sum()) for name,bit in REASONS.items() if name!='not_native_mapillary'},
        conflicted_sequence_values=int(conflicted.sum()),exact_native_cell_and_decode_identity=True,
        native_decoded_with_no_valid_regions=int((decode_values&(valid_regions[gi]==0)).sum()),
        seasonal_selected_images={SEASONS[s]:int((season[selected]==s).sum()) for s in range(4)},
        observed_capture_year_min=int(year[selected].min()),observed_capture_year_max=int(year[selected].max()),
        top_creator_image_share=float(image_counts.max()/image_counts.sum()),
        top_creator_actual_sequence_share=float(ucn.max()/ucn.sum()),
        primary_observed_fields=int((primary['captures']>0).sum()),primary_field_weight_sum_max_absolute_error=error,
        support=support_summaries,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        elapsed_seconds=time.time()-start,
        qualifications=['No atom responses, embeddings or labels read; support selected before effects.',
            'Same Mapillary physical image across native source labels counts once; labels are not independent acquisition families.',
            'Creator IDs define disjoint halves, not guaranteed different physical equipment.',
            'Unknown metadata and duplicate copies remain explicit in eligibility_reasons.npy; unsupported field zero is not observed absence.',
            'Equal actual-acquisition weighting can still concentrate mass on a prolific creator; per-field concentration and >=2/>=3 support sensitivities are supplied.',
            'Seasons retain geography interactions; years are pooled within season with observed range reported.',
            'Geodata and cell extent describe sampling support, not visible photograph content.',
            'Spatial pairs and response estimators are downstream; this completion does not attest geographic replication or landscape meaning.'])
    sp=out/'summary.json';atomic_json(sp,summary);products.append(sp)
    products += [out/'protocol.json',out/'certificate.json']
    atomic_json(complete,dict(input_key=protocol['input_key'],outputs=[ident(p,True) for p in products],
        response_input_read=False,selected_physical_images=len(selected),fields_layout=[4,2,ncell]))
    print(json.dumps({k:summary[k] for k in ['selected_physical_images','selected_actual_sequences','selected_creators',
        'capture_cell_season_groups','primary_observed_fields','primary_field_weight_sum_max_absolute_error','peak_rss_gib','elapsed_seconds']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['battery','run']);parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    if args.stage=='battery':print(json.dumps(battery(),indent=2))
    else:run(args.out)
