#!/usr/bin/env python3
"""Step 5 native cell-type targets and matched-capacity comparison.

Only a separately admitted ``--run`` opens embedding payloads. The input unit,
contribution and fold tables are outcome-blind, frozen by the metadata adapter.
Each bank is processed independently on the identical eligible views/units.
This measures blocked in-territory development prediction, not independent
campaign transfer or national landscape-area coverage.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from . import e3_matched_capacity as E
except ImportError:
    import e3_matched_capacity as E

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/units')
DEFAULT_OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step5_native_comparison_20261229/compute')
BANKS = {
    '7b': (ROOT/'graph_pipeline/outputs_v2_7b/embeddings_normed.mmap', 4096),
    'aim': (ROOT/'graph_pipeline/outputs_v2_aim/embeddings_normed.mmap', 4096),
    'vjepa2': (ROOT/'graph_pipeline/outputs_v2_vjepa2/embeddings_normed.mmap', 1664),
}
N_ROWS = 16_576_564
MODELS = ('M1', 'M2', 'M3', 'M4')
EDF = (8, 16, 32)
CHUNK_VIEWS = 2048
SCHEMA = 'step5_native_compare/1'
PROTOCOL = ROOT/'v2/task5_native_conditional_protocol_20261229.json'
PROTOCOL_SHA256 = '69eeb4dee6ffcd6f46cc573556ca5c90135362345b0c0831edf57811ea997314'
PROVIDERS = ('google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr',
             'mapillary_sequence','mapillary_expansion')
SEASONS = ('winter','spring','summer','autumn','unknown')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def physical_read_bytes():
    try:
        return int(next(line.split(':',1)[1].strip() for line in Path('/proc/self/io').read_text().splitlines()
                        if line.startswith('read_bytes:')))
    except (OSError,StopIteration,ValueError):
        return None


def bank_identity(path,dim):
    st=path.stat()
    return {'resolved_path':str(path.resolve()),'device':st.st_dev,'inode':st.st_ino,
            'size':st.st_size,'mtime_ns':st.st_mtime_ns,'shape':[N_ROWS,dim],'dtype':'<f2'}


def bank_identity_manifest():
    return {k:bank_identity(p,d) for k,(p,d) in BANKS.items()}


def identity_manifest_sha256(manifest):
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def output_hashes(paths):
    return {p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in paths}


def verify_output_hashes(directory, rows):
    return all((directory/name).is_file() and (directory/name).stat().st_size==item['bytes']
               and sha256(directory/name)==item['sha256'] for name,item in rows.items())


def _table(path, names):
    f = pq.ParquetFile(path)
    if not set(names) <= set(f.schema_arrow.names):
        raise ValueError(f'{path}: missing columns {set(names)-set(f.schema_arrow.names)}')
    return f.read(columns=names)


def read_units(path):
    names = ['unit_id', 'center_e', 'center_n', 'stl_type', 'n_captures','eligible']
    t = _table(path, names)
    keep=np.asarray(t['eligible'].to_numpy(zero_copy_only=False),dtype=bool)
    t=t.filter(pa.array(keep))
    ids = t['unit_id'].to_numpy(zero_copy_only=False).astype(np.int64)
    if len(ids) == 0 or len(np.unique(ids)) != len(ids) or np.any(np.diff(ids) <= 0):
        raise ValueError('unit IDs must be unique, sorted, nonempty')
    xy = np.column_stack([t[c].to_numpy(zero_copy_only=False) for c in ('center_e','center_n')]).astype(np.float64)
    cats = np.asarray(t['stl_type'].to_pylist())
    counts = t['n_captures'].to_numpy(zero_copy_only=False)
    if not np.isfinite(xy).all() or np.any(counts < 20) or any(x is None for x in cats):
        raise ValueError('unqualified unit coordinate, type or capture support')
    return ids, xy/1000.0, cats, counts


def read_folds(path, ids):
    t = _table(path, ['buffer_m','fold','unit_id','role'])
    radius = t['buffer_m'].to_numpy(zero_copy_only=False)
    labels = t['fold'].to_pylist()
    uid = t['unit_id'].to_numpy(zero_copy_only=False).astype(np.int64)
    roles = t['role'].to_pylist()
    where = np.searchsorted(ids, uid)
    eligible_row=(where<len(ids)) & (ids[np.minimum(where,len(ids)-1)]==uid)
    out = {}; diagnostic = {}
    for r, label, i, role, eligible in zip(radius, labels, where, roles, eligible_row):
        if not eligible:
            continue
        if int(r) not in (2000,5000):
            continue
        if role not in ('training','evaluation','excluded_buffer','excluded_group','outside_fold'):
            raise ValueError(f'unknown fold role {role}')
        role = 'train' if role=='training' else ('evaluation' if role=='evaluation' else 'excluded')
        key = str(label)
        dest = out if int(r)==2000 else diagnostic
        if key not in dest:
            dest[key] = np.full(len(ids), '', dtype='U12')
        if dest[key][i]:
            raise ValueError(f'duplicate unit in {key}')
        dest[key][i] = role
    expected = [f'outer_{o}' for o in range(3)] + [f'outer_{o}_inner_{j}' for o in range(3) for j in range(2)]
    if any(set(x) != set(expected) or any(np.any(v == '') for v in x.values()) for x in (out,diagnostic)):
        raise ValueError('incomplete fixed 3x2 primary/diagnostic folds')
    for buff,collection in ((2000,out),(5000,diagnostic)):
        for label in expected:
            v = collection[label]
            if min(np.count_nonzero(v=='train'), np.count_nonzero(v=='evaluation')) < 100:
                raise ValueError(f'{buff}m {label} lacks 100 train/evaluation units')
    return out, diagnostic


def qualify_designs(units, folds, buffer_m):
    """Outcome-blind rank and cell support, completed before any feature map."""
    ids,xy,cats,_=units
    report=[]
    for outer in range(3):
        for label in [f'outer_{outer}']+[f'outer_{outer}_inner_{j}' for j in range(2)]:
            roles=folds[label]
            tr=np.flatnonzero(roles=='train');ev=np.flatnonzero(roles=='evaluation')
            train_cells=len(np.unique(xy[tr],axis=0));eval_cells=len(np.unique(xy[ev],axis=0))
            if min(len(tr),len(ev),train_cells,eval_cells)<100:
                raise ValueError(f'{buffer_m}m {label} lacks 100 distinct cells and units per side')
            ranks={}
            for model in MODELS:
                a,b,unseen=E._designs(model,xy[tr],cats[tr],xy[ev],cats[ev],
                                      outer*1000+(900 if label==f'outer_{outer}' else int(label[-1])*100)+64)
                start=a.shape[1]-len(np.unique(cats[tr])) if model in ('M1','M4') else a.shape[1]
                design=E.RidgeDesign(a,np.zeros((len(tr),1)),b,
                                     (unseen,start) if model in ('M1','M4') else None)
                ranks[model]=design.rank
                if design.rank<8:
                    raise ValueError(f'{buffer_m}m {label} {model} cannot support EDF8')
            report.append({'buffer_m':buffer_m,'fold':label,'train_units':len(tr),'evaluation_units':len(ev),
                           'train_cells':train_cells,'evaluation_cells':eval_cells,'rank':ranks})
    return report


def forecast(input_dir, output_dir):
    files = [input_dir/f for f in ('units.parquet','contributions.parquet','folds.parquet')]
    input_sizes = {p.name:p.stat().st_size for p in files if p.exists()}
    bank_sizes = {k:p.stat().st_size if p.exists() else None for k,(p,d) in BANKS.items()}
    n_units = pq.ParquetFile(files[0]).metadata.num_rows if files[0].exists() else None
    n_eligible = int(np.count_nonzero(pq.read_table(files[0],columns=['eligible'])['eligible'].to_numpy(zero_copy_only=False))) if files[0].exists() else None
    n_views = pq.ParquetFile(files[1]).metadata.num_rows if files[1].exists() else None
    # Logical payload bound is exact requested vector bytes; physical random I/O
    # can exceed this and must be measured from OS counters on the actual pass.
    feature_logical = None if n_views is None else {k:int(n_views*d*2) for k,(_,d) in BANKS.items()}
    target_bytes = None if n_eligible is None else {k:int(n_eligible*d*8) for k,(_,d) in BANKS.items()}
    identity=bank_identity_manifest()
    return {'schema':'step5_native_compare_forecast/1','feature_access':False,
            'input_sizes':input_sizes,'bank_sizes':bank_sizes,
            'n_typed_units':n_units,'n_eligible_units':n_eligible,'n_views':n_views,
            'selected_feature_logical_bytes_by_bank':feature_logical,
            'target_fp64_bytes_by_bank':target_bytes,
            'bank_identity_manifest':identity,'bank_identity_manifest_sha256':identity_manifest_sha256(identity),
            'minimum_existing_bank_bytes':sum(x for x in bank_sizes.values() if x is not None),
            'free_output_bytes':os.statvfs(output_dir.parent).f_bavail*os.statvfs(output_dir.parent).f_frsize if output_dir.parent.exists() else None,
            'physical_io_note':'Random source rows can amplify physical I/O; measure /proc/self/io and wall time during execution.'}


def _stratum(value, levels):
    if value is None or value == '':
        return 'unknown'
    if isinstance(value,(int,np.integer)):
        if value<0 or value>=len(levels):
            raise ValueError('unknown provider/season code')
        return levels[value]
    return str(value)


def _flush_capture(state, unit_sum, strata):
    if state['count'] == 0:
        return 0
    v = state['sum']/state['count']
    unit_sum += v
    key = (state['provider'], state['season'])
    item = strata.get(key)
    if item is None:
        item = [np.zeros_like(v), 0, 0.0]
        strata[key] = item
    item[0] += v
    item[1] += 1
    item[2] += float(v @ v)
    state['sum'].fill(0)
    state['count'] = 0
    return 1


def aggregate_bank(contributions, units, bank, bank_path, dim, target_path, strata_path, unit_moments_path, *, batch_size=CHUNK_VIEWS, n_rows=N_ROWS):
    """Stream admitted views; FP64 equal-view capture means then equal captures.

    Contributions must be sorted by (unit_id,capture_id,image_uid). Only one
    capture vector and one unit vector are active; no group/per-image vector bank.
    """
    ids, _, _, expected_counts = units
    source = np.memmap(bank_path, dtype='<f2', mode='r', shape=(n_rows,dim))
    f = pq.ParquetFile(contributions)
    columns = ['unit_id','capture_id','provider','season',f'{bank}_row_index']
    if not set(columns) <= set(f.schema_arrow.names):
        raise ValueError(f'missing contribution columns for {bank}')
    target = np.lib.format.open_memmap(target_path, mode='w+', dtype='<f8', shape=(len(ids),dim))
    stratum_schema = pa.schema([('unit_id',pa.int64()),('provider',pa.string()),('season',pa.string()),
                                ('capture_count',pa.int64()),('vector_sum_f64le',pa.binary()),
                                ('sum_squared_capture_norm',pa.float64())])
    writer = pq.ParquetWriter(strata_path, stratum_schema, compression='zstd')
    unit_schema = pa.schema([('unit_id',pa.int64()),('capture_count',pa.int64()),
                             ('vector_sum_f64le',pa.binary()),('sum_squared_capture_norm',pa.float64())])
    unit_writer = pq.ParquetWriter(unit_moments_path,unit_schema,compression='zstd')
    strata_buffer=[];unit_buffer=[]
    current_unit = None; current_capture = None; previous_key = None
    unit_sum = np.zeros(dim,np.float64); capture = {'sum':np.zeros(dim,np.float64),'count':0,'provider':None,'season':None}
    strata = {}; unit_count = 0; unit_position = 0; observed_views = 0; stratum_rows = 0
    began=time.monotonic();last_report=began;read_start=physical_read_bytes()
    payload_hash=hashlib.sha256()
    payload_hash.update(f'step5_selected_fp16/1:{bank}:{dim}:'.encode())
    def finish_unit():
        nonlocal unit_count, unit_position, stratum_rows
        unit_count += _flush_capture(capture,unit_sum,strata)
        if unit_position >= len(ids) or current_unit != ids[unit_position] or unit_count != expected_counts[unit_position]:
            raise ValueError(f'unit {current_unit} capture count/order differs from frozen metadata')
        target[unit_position] = unit_sum/unit_count
        unit_buffer.append({'unit_id':int(current_unit),
            'capture_count':int(unit_count),'vector_sum_f64le':np.asarray(unit_sum,dtype='<f8').tobytes(),
            'sum_squared_capture_norm':float(sum(v[2] for v in strata.values()))})
        rows = [{'unit_id':int(current_unit),'provider':p,'season':s,'capture_count':int(v[1]),
                 'vector_sum_f64le':np.asarray(v[0],dtype='<f8').tobytes(),
                 'sum_squared_capture_norm':float(v[2])} for (p,s),v in sorted(strata.items())]
        strata_buffer.extend(rows)
        if len(unit_buffer)>=256:
            unit_writer.write_table(pa.Table.from_pylist(unit_buffer,schema=unit_schema));unit_buffer.clear()
        if len(strata_buffer)>=512:
            writer.write_table(pa.Table.from_pylist(strata_buffer,schema=stratum_schema));strata_buffer.clear()
        stratum_rows += len(rows)
        unit_sum.fill(0);strata.clear();unit_count=0;unit_position+=1
    try:
        for batch in f.iter_batches(batch_size=batch_size,columns=columns,use_threads=False):
            t = batch.to_pydict()
            row = np.asarray(t[f'{bank}_row_index'], dtype=np.int64)
            if np.any(row<0) or np.any(row>=n_rows):
                raise ValueError('bank row out of bounds')
            # Sorting requested rows reduces seeks while order restoration keeps
            # capture weighting and exact bank-specific identity intact.
            order = np.argsort(row, kind='stable')
            original=np.empty((len(row),dim),dtype='<f2')
            original[order] = source[row[order]]
            payload_hash.update(np.asarray(row,dtype='<i8').tobytes())
            payload_hash.update(original.tobytes())
            values = np.asarray(original,dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError('nonfinite native feature')
            for j in range(len(row)):
                key = (int(t['unit_id'][j]),int(t['capture_id'][j]))
                if previous_key is not None and key < previous_key:
                    raise ValueError('contributions not sorted by unit and capture')
                if current_unit is None:
                    current_unit, current_capture = key
                elif key[0] != current_unit:
                    finish_unit()
                    current_unit,current_capture=key
                elif key[1] != current_capture:
                    unit_count += _flush_capture(capture,unit_sum,strata)
                    current_capture=key[1]
                provider,season = _stratum(t['provider'][j],PROVIDERS),_stratum(t['season'][j],SEASONS)
                if capture['count'] and (provider,season)!=(capture['provider'],capture['season']):
                    raise ValueError('capture stratum changes between views')
                capture['provider'],capture['season']=provider,season
                capture['sum'] += values[j]
                capture['count'] += 1
                previous_key=key;observed_views+=1
            now=time.monotonic()
            if now-last_report>=30:
                read_now=physical_read_bytes()
                print(json.dumps({'phase':'aggregation','bank':bank,'views_processed':observed_views,
                                  'views_total':f.metadata.num_rows,'units_completed':unit_position,
                                  'elapsed_seconds':now-began,
                                  'physical_read_bytes':None if read_now is None or read_start is None else read_now-read_start}),flush=True)
                last_report=now
        if current_unit is not None:
            finish_unit()
        if unit_position != len(ids):
            raise ValueError('some frozen units received no contributions')
        if unit_buffer:
            unit_writer.write_table(pa.Table.from_pylist(unit_buffer,schema=unit_schema));unit_buffer.clear()
        if strata_buffer:
            writer.write_table(pa.Table.from_pylist(strata_buffer,schema=stratum_schema));strata_buffer.clear()
        target.flush()
    finally:
        writer.close()
        unit_writer.close()
        del source
    read_end=physical_read_bytes()
    return {'bank':bank,'target_shape':[len(ids),dim],'views':observed_views,'units':unit_position,
            'strata_rows':stratum_rows,'selected_native_logical_bytes':observed_views*dim*2,
            'selected_payload_sha256':payload_hash.hexdigest(),
            'selected_payload_hash_layout':f'domain step5_selected_fp16/1:{bank}:{dim}:; each {batch_size}-view contribution-order batch hashes all <i8 row indices then contiguous <f2 source vectors',
            'physical_read_bytes':None if read_end is None or read_start is None else read_end-read_start}


def _errors(y, pred):
    err=np.sum((np.asarray(y,np.float64)-np.asarray(pred,np.float64))**2,axis=1,dtype=np.float64)
    if not np.isfinite(err).all() or np.any(err<0):
        raise ValueError('invalid native squared error')
    return err


def _fit(model, xy, y, cats, tr, ev, seed):
    return E.fit_design(model,xy[tr],y[tr],cats[tr],xy[ev],cats[ev],seed)


def compare_native(units, folds, y, bank, buffer_m, strata_path=None):
    """Nested pooled selection with common supported EDF and explicit NA rows."""
    ids,xy,cats,_=units
    if y.shape!=(len(ids),BANKS[bank][1]):
        raise ValueError('native target shape mismatch')
    dim=y.shape[1]; score=[]; errors=[]; selections=[]; selected_predictions={}
    block_x=np.floor((xy[:,0]-2483.0)/20.0).astype(np.int64)
    block_y=np.floor((xy[:,1]-1072.0)/20.0).astype(np.int64)
    for outer in range(3):
        outer_roles=folds[f'outer_{outer}']
        tr=np.flatnonzero(outer_roles=='train'); ev=np.flatnonzero(outer_roles=='evaluation')
        pooled={m:{e:[] for e in EDF} for m in MODELS}
        inner_ranks={m:[] for m in MODELS}
        for inner in range(2):
            roles=folds[f'outer_{outer}_inner_{inner}']
            itr=np.flatnonzero(roles=='train'); iva=np.flatnonzero(roles=='evaluation')
            if not set(itr)<=set(tr) or not set(iva)<=set(tr):
                raise ValueError('inner fold outside outer training population')
            for model in MODELS:
                design,_=_fit(model,xy,y,cats,itr,iva,outer*1000+inner*100+64)
                inner_ranks[model].append(design.rank)
                if design.rank<8:
                    raise ValueError(f'{bank} outer {outer} inner {inner} {model}: EDF8 unsupported')
                for edf in EDF:
                    if design.rank<edf:
                        continue
                    pred,_=design.predict(edf)
                    err=_errors(y[iva],pred)
                    pooled[model][edf].append((float(err.sum()),len(iva)))
        chosen={};curves={};outer_designs={};outer_ranks={}
        for model in MODELS:
            design,unseen=_fit(model,xy,y,cats,tr,ev,outer*1000+900+64)
            outer_designs[model]=(design,unseen)
            outer_ranks[model]=design.rank
            if design.rank<8:
                raise ValueError(f'{bank} outer {outer} {model}: EDF8 unsupported')
        common_edf=[e for e in EDF if all(outer_ranks[m]>=e and all(r>=e for r in inner_ranks[m]) for m in MODELS)]
        if 8 not in common_edf:
            raise ValueError(f'{bank} outer {outer}: no common EDF8')
        for model in MODELS:
            complete={e:pooled[model][e] for e in common_edf}
            curve=[]
            for edf in common_edf:
                parts=complete[edf]
                if len(parts)!=2:
                    raise ValueError('incomplete inner EDF support')
                n=sum(x[1] for x in parts)
                curve.append({'edf':edf,'pooled_inner_mse':float(sum(x[0] for x in parts)/(n*dim)),
                              'inner_units':n,'complete_inner_folds':2})
            curves[model]=curve
            chosen[model]=min(curve,key=lambda r:(r['pooled_inner_mse'],r['edf']))['edf']
        baseline=np.broadcast_to(np.asarray(y[tr].mean(axis=0),np.float64),(len(ev),dim))
        m0err=_errors(y[ev],baseline)
        if strata_path is not None:
            for j,i in enumerate(ev):
                selected_predictions[int(ids[i])]={'M0':(1,baseline[j].copy())}
        for i,e in zip(ev,m0err):
            errors.append((bank,buffer_m,outer,'M0',1,int(ids[i]),int(block_x[i]),int(block_y[i]),float(e/dim),True))
        m0mse=float(m0err.sum()/(len(ev)*dim))
        score.append({'bank':bank,'buffer_m':buffer_m,'outer_fold':outer,'model':'M0','edf':1,'selection':'baseline',
                      'mse':m0mse,'skill_vs_m0':0.0,'train_units':len(tr),'eval_units':len(ev)})
        for model in MODELS:
            design,unseen=outer_designs[model]
            for edf in EDF:
                if edf not in common_edf:
                    for i in ev:
                        errors.append((bank,buffer_m,outer,model,edf,int(ids[i]),int(block_x[i]),int(block_y[i]),None,False))
                    score.append({'bank':bank,'buffer_m':buffer_m,'outer_fold':outer,'model':model,'edf':edf,
                                  'selection':'fixed_edf','mse':None,'skill_vs_m0':None,
                                  'unsupported_reason':'not_common_across_all_models_and_inner_outer_folds',
                                  'train_units':len(tr),'eval_units':len(ev),
                                  'numerical_rank':design.rank})
                    continue
                pred,meta=design.predict(edf)
                if strata_path is not None and edf==chosen[model]:
                    for j,i in enumerate(ev):
                        selected_predictions[int(ids[i])][model]=(edf,pred[j].copy())
                err=_errors(y[ev],pred)
                for i,e in zip(ev,err):
                    errors.append((bank,buffer_m,outer,model,edf,int(ids[i]),int(block_x[i]),int(block_y[i]),float(e/dim),edf==chosen[model]))
                mse=float(err.sum()/(len(ev)*dim))
                score.append({'bank':bank,'buffer_m':buffer_m,'outer_fold':outer,'model':model,'edf':edf,'selection':'fixed_edf',
                              'selected_by_inner':edf==chosen[model],'mse':mse,
                              'skill_vs_m0':float(1-mse/m0mse) if m0mse>0 else None,
                              'train_units':len(tr),'eval_units':len(ev),'unseen_type_units':unseen,**meta})
        selections.append({'bank':bank,'buffer_m':buffer_m,'outer_fold':outer,'selected_edf':chosen,'inner_curves':curves,
                           'common_supported_edf':common_edf,'outer_ranks':outer_ranks,'inner_ranks':inner_ranks})
        print(json.dumps({'phase':'model_fold_complete','bank':bank,'buffer_m':buffer_m,'outer_fold':outer,
                          'evaluation_units':len(ev),'common_supported_edf':common_edf}),flush=True)
    error_schema=pa.schema([('bank',pa.string()),('buffer_m',pa.int16()),('outer_fold',pa.int8()),('model',pa.string()),
                            ('edf',pa.int16()),('unit_id',pa.int64()),('block_x',pa.int32()),('block_y',pa.int32()),('native_mse',pa.float64()),
                            ('selected_by_inner',pa.bool_())])
    error_table=pa.Table.from_pylist([dict(zip(error_schema.names,r)) for r in errors],schema=error_schema)
    stratum_table=None
    if strata_path is not None:
        stratum_rows=[]
        f=pq.ParquetFile(strata_path)
        for batch in f.iter_batches(batch_size=1024,use_threads=False):
            for row in batch.to_pylist():
                uid=row['unit_id']
                if uid not in selected_predictions:
                    continue
                n=row['capture_count'];s=np.frombuffer(row['vector_sum_f64le'],dtype='<f8')
                if len(s)!=dim or n<1:
                    raise ValueError('invalid stratum moment dimension/count')
                q=row['sum_squared_capture_norm']
                for model,(edf,pred) in selected_predictions[uid].items():
                    total=float(n*(pred@pred)-2*(pred@s)+q)
                    if total < -1e-8*max(1.0,q):
                        raise ValueError('negative stratum squared error')
                    stratum_rows.append({'bank':bank,'buffer_m':buffer_m,'unit_id':uid,
                        'provider':row['provider'],'season':row['season'],'capture_count':n,
                        'model':model,'selected_edf':edf,'capture_native_mse':max(0.0,total)/(n*dim)})
        stratum_table=pa.Table.from_pylist(stratum_rows)
    return {'scores':score,'selections':selections},error_table,stratum_table


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--plan',action='store_true')
    p.add_argument('--qualify',action='store_true',help='metadata-only fold and design-rank qualification')
    p.add_argument('--run',action='store_true')
    p.add_argument('--admission',type=Path)
    p.add_argument('--qualification',type=Path)
    p.add_argument('--bank',choices=BANKS)
    args=p.parse_args(argv)
    if args.plan or not args.run:
        if args.qualify:
            files={name:args.input/f'{name}.parquet' for name in ('units','contributions','folds')}
            units=read_units(files['units']);folds,diagnostic=read_folds(files['folds'],units[0])
            result={'schema':'step5_native_rank_qualification/1','input_sha256':{k:sha256(v) for k,v in files.items()},
                    'protocol_sha256':sha256(PROTOCOL),
                    'two_km':qualify_designs(units,folds,2000),
                    'five_km':qualify_designs(units,diagnostic,5000)}
            print(json.dumps(result,indent=2))
            return 0
        print(json.dumps(forecast(args.input,args.output),indent=2))
        return 0
    if args.admission is None or not args.admission.is_file():
        raise SystemExit('native feature access requires coordinator admission file')
    admission=json.loads(args.admission.read_text())
    if sha256(PROTOCOL)!=PROTOCOL_SHA256 or admission.get('protocol_sha256')!=PROTOCOL_SHA256:
        raise SystemExit('conditional protocol binding mismatch')
    inputs={name:args.input/f'{name}.parquet' for name in ('units','contributions','folds')}
    if admission.get('native_feature_access') is not True or admission.get('scope')!='step5_native_development' or admission.get('input_sha256')!={k:sha256(v) for k,v in inputs.items()}:
        raise SystemExit('native feature access admission or frozen input bindings invalid')
    sources={'runner_sha256':sha256(Path(__file__).resolve()),
             'e3_matched_capacity_sha256':sha256(Path(E.__file__).resolve()),
             'e3_feasibility_benchmark_sha256':sha256(Path(E.base.__file__).resolve())}
    if any(admission.get(k)!=v for k,v in sources.items()):
        raise SystemExit('runner or numerical-core source binding mismatch')
    qualification=args.qualification or args.output.parent/'compute_rank_qualification.json'
    if not qualification.is_file() or sha256(qualification)!=admission.get('rank_qualification_sha256'):
        raise SystemExit('frozen rank qualification binding mismatch')
    q=json.loads(qualification.read_text())
    if q.get('input_sha256')!=admission['input_sha256'] or q.get('protocol_sha256')!=PROTOCOL_SHA256:
        raise SystemExit('rank qualification source/protocol mismatch')
    chosen=[args.bank] if args.bank else list(BANKS)
    before=bank_identity_manifest()
    if any(before[k]['size'] != N_ROWS*d*2 for k,(p,d) in BANKS.items()) or admission.get('bank_identity_manifest_sha256')!=identity_manifest_sha256(before) or admission.get('bank_identity')!=before:
        raise SystemExit('native bank identity mismatch')
    mem_available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith('MemAvailable:'))
    if mem_available < 16*(1<<30):
        raise SystemExit('insufficient live-service memory headroom')
    fs=os.statvfs(args.output.parent)
    if fs.f_bavail*fs.f_frsize < 40*(1<<30):
        raise SystemExit('insufficient output-volume free disk')
    args.output.mkdir(parents=True,exist_ok=True)
    units=read_units(inputs['units']); folds,diagnostic_folds=read_folds(inputs['folds'],units[0])
    rank_report={'two_km':qualify_designs(units,folds,2000),
                 'five_km':qualify_designs(units,diagnostic_folds,5000)}
    if rank_report!={'two_km':q['two_km'],'five_km':q['five_km']}:
        raise SystemExit('rank qualification changed before feature access')
    (args.output/'rank_qualification.json').write_text(json.dumps(rank_report,indent=2))
    for bank in chosen:
        path,dim=BANKS[bank]
        done=args.output/f'{bank}.complete.json'
        if done.exists():
            receipt=json.loads(done.read_text())
            if receipt.get('input_sha256')!=admission['input_sha256'] or receipt.get('bank_identity')!=before[bank] or receipt.get('protocol_sha256')!=PROTOCOL_SHA256 or receipt.get('source_sha256')!=sources or not receipt.get('selected_payload_sha256') or not verify_output_hashes(args.output,receipt.get('outputs',{})):
                raise SystemExit(f'{bank} checkpoint binding mismatch')
            continue
        started=time.monotonic();cpu=time.process_time()
        target=args.output/f'{bank}.targets.npy'
        strata=args.output/f'{bank}.strata.parquet'
        unit_moments=args.output/f'{bank}.unit_moments.parquet'
        aggregation_checkpoint=args.output/f'{bank}.aggregation.complete.json'
        aggregation_paths=[target,strata,unit_moments]
        if aggregation_checkpoint.exists():
            agg=json.loads(aggregation_checkpoint.read_text())
            if agg.get('input_sha256')!=admission['input_sha256'] or agg.get('bank_identity')!=before[bank] or agg.get('protocol_sha256')!=PROTOCOL_SHA256 or agg.get('source_sha256')!=sources or not agg.get('selected_payload_sha256') or not verify_output_hashes(args.output,agg.get('outputs',{})):
                raise SystemExit(f'{bank} aggregation checkpoint binding mismatch')
            stats=agg['aggregation']
            payload_sha=agg['selected_payload_sha256']
        else:
            stats=aggregate_bank(inputs['contributions'],units,bank,path,dim,target,strata,unit_moments)
            payload_sha=stats['selected_payload_sha256']
            if bank_identity(path,dim)!=before[bank]:
                raise RuntimeError('native bank changed during aggregation')
            agg={'schema':'step5_native_aggregation/1','bank':bank,'input_sha256':admission['input_sha256'],
                 'bank_identity':before[bank],'protocol_sha256':PROTOCOL_SHA256,'source_sha256':sources,
                 'selected_payload_sha256':payload_sha,'aggregation':stats,'outputs':output_hashes(aggregation_paths)}
            aggregation_checkpoint.write_text(json.dumps(agg,indent=2))
        y=np.load(target,mmap_mode='r')
        result2,errors2,strata2=compare_native(units,folds,y,bank,2000,strata)
        result5,errors5,strata5=compare_native(units,diagnostic_folds,y,bank,5000,strata)
        result={'two_km':result2,'five_km':result5}
        errors=pa.concat_tables([errors2,errors5])
        pq.write_table(pa.concat_tables([strata2,strata5]),args.output/f'{bank}.stratum_errors.parquet',compression='zstd')
        pq.write_table(errors,args.output/f'{bank}.unit_errors.parquet',compression='zstd')
        (args.output/f'{bank}.scores.json').write_text(json.dumps(result,indent=2))
        after=bank_identity(path,dim)
        if after!=before[bank]:
            raise RuntimeError('native bank changed during read')
        outputs=aggregation_paths+[args.output/f'{bank}.unit_errors.parquet',args.output/f'{bank}.stratum_errors.parquet',args.output/f'{bank}.scores.json']
        receipt={'schema':SCHEMA,'status':'complete','bank':bank,'input_sha256':admission['input_sha256'],
                 'bank_identity':after,'protocol_sha256':PROTOCOL_SHA256,'source_sha256':sources,
                 'selected_payload_sha256':payload_sha,
                 'outputs':output_hashes(outputs),'aggregation':stats,'wall_seconds':time.monotonic()-started,
                 'cpu_seconds':time.process_time()-cpu,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 'native_metric':'squared Euclidean error divided by actual native dimension',
                 'claim_scope':'blocked fit-track territory development; no independent-campaign or national-area inference'}
        done.write_text(json.dumps(receipt,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
