#!/usr/bin/env python3
"""Fixed 15-capture Apple Step 9T2 dense analysis adapter; no model inference.

The effect stages require a coordinator admission receipt. This script applies
the previously frozen native-7B regional geometry and exact 24-permutation
operator to a new, explicitly bound provider population. It never reads or
recomputes the Google outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

import step9_native7b_analysis as instrument


ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_second_provider_20261230')
POP=ROOT/'population/analysis_input.json'
EXTRACT=ROOT/'extraction'
OUT=ROOT/'analysis'
ADMISSION=ROOT/'admission.json'
VARIANTS=(*instrument.VARIANTS,'content')
FIELDS=instrument.FIELDS
DISTANCE_FIELDS=('same_place_cross_visit_distance','same_visit_between_place_distance',
                 'cross_visit_between_place_distance')
MAX_RSS_KIB=8*1024**2


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path,limit: int=1_048_576) -> dict:
    if path.stat().st_size>limit:raise ValueError(f'Named JSON read bound exceeded: {path}')
    return json.loads(path.read_bytes())


def encoded(value: object) -> bytes:
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def write_new(path: Path,raw: bytes) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()==raw:return
        raise FileExistsError(f'Refuse to replace checkpoint: {path}')
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as stream:stream.write(raw)
    os.replace(tmp,path)


def _population() -> tuple[dict,list[str],list[dict]]:
    pop=read_json(POP,1_048_576)
    if pop.get('schema')!='step9_second_provider_apple_analysis_input_v1' or pop.get('status')!='frozen':
        raise ValueError('Frozen Apple population schema/status differs')
    captures=pop['captures'];quartets=pop['quartets']
    ids=sorted(c['capture_id'] for c in captures)
    if len(ids)!=15 or len(set(ids))!=15 or len(quartets)!=26:
        raise ValueError('Exact 15/26 population differs')
    bycapture={c['capture_id']:c for c in captures}
    if (pop['count_semantics'].get('all_one_area')!='FRESH-STL03-A1' or
            pop['count_semantics'].get('all_one_STL_type')!=3 or
            any(c.get('stl_type')!=3 for c in captures)):
        raise ValueError('Frozen area/STL population differs')
    qids=set();pairs=set();components=set()
    for q in quartets:
        if q['quartet_id'] in qids:raise ValueError('Duplicate quartet ID')
        qids.add(q['quartet_id'])
        four=(q['ep'],q['eq'],q['lp'],q['lq'])
        if len(set(four))!=4 or not set(four)<=set(ids):
            raise ValueError('Quartet capture assignment differs')
        if q['ordered_datepair']!=['2021-08-31','2025-10-01']:
            raise ValueError('Frozen date-pair differs')
        if q['component_a']==q['component_b']:
            raise ValueError('Two places share a site component')
        if (any(bycapture[k]['capture_date'][:10]!='2021-08-31' for k in (q['ep'],q['eq'])) or
                any(bycapture[k]['capture_date'][:10]!='2025-10-01' for k in (q['lp'],q['lq'])) or
                bycapture[q['ep']]['site_component']!=q['component_a'] or
                bycapture[q['lp']]['site_component']!=q['component_a'] or
                bycapture[q['eq']]['site_component']!=q['component_b'] or
                bycapture[q['lq']]['site_component']!=q['component_b']):
            raise ValueError('Quartet date or component assignment differs')
        pairs.update((q['place_a'],q['place_b']))
        components.update((q['component_a'],q['component_b']))
    if len(pairs)!=11 or len(components)!=4:
        raise ValueError('Exact 11 repeat hypotheses/four site components differ')
    if {c['site_component'] for c in captures}!=components:
        raise ValueError('Capture component labels differ from quartets')
    return pop,ids,quartets


def _manifest(pop_ids: list[str]) -> tuple[dict,dict,list[dict]]:
    interface=read_json(EXTRACT/'interface.json')
    manifest=read_json(EXTRACT/'manifest.json',2*1024**2)
    if interface.get('status') not in ('planned_unrun','planned','frozen','complete'):
        raise ValueError('Extractor interface status differs')
    rows=manifest['rows']
    if len(rows)>120 or len(rows)%8:
        raise ValueError('Provider face slots must be complete captures from the frozen 120')
    bykey=defaultdict(set)
    paths=set()
    for r in rows:
        key=r['capture_key'];phase=r['phase_deg'];slot=r['slot']
        if key not in pop_ids or phase not in (0,45) or slot not in range(4):
            raise ValueError('Unexpected capture, phase or slot in extractor manifest')
        if (phase,slot) in bykey[key]:raise ValueError('Duplicate face slot')
        bykey[key].add((phase,slot))
        for name in ('regional_path','receipt_path'):
            if name not in r:raise ValueError(f'Extractor manifest lacks {name}')
        if r['regional_path'] in paths:raise ValueError('Duplicated regional path')
        paths.add(r['regional_path'])
    expected={(phase,slot) for phase in (0,45) for slot in range(4)}
    if any(v!=expected for v in bykey.values()):
        raise ValueError('Every retained capture requires four sectors at both phases')
    if interface['population']['rows_sha256']!=sha_file(EXTRACT/'manifest.json'):
        raise ValueError('Frozen extractor manifest digest differs')
    if interface['population']['face_count']!=len(rows) or interface['population']['capture_count']!=len(bykey):
        raise ValueError('Extractor interface population counts differ')
    return interface,manifest,rows


def _bindings() -> dict:
    return {'population_analysis_input_sha256':sha_file(POP),
        'extraction_interface_sha256':sha_file(EXTRACT/'interface.json'),
        'extraction_manifest_sha256':sha_file(EXTRACT/'manifest.json'),
        'extraction_run_receipt_sha256':sha_file(EXTRACT/'run_receipt.json'),
        'instrument_source_sha256':sha_file(Path(instrument.__file__)),
        'adapter_source_sha256':sha_file(Path(__file__))}


def _admitted() -> dict:
    admission=read_json(ADMISSION)
    if admission.get('status')!='admitted':raise ValueError('Coordinator admission absent')
    bindings=_bindings()
    for key in ('population_analysis_input_sha256','extraction_interface_sha256',
                'extraction_manifest_sha256','extraction_run_receipt_sha256'):
        if admission.get(key)!=bindings[key]:
            raise ValueError(f'Admission binding differs: {key}')
    if not isinstance(admission.get('geometry_receipt_sha256'),str) or len(admission['geometry_receipt_sha256'])!=64:
        raise ValueError('Qualified geometry receipt binding absent')
    geometry_path=Path(admission['geometry_receipt_path'])
    if not geometry_path.is_file() or sha_file(geometry_path)!=admission['geometry_receipt_sha256']:
        raise ValueError('Qualified geometry receipt digest differs')
    bindings['geometry_receipt_path']=str(geometry_path)
    bindings['geometry_receipt_sha256']=admission['geometry_receipt_sha256']
    bindings['admission_sha256']=sha_file(ADMISSION)
    done=read_json(EXTRACT/'run_receipt.json')
    manifest=read_json(EXTRACT/'manifest.json',2*1024**2)
    if done.get('status')!='complete' or done.get('face_count')!=len(manifest['rows']):
        raise ValueError('Complete manifest-sized extraction receipt required')
    return bindings


def preflight() -> None:
    """Metadata only; no new encoder effect or regional field read."""
    started=time.monotonic()
    pop,ids,quartets=_population()
    interface,manifest,rows=_manifest(ids)
    receipt=read_json(ROOT/'population/receipt.json')
    if receipt.get('status') not in ('metadata_bound','complete','frozen'):
        raise ValueError('Population receipt differs')
    files=[Path(r['regional_path']) for r in rows]
    exact_bytes=sum(p.stat().st_size for p in files) if all(p.is_file() for p in files) else None
    record={'schema':'step9_provider_analysis_preflight/1','status':'metadata_ready',
        'adapter_source_sha256':sha_file(Path(__file__)),
        'instrument_source_sha256':sha_file(Path(instrument.__file__)),
        'population_analysis_input_sha256':sha_file(POP),
        'population_receipt_sha256':sha_file(ROOT/'population/receipt.json'),
        'extraction_interface_sha256':sha_file(EXTRACT/'interface.json'),
        'extraction_manifest_sha256':sha_file(EXTRACT/'manifest.json'),
        'metadata_capture_count':len(ids),'metadata_quartet_count':len(quartets),
        'qualified_capture_count':len({r['capture_key'] for r in rows}),
        'qualified_quartet_count':sum(all(k in {r['capture_key'] for r in rows}
                                 for k in (q['ep'],q['eq'],q['lp'],q['lq'])) for q in quartets),
        'face_count':len(rows),
        'regional_read_forecast_bytes':exact_bytes if exact_bytes is not None else len(rows)*(128+64*4096*4),
        'regional_forecast_is_exact_stat':exact_bytes is not None,
        'metadata_bytes_read':POP.stat().st_size+(ROOT/'population/receipt.json').stat().st_size+
             (EXTRACT/'interface.json').stat().st_size+(EXTRACT/'manifest.json').stat().st_size,
        'elapsed_seconds':time.monotonic()-started,'random_seeds':'none'}
    write_new(OUT/'preflight.json',encoded(record))


def _frozen() -> tuple[dict,list[str],list[dict],list[dict],dict]:
    bindings=_admitted()
    pre=read_json(OUT/'preflight.json')
    for key in ('adapter_source_sha256','instrument_source_sha256',
                'population_analysis_input_sha256','extraction_interface_sha256',
                'extraction_manifest_sha256'):
        if pre.get(key)!=bindings[key]:raise ValueError(f'Preflight source/input changed: {key}')
    pop,ids,quartets=_population()
    _,_,rows=_manifest(ids)
    return pop,ids,quartets,rows,bindings


def build() -> None:
    """One regional-field read per face; creates 15 immutable capture blocks."""
    _,ids,_,rows,bindings=_frozen()
    if (OUT/'build_receipt.json').exists():raise FileExistsError('Completed build exists')
    bykey={(r['capture_key'],r['phase_deg'],r['slot']):r for r in rows}
    started=time.monotonic();bytes_read=0;receipt_bytes=0;block_bytes=0;records=[]
    directory=OUT/'blocks';directory.mkdir(parents=True,exist_ok=True)
    qualified_ids=sorted({r['capture_key'] for r in rows})
    for key in qualified_ids:
        ident=sha(key.encode());path=directory/(ident+'.npz');sidecar=directory/(ident+'.json')
        if path.exists() and sidecar.exists():
            record=read_json(sidecar,20_000)
            if (record['capture_key']!=key or record['block_sha256']!=sha_file(path)
                    or record['population_analysis_input_sha256']!=bindings['population_analysis_input_sha256']):
                raise ValueError('Existing partial capture block differs')
            records.append(record);continue
        if path.exists() or sidecar.exists():
            raise RuntimeError('Incomplete capture block needs diagnosed repair')
        fields=[];sources=[]
        for phase in (0,45):
            ring=[]
            for slot in range(4):
                row=bykey[(key,phase,slot)]
                rpath=Path(row['receipt_path']);fpath=Path(row['regional_path'])
                rec=read_json(rpath,20_000);receipt_bytes+=rpath.stat().st_size
                if (rec.get('status')!='complete' or rec.get('capture_key')!=key or
                    rec.get('phase_deg')!=phase or rec.get('slot')!=slot or
                    rec.get('interface_sha256')!=bindings['extraction_interface_sha256'] or
                    rec.get('source',{}).get('rgb_sha256')!=row['rgb_sha256'] or
                    (row.get('regional_sha256') is not None and
                     rec.get('regional_sha256')!=row['regional_sha256'])):
                    raise ValueError(f'Extractor face receipt differs: {rpath}')
                raw=fpath.read_bytes();bytes_read+=len(raw)
                if sha(raw)!=rec.get('regional_sha256'):
                    raise ValueError(f'Bound regional field hash differs: {fpath}')
                value=np.load(BytesIO(raw),allow_pickle=False)
                if value.shape!=(64,4096) or value.dtype!=np.float32 or not np.isfinite(value).all():
                    raise ValueError(f'Bound regional field shape/dtype/finite differs: {fpath}')
                ring.append(value)
                sources.append({'regional_path':str(fpath),'bytes':len(raw),'sha256':sha(raw),
                    'receipt_path':str(rpath),'receipt_sha256':sha_file(rpath),
                    'phase_deg':phase,'slot':slot})
            fields.append(np.stack(ring))
        block=instrument.block_from_fields(fields)
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**block);os.replace(tmp,path)
        record={'schema':'step9_provider_capture_block/1','capture_key':key,
            'block_path':str(path),'block_bytes':path.stat().st_size,'block_sha256':sha_file(path),
            'sources':sources,**bindings}
        write_new(sidecar,encoded(record));records.append(record)
        block_bytes+=path.stat().st_size+sidecar.stat().st_size
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>MAX_RSS_KIB:
            raise MemoryError('Provider build exceeded 8 GiB process RSS safeguard')
    write_new(OUT/'build_receipt.json',encoded({'schema':'step9_provider_build/1',
        'status':'complete','capture_count':len(records),'records':records,**bindings,
        'regional_bytes_read_this_invocation':bytes_read,
        'face_receipt_bytes_read_this_invocation':receipt_bytes,
        'block_bytes_written_this_invocation':block_bytes,
        'elapsed_seconds':time.monotonic()-started,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


def _aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {'quartet_count':0,'C':None,**{name:None for name in DISTANCE_FIELDS},
                'C_over_same_visit_between_place_distance':None}
    values={'C':float(np.mean([r['C'] for r in rows]))}
    for name in DISTANCE_FIELDS:
        values[name]=float(np.mean([r[name] for r in rows])) if rows[0][name] is not None else None
    den=values['same_visit_between_place_distance']
    values['C_over_same_visit_between_place_distance']=instrument.ratio(values['C'],den)
    return {'quartet_count':len(rows),**values}


def _pair_equal(rows: list[dict]) -> dict:
    bypair=defaultdict(list)
    for row in rows:
        bypair[row['place_a']].append(row);bypair[row['place_b']].append(row)
    if not bypair:
        return {'pair_hypothesis_count':0,'C':None,**{name:None for name in DISTANCE_FIELDS},
                'C_over_same_visit_between_place_distance':None}
    means=[_aggregate(values) for _,values in sorted(bypair.items())]
    out={'pair_hypothesis_count':len(means),'C':float(np.mean([m['C'] for m in means]))}
    for name in DISTANCE_FIELDS:
        out[name]=(float(np.mean([m[name] for m in means])) if means[0][name] is not None else None)
    out['C_over_same_visit_between_place_distance']=instrument.ratio(
        out['C'],out['same_visit_between_place_distance'])
    return out


def _summarize(rows: list[dict],captures: list[str],components: list[str]) -> dict:
    baseline=_aggregate(rows)
    leave_capture=[]
    for key in captures:
        subset=[r for r in rows if key not in (r['ep'],r['eq'],r['lp'],r['lq'])]
        leave_capture.append({'excluded_capture_id':key,**_aggregate(subset)})
    leave_component=[]
    for comp in components:
        subset=[r for r in rows if comp not in (r['component_a'],r['component_b'])]
        leave_component.append({'excluded_site_component_id':comp,**_aggregate(subset)})
    greedy=[r for r in rows if r['greedy_capture_disjoint']]
    return {'equal_quartet':baseline,'pair_hypothesis_equal':_pair_equal(rows),
        'frozen_greedy_capture_disjoint':_aggregate(greedy),
        'leave_one_capture_out':leave_capture,
        'leave_one_site_component_out':leave_component,
        'diagnostic_only':'Overlapping quartets and reused captures; deletion values are dependence sensitivities, not confidence intervals or independent replicates.'}


def test() -> None:
    """Source-only endpoint fixture; no Apple output or effect read."""
    captures=[f'c{i}' for i in range(15)]
    pairs=[f'p{i}' for i in range(11)]
    comps=[f'k{i}' for i in range(4)]
    rows=[]
    for i in range(26):
        rows.append({'quartet_id':f'q{i}','ep':captures[i%15],
            'eq':captures[(i+1)%15],'lp':captures[(i+2)%15],
            'lq':captures[(i+3)%15],'place_a':pairs[i%11],
            'place_b':pairs[(i+1)%11],'component_a':comps[i%4],
            'component_b':comps[(i+1)%4],
            'greedy_capture_disjoint':i in (0,1),'C':float(i-13),
            'same_place_cross_visit_distance':2.,
            'same_visit_between_place_distance':40.,
            'cross_visit_between_place_distance':6.})
    got=_summarize(rows,captures,comps)
    if (got['equal_quartet']['quartet_count']!=26 or
            got['equal_quartet']['C_over_same_visit_between_place_distance']!=-0.0125 or
            len(got['leave_one_capture_out'])!=15 or
            len(got['leave_one_site_component_out'])!=4 or
            got['frozen_greedy_capture_disjoint']['quartet_count']!=2 or
            got['pair_hypothesis_equal']['pair_hypothesis_count']!=11):
        raise AssertionError('Provider adapter deterministic aggregation fixture differs')
    print(json.dumps({'status':'passed','quartets':26,'capture_deletions':15,
        'component_deletions':4,'ratio':got['equal_quartet']['C_over_same_visit_between_place_distance']}))


def analyze() -> None:
    _,ids,quartets,_,bindings=_frozen()
    if (OUT/'result_receipt.json').exists():raise FileExistsError('Completed result exists')
    build_receipt=read_json(OUT/'build_receipt.json',1_048_576)
    if build_receipt.get('status')!='complete':
        raise ValueError('Complete qualified-capture block receipt required')
    for key in bindings:
        if build_receipt.get(key)!=bindings[key]:raise ValueError(f'Build binding differs: {key}')
    started=time.monotonic();blocks={};read_bytes=0
    for rec in build_receipt['records']:
        path=Path(rec['block_path']);raw=path.read_bytes();read_bytes+=len(raw)
        if len(raw)!=rec['block_bytes'] or sha(raw)!=rec['block_sha256']:
            raise ValueError('Capture block hash/size differs')
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            blocks[rec['capture_key']]={name:z[name] for name in z.files}
    qualified={r['capture_key'] for r in _manifest(ids)[2]}
    if set(blocks)!=qualified or build_receipt['capture_count']!=len(qualified):
        raise ValueError('Qualified capture block panel differs')
    kernels={};edge_rows=[];out_rows=[];summaries=[]
    def edge(a,b):
        key=tuple(sorted((a,b)))
        if key not in kernels:
            terms=instrument.kernel_terms(blocks[key[0]],blocks[key[1]])
            kernels[key]=terms;edge_rows.append({'capture_a':key[0],'capture_b':key[1],**terms})
        return kernels[key]
    comps=sorted({q[c] for q in quartets for c in ('component_a','component_b')})
    for variant in VARIANTS:
        for field in (FIELDS if variant!='content' else ('raw',)):
            kk=lambda a,b:edge(a,b)[variant]
            bucket=[]
            for q in quartets:
                if {q['ep'],q['eq'],q['lp'],q['lq']}<=qualified:
                    vals=instrument.statistics(kk,q['ep'],q['eq'],q['lp'],q['lq'],field)
                    row={'variant':variant,'field':field,**q,'measurement_status':'measured',**vals}
                    bucket.append(row)
                else:
                    missing=sorted({q['ep'],q['eq'],q['lp'],q['lq']}-qualified)
                    row={'variant':variant,'field':field,**q,'measurement_status':'unavailable_capture',
                         'unavailable_capture_ids':missing,'C':None,
                         **{name:None for name in DISTANCE_FIELDS}}
                out_rows.append(row)
            summaries.append({'variant':variant,'field':field,**_summarize(bucket,ids,comps)})
    if len(out_rows)!=26*13 or len(summaries)!=13:
        raise ValueError('All 26×13 fixed metric rows required')
    reuse=Counter(key for q in quartets for key in (q['ep'],q['eq'],q['lp'],q['lq']))
    pair_reuse=Counter(p for q in quartets for p in (q['place_a'],q['place_b']))
    component_pairs=Counter('|'.join(sorted((q['component_a'],q['component_b']))) for q in quartets)
    qualified_quartets=[q for q in quartets if {q['ep'],q['eq'],q['lp'],q['lq']}<=qualified]
    measured_reuse=Counter(key for q in qualified_quartets for key in (q['ep'],q['eq'],q['lp'],q['lq']))
    measured_pair_reuse=Counter(p for q in qualified_quartets for p in (q['place_a'],q['place_b']))
    edge_raw=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in edge_rows).encode()
    row_raw=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in out_rows).encode()
    write_new(OUT/'edge_kernels.jsonl',edge_raw)
    write_new(OUT/'quartet_rows.jsonl',row_raw)
    measured_quartets=sum({q['ep'],q['eq'],q['lp'],q['lq']}<=qualified for q in quartets)
    result={'schema':'step9_provider_analysis_results/1',
        'status':'descriptive' if measured_quartets else 'no_go_no_complete_quartet',**bindings,
        'edge_kernels':{'path':str(OUT/'edge_kernels.jsonl'),'sha256':sha(edge_raw),'count':len(edge_rows)},
        'quartet_rows':{'path':str(OUT/'quartet_rows.jsonl'),'sha256':sha(row_raw),'count':len(out_rows)},
        'metric_summaries':summaries,'population':{'metadata_capture_count':15,
            'qualified_capture_count':len(qualified),'metadata_quartet_count':26,
            'measured_quartet_count':measured_quartets,
            'repeat_pair_hypotheses':11,'site_components':4,'area_id':'FRESH-STL03-A1',
            'ordered_datepair':['2021-08-31','2025-10-01'],
            'capture_reuse_quartets':dict(sorted(reuse.items())),
            'repeat_pair_reuse_quartets':dict(sorted(pair_reuse.items())),
            'measured_capture_reuse_quartets':dict(sorted(measured_reuse.items())),
            'measured_repeat_pair_reuse_quartets':dict(sorted(measured_pair_reuse.items())),
            'component_pair_quartets':dict(sorted(component_pairs.items()))},
        'interpretation':'Fixed one-locality Apple descriptive provider check; dependent quartets, no p-values or confidence intervals; encoder/context and geometric projection remain measurement qualifications.',
        'resource_accounting':{'block_bytes_read_once':read_bytes,
            'edge_output_bytes':len(edge_raw),'quartet_output_bytes':len(row_raw),
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'elapsed_seconds':time.monotonic()-started}}
    write_new(OUT/'results.json',encoded(result))
    write_new(OUT/'result_receipt.json',encoded({'schema':'step9_provider_analysis_receipt/1',
        'status':'complete','result_sha256':sha_file(OUT/'results.json'),
        'edge_sha256':sha(edge_raw),'row_sha256':sha(row_raw),**bindings}))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('test','preflight','build','analyze'))
    operation=parser.parse_args().operation
    if operation=='test':test()
    elif operation=='preflight':preflight()
    elif operation=='build':build()
    else:analyze()


if __name__=='__main__':main()
