"""Frozen Task 3 descriptive native panorama repeat contrasts.

Only Task 2's selected rows are read.  ``prepare`` binds source, roster and
bank stat/shape contracts before feature access; ``run`` requires that binding.
No fitted transformation, interval, p value, or GPU operation is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

ROOT = Path('/home/jubooz/landscape_signatures')
ROSTER = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task3_native_repeat_20261229')
PROTOCOL = ROOT / 'v2/task2_panorama_protocol_20261229.json'
STEP3_PROTOCOL = ROOT / 'v2/task3_native_repeat_protocol_20261229.json'
INVENTORY = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_scene_bank_bindings_20261228/inventory.json')
SOURCE = Path(__file__).resolve()
ENC = {'7b':'7b_v2','aim':'aim_v2','vjepa2':'vjepa2_v2'}
SLOTS = {'0_180|img1','0_180|img2','90_270|img1','90_270|img2'}
MAX_METADATA_BYTES = 32 * 1024**2
MAX_FEATURE_BYTES = 512 * 1024**2
MAX_OUTPUT_BYTES = 64 * 1024**2


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def small_bytes(path, cap=MAX_METADATA_BYTES):
    size = path.stat().st_size
    require(size <= cap, f'oversize metadata: {path}: {size}')
    return path.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(small_bytes(path))


def load_jsonl(path):
    return [json.loads(line) for line in small_bytes(path).splitlines()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def file_binding(path):
    st = path.stat()
    return {'path':str(path), 'device':st.st_dev, 'inode':st.st_ino,
            'bytes':st.st_size, 'mtime_ns':st.st_mtime_ns}


def read_metadata():
    files = ['roster.jsonl','common_view_manifest.jsonl','contrast_graph.jsonl',
             'strata.jsonl','summary.json','receipt.json']
    require(sum((ROSTER / f).stat().st_size for f in files) + PROTOCOL.stat().st_size
            + STEP3_PROTOCOL.stat().st_size + INVENTORY.stat().st_size
            + SOURCE.stat().st_size < MAX_METADATA_BYTES,
            'metadata budget forecast exceeded')
    receipt = load_json(ROSTER/'receipt.json')
    hashes = {f:sha(small_bytes(ROSTER/f)) for f in files if f != 'receipt.json'}
    for f, rec in receipt['outputs'].items():
        if f in hashes:
            require(hashes[f] == rec['sha256'], f'Task 2 hash drift: {f}')
    protocol_hash = sha(small_bytes(PROTOCOL))
    require(protocol_hash == load_json(ROSTER/'summary.json')['protocol_sha256'],
            'Task 2 protocol drift')
    roster = load_jsonl(ROSTER/'roster.jsonl')
    views = load_jsonl(ROSTER/'common_view_manifest.jsonl')
    edges = load_jsonl(ROSTER/'contrast_graph.jsonl')
    strata = load_jsonl(ROSTER/'strata.jsonl')
    require(len(roster)==335 and len(views)==670 and len(edges)==135, 'frozen counts drift')
    places = {r['place_id']:r for r in roster}
    captures = {v['capture_id']:v for v in views}
    require(len(places)==335 and len(captures)==670, 'duplicate place/capture')
    expected_captures = {r[k] for r in roster for k in ('id_A','id_B')}
    require(set(captures)==expected_captures, 'capture manifest mismatch')
    for v in views:
        require(len(v['views'])==4 and {x['view_slot'] for x in v['views']}==SLOTS,
                'four-view geometry mismatch')
        for x in v['views']:
            for enc in ENC:
                b = x['banks'][enc]
                require(b['image_uid']==x['image_uid'], 'UID bank mismatch')
    seen = set()
    for i,e in enumerate(edges):
        require(e['contrast_id']==i and e['place_1'] in places and e['place_2'] in places,
                'contrast graph mismatch')
        require(e['place_1'] not in seen and e['place_2'] not in seen,
                'contrasts not disjoint')
        require(e['type']==places[e['place_1']]['type']==places[e['place_2']]['type'],
                'contrast type mismatch')
        seen.update((e['place_1'],e['place_2']))
    inventory = load_json(INVENTORY)
    bank = {}
    selected_indices = {}
    for enc, variant in ENC.items():
        record = next(x for x in inventory['variants'] if x['variant']==variant)
        shape = record['shape_sidecar']['content']
        require(shape['dtype']=='float16' and shape['complete'] is True,
                'bank dtype/completion mismatch')
        require(len(shape['shape'])==2 and shape['shape'][1]==record['shape_expected_dim'],
                'bank shape mismatch')
        mmap_path = Path(record['paths']['mmap']['path'])
        sidecar_path = Path(record['paths']['shape_sidecar']['path'])
        manifest_path = Path(record['paths']['manifest']['path'])
        marker_path = Path(record['paths']['alignment_marker']['path'])
        require(file_binding(mmap_path)==record['paths']['mmap'], 'bank mmap stat drift')
        require(file_binding(sidecar_path)==record['paths']['shape_sidecar'], 'shape sidecar stat drift')
        require(file_binding(manifest_path)==record['paths']['manifest'], 'native manifest stat drift')
        require(file_binding(marker_path)==record['paths']['alignment_marker'], 'alignment marker stat drift')
        require(sha(small_bytes(marker_path))==record['marker']['sha256'],
                'alignment marker hash drift')
        require(sha(small_bytes(sidecar_path))==record['shape_sidecar']['sha256'],
                'shape sidecar hash drift')
        require(load_json(sidecar_path)==shape, 'shape sidecar content drift')
        require(mmap_path.stat().st_size==math.prod(shape['shape'])*2, 'mmap byte/shape mismatch')
        idx=[x['banks'][enc]['global_index'] for v in views for x in v['views']]
        require(len(idx)==2680 and len(set(idx))==2680, 'selected rows duplicate')
        require(all(isinstance(i,int) and 0<=i<shape['shape'][0] for i in idx),
                'selected index out of range')
        selected_indices[enc]=idx
        bank[enc]={'mmap':file_binding(mmap_path),'shape_sidecar':file_binding(sidecar_path),
                   'manifest':file_binding(manifest_path),
                   'alignment_marker':file_binding(marker_path),
                   'alignment_marker_sha256':record['marker']['sha256'],
                   'shape_sha256':record['shape_sidecar']['sha256'],'shape':shape['shape'],
                   'dtype':shape['dtype'], 'variant':variant,
                   'selected_rows':len(idx),'selected_row_bytes':len(idx)*shape['shape'][1]*2,
                   'selected_index_sha256':sha(json.dumps(idx,separators=(',',':')).encode())}
    return roster, views, edges, strata, places, captures, hashes, protocol_hash, bank


def stratum_key(p):
    return (p['sequence_A'],p['sequence_B'],p['creator'],p['type'],
            tuple(p['camera_signature_A']),tuple(p['camera_signature_B']),
            tuple(tuple(x) for x in p['view_geometry_signature']))


def evaluate(edges, places, x, participating_counts, permutation=None):
    rows=[]
    for e in edges:
        i,j=e['place_1'],e['place_2']
        pi,pj=places[i],places[j]
        require(stratum_key(pi)==stratum_key(pj), 'contrast crosses frozen stratum')
        require(pi['component_id']==pj['component_id'], 'contrast crosses component')
        ai,aj=x[pi['id_A']],x[pj['id_A']]
        bi=x[places[permutation[i]]['id_B']] if permutation else x[pi['id_B']]
        bj=x[places[permutation[j]]['id_B']] if permutation else x[pj['id_B']]
        a=ai-aj; b=bi-bj
        c=float(np.dot(a,b)); d=float(0.5*(np.dot(a,a)+np.dot(b,b)))
        E=float(0.5*(np.dot(ai,ai)+np.dot(aj,aj)+np.dot(bi,bi)+np.dot(bj,bj)))
        require(all(math.isfinite(z) for z in (c,d,E)) and d>=0 and E>=0,
                'nonfinite contrast')
        tol=128*np.finfo(np.float64).eps*E
        require(abs(c)<=d+tol, 'Cauchy bound failure')
        rows.append({'contrast_id':e['contrast_id'],'place_1':i,'place_2':j,
                     'type':e['type'],'creator':pi['creator'],
                     'component_id':pi['component_id'],'C':c,'D':d,'E':E,
                     'panel_touched':bool(pi['panel_A'] or pi['panel_B'] or
                                          pj['panel_A'] or pj['panel_B']),
                     'dev_sample_touched':bool(pi['dev_sample_A'] or pi['dev_sample_B'] or
                                               pj['dev_sample_A'] or pj['dev_sample_B']),
                     'participating_places_in_stratum':participating_counts[stratum_key(pi)]})
    return rows


def ratio(rows):
    c=math.fsum(r['C'] for r in rows)
    d=math.fsum(r['D'] for r in rows)
    E=math.fsum(r['E'] for r in rows)
    threshold=128*np.finfo(np.float64).eps*E
    require(abs(c)<=d+threshold, 'pooled Cauchy bound failure')
    if not rows or d <= threshold:
        return {'n':len(rows),'sum_C':c,'sum_D':d,'sum_E':E,
                'nearzero_threshold':threshold,'alignment':None,
                'status':'unsupported_near_zero_denominator' if rows else 'empty'}
    return {'n':len(rows),'sum_C':c,'sum_D':d,'sum_E':E,
            'nearzero_threshold':threshold,'alignment':c/d,'status':'supported'}


def summaries(rows, include_sensitivities=True):
    out={'pooled':ratio(rows)}
    for group in ('type','creator','component_id'):
        vals=sorted({r[group] for r in rows},key=str)
        out['by_'+group]={str(v):ratio([r for r in rows if r[group]==v])
                          for v in vals}
    components=sorted({r['component_id'] for r in rows})
    out['leave_one_component_out']={str(v):ratio([r for r in rows if r['component_id']!=v])
                                    for v in components}
    if not include_sensitivities:
        return out
    known=[r for r in rows if places_by_id_global[r['place_1']]['known_hardware']
           and places_by_id_global[r['place_2']]['known_hardware']]
    out['known_hardware']={'status':'unavailable_no_known_make_model' if not known else 'available',
                           'ratio':ratio(known)}
    out['sensitivity_raw_only']={
        'exclude_panel_touched':ratio([r for r in rows if not r['panel_touched']]),
        'exclude_dev_sample_touched':ratio([r for r in rows if not r['dev_sample_touched']]),
        'exclude_panel_or_dev_touched':ratio([r for r in rows if not
                                              (r['panel_touched'] or r['dev_sample_touched'])]),
        'strata_two_participating_places':ratio([r for r in rows if
                                                 r['participating_places_in_stratum']==2]),
        'strata_at_least_four_participating_places':ratio([r for r in rows if
                                                          r['participating_places_in_stratum']>=4])}
    return out


def permutation_diagnostic(permuted_summaries):
    """Descriptive empirical distribution, never a p value or population CI."""
    def walk(path, items):
        if not isinstance(items[0],dict):
            require(all(x==items[0] for x in items), f'permutation status drift at {path}')
            return items[0]
        if isinstance(items[0],dict) and 'alignment' not in items[0]:
            return {str(k):walk(path+[str(k)],[x[k] for x in items]) for k in items[0]}
        if isinstance(items[0],dict) and 'alignment' in items[0]:
            values=[x['alignment'] for x in items]
            supported=[v for v in values if v is not None]
            return {'ratios':values,'supported':len(supported),
                    'unsupported':len(values)-len(supported),
                    'mean':float(np.mean(supported)) if supported else None,
                    'median':float(np.median(supported)) if supported else None,
                    'central_95_percent_empirical_range':[
                        float(np.quantile(supported,0.025)),float(np.quantile(supported,0.975))]
                        if supported else None,
                    'inference':'descriptive correspondence diagnostic; not population CI'}
        raise RuntimeError(f'unexpected permutation summary at {path}')
    return walk([],permuted_summaries)


def emit_effect_table_and_figure(results):
    """Use retained summaries only; never revisit a bank for presentation."""
    table=[]
    for enc in ENC:
        result=results[enc]
        observed=result['summary']['pooled']
        control=result['permutation_diagnostic']['pooled']
        lohi=control['central_95_percent_empirical_range'] or [None,None]
        table.append({'encoder':enc,'contrasts':observed['n'],
                      'observed_alignment':observed['alignment'],
                      'observed_sum_C':observed['sum_C'],
                      'observed_sum_D':observed['sum_D'],
                      'shuffled_mean':control['mean'],'shuffled_median':control['median'],
                      'shuffled_empirical_2p5':lohi[0],
                      'shuffled_empirical_97p5':lohi[1],
                      'shuffled_supported':control['supported'],
                      'shuffled_unsupported':control['unsupported']})
    json_path=OUT/'effect_control_table.json'
    write_json(json_path,{'schema':'task3_effect_control_table/1',
                          'inference':'descriptive only; shuffled empirical range is not a population CI',
                          'rows':table})
    csv_path=OUT/'effect_control_table.csv'
    with csv_path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.2,4.5),dpi=160)
    for i,row in enumerate(table):
        lo,hi=row['shuffled_empirical_2p5'],row['shuffled_empirical_97p5']
        if lo is not None:
            ax.plot([lo,hi],[i,i],color='#65859a',linewidth=8,solid_capstyle='round',
                    label='Shuffled 2.5–97.5% empirical range' if i==0 else None,zorder=2)
            ax.scatter([row['shuffled_median']],[i],marker='|',s=200,color='#1a3d54',
                       label='Shuffled median' if i==0 else None,zorder=3)
        if row['observed_alignment'] is not None:
            ax.scatter([row['observed_alignment']],[i],s=90,marker='D',color='#ba4c3b',
                       label='Observed alignment' if i==0 else None,zorder=4)
    ax.set_yticks(range(3),['DINOv3-7B','AIM-7B','V-JEPA2'])
    ax.invert_yaxis()
    ax.axvline(0,color='#999999',linewidth=.8,zorder=0)
    ax.set_xlabel('sum C / sum D (dimensionless, within encoder)')
    ax.set_title('Native panorama repeat contrasts: 135 fixed disjoint pairs')
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.grid(axis='x',alpha=.2)
    fig.text(.5,.01,'Shuffled range is descriptive, not a confidence interval; spatial exchangeability unproven.',
             ha='center',fontsize=7)
    fig.tight_layout(rect=(0,.05,1,1))
    png=OUT/'pooled_alignment.png'; svg=OUT/'pooled_alignment.svg'
    fig.savefig(png,bbox_inches='tight'); fig.savefig(svg,bbox_inches='tight')
    plt.close(fig)
    return (json_path,csv_path,png,svg)


places_by_id_global={}


def prepare(args):
    roster, views, edges, strata, places, captures, hashes, protocol_hash, banks=read_metadata()
    feature_bytes=sum(b['selected_row_bytes'] for b in banks.values())
    require(feature_bytes <= MAX_FEATURE_BYTES, 'feature logical-read budget forecast exceeded')
    require(feature_bytes + 4*1024**2 < MAX_OUTPUT_BYTES, 'output budget forecast exceeded')
    config={'schema':'task3_native_repeat_preflight/1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'source_sha256':sha(small_bytes(SOURCE)),'protocol_sha256':protocol_hash,
            'step3_protocol_sha256':sha(small_bytes(STEP3_PROTOCOL)),
            'inventory_sha256':sha(small_bytes(INVENTORY)), 'task2_hashes':hashes,
            'banks':banks,'counts':{'places':len(roster),'captures':len(views),
                                   'view_rows_per_bank':len(views)*4,'contrasts':len(edges)},
            'forecast':{'feature_logical_read_bytes':feature_bytes,
                        'panorama_means_output_bytes':feature_bytes},
            'denominator_unsupported_if':'sum_D <= 128 * float64_epsilon * sum_E_on_actual_endpoints',
            'permutations':{'count':199,'seed':20261229,'rng':'numpy.random.Generator(PCG64)',
                            'scope':'whole B panoramas within exact frozen ordered sequence/type/signature stratum',
                            'descriptive_only':True},
            'limits':{'metadata_bytes':MAX_METADATA_BYTES,'feature_logical_bytes':MAX_FEATURE_BYTES,
                      'output_bytes':MAX_OUTPUT_BYTES,'cpu_seconds':180,'wall_seconds':300,
                      'rss_bytes':2*1024**3}}
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'preflight.json'
    require(not path.exists(), 'preflight already exists; do not overwrite frozen config')
    write_json(path,config)
    print(json.dumps({'preflight':str(path),'forecast':config['forecast'],'source_sha256':config['source_sha256']}))


def run(args):
    start=time.monotonic()
    config=load_json(OUT/'preflight.json')
    require(sha(small_bytes(SOURCE))==config['source_sha256'], 'source changed after preflight')
    require(not (OUT/'completion.json').exists(), 'run already completed')
    roster, views, edges, strata, places, captures, hashes, protocol_hash, banks=read_metadata()
    require(protocol_hash==config['protocol_sha256'] and hashes==config['task2_hashes']
            and banks==config['banks'] and sha(small_bytes(INVENTORY))==config['inventory_sha256']
            and sha(small_bytes(STEP3_PROTOCOL))==config['step3_protocol_sha256'],
            'frozen preflight binding drift')
    global places_by_id_global
    places_by_id_global=places
    require(config['denominator_unsupported_if']==
            'sum_D <= 128 * float64_epsilon * sum_E_on_actual_endpoints',
            'bad frozen zero rule')
    strata_map={}
    for p in roster:
        strata_map.setdefault(stratum_key(p),[]).append(p['place_id'])
    require(sum(len(x) for x in strata_map.values())==335, 'stratum map incomplete')
    for ids in strata_map.values():
        ids.sort()
    participating={}
    for e in edges:
        k=stratum_key(places[e['place_1']])
        participating.setdefault(k,set()).update((e['place_1'],e['place_2']))
    participating_counts={k:len(participating.get(k,set())) for k in strata_map}
    rng=np.random.Generator(np.random.PCG64(config['permutations']['seed']))
    permutations=[]
    for _ in range(config['permutations']['count']):
        mapping={}
        for key,ids in sorted(strata_map.items(),key=lambda kv:repr(kv[0])):
            shuffled=rng.permutation(len(ids))
            mapping.update({pid:ids[int(shuffled[k])] for k,pid in enumerate(ids)})
        permutations.append(mapping)
    permutation_path=OUT/'permutation_indices.json'
    write_json(permutation_path,{'seed':config['permutations']['seed'],
                                 'rng':config['permutations']['rng'],
                                 'place_ids_sorted_within_strata':True,
                                 'permutations':permutations})
    stratum_support=[]
    for key,ids in sorted(strata_map.items(),key=lambda kv:repr(kv[0])):
        n_contrasts=sum(stratum_key(places[e['place_1']])==key for e in edges)
        stratum_support.append({'key':repr(key),'places':len(ids),
                                'participating_places':participating_counts[key],
                                'contrasts':n_contrasts,'factorial_cardinality':str(math.factorial(len(ids))),
                                'two_place_sign_flip_only':len(ids)==2 and n_contrasts==1})
    write_json(OUT/'permutation_support.json',{'strata':stratum_support,
              'scope':'all 335 selected places; B panoramas exchanged only within exact frozen stratum',
              'spatial_exchangeability':'unproven'})
    feature_bytes=0
    support_path=OUT/'permutation_support.json'
    outputs={p.name:{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())}
             for p in (support_path,permutation_path)}
    results={}
    for enc in ENC:
        b=banks[enc]
        mmap=np.memmap(b['mmap']['path'],dtype=np.float16,mode='r',shape=tuple(b['shape']))
        means={}
        row_digest=hashlib.sha256()
        for v in views:
            indices=[x['banks'][enc]['global_index'] for x in v['views']]
            # Row-wise access avoids a full shard or bank copy; cast before arithmetic.
            four=[]
            for i in indices:
                row=np.array(mmap[i],copy=True)
                row_digest.update(row.tobytes(order='C'))
                four.append(row.astype(np.float64))
            means[v['capture_id']]=np.stack(four).mean(axis=0)
            feature_bytes += len(indices)*b['shape'][1]*2
        require(feature_bytes<=MAX_FEATURE_BYTES, 'feature logical-read budget exceeded')
        del mmap
        captures_sorted=sorted(means)
        mean_matrix=np.stack([means[i] for i in captures_sorted])
        mean_path=OUT/f'{enc}_panorama_means.npy'
        np.save(mean_path,mean_matrix,allow_pickle=False)
        rows=evaluate(edges,places,means,participating_counts)
        contrast_path=OUT/f'{enc}_contrasts.jsonl'
        contrast_path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        perm_stats=[]
        for mapping in permutations:
            prow=evaluate(edges,places,means,participating_counts,mapping)
            perm_stats.append(summaries(prow,include_sensitivities=False))
        result={'schema':'task3_native_repeat_encoder/1','encoder':enc,
                'capture_ids_in_means_row_order':captures_sorted,
                'summary':summaries(rows),
                'permutation_diagnostic':permutation_diagnostic(perm_stats),
                'permutation_status':'descriptive_correspondence_only; spatial exchangeability unproven',
                'nearzero_denominator_rule':config['denominator_unsupported_if'],
                'selected_row_bytes_sha256_manifest_order':row_digest.hexdigest(),
                'precision':'stored producer-normed float16; FP64 four-view means and arithmetic; no new normalization'}
        result_path=OUT/f'{enc}_summary.json'
        write_json(result_path,result)
        results[enc]=result
        outputs.update({p.name:{'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())}
                        for p in (mean_path,contrast_path,result_path)})
        require(sum(x['bytes'] for x in outputs.values())<=MAX_OUTPUT_BYTES,
                'output budget exceeded')
    for p in emit_effect_table_and_figure(results):
        outputs[p.name]={'bytes':p.stat().st_size,'sha256':sha(p.read_bytes())}
    require(sum(x['bytes'] for x in outputs.values())<=MAX_OUTPUT_BYTES,
            'output budget exceeded')
    elapsed=time.monotonic()-start
    _, _, _, _, _, _, post_hashes, post_protocol, post_banks=read_metadata()
    require(post_hashes==hashes and post_protocol==protocol_hash and post_banks==banks
            and sha(small_bytes(STEP3_PROTOCOL))==config['step3_protocol_sha256']
            and sha(small_bytes(SOURCE))==config['source_sha256'],
            'pre/post source binding drift')
    usage=resource.getrusage(resource.RUSAGE_SELF)
    complete={'schema':'task3_native_repeat_completion/1','status':'descriptive_native_outcomes',
              'source_sha256':config['source_sha256'],'preflight_sha256':sha(small_bytes(OUT/'preflight.json')),
              'outputs':outputs,'logical_feature_read_bytes':feature_bytes,
              'wall_seconds':elapsed,'cpu_seconds':usage.ru_utime+usage.ru_stime,
              'max_rss_bytes':usage.ru_maxrss*1024,
              'output_bytes':sum(x['bytes'] for x in outputs.values()),
              'limits':config['limits'],'inference_status':'descriptive_only',
              'author_checks':{'fixed_counts':True,'disjoint_graph':True,'exact_uid_manifest_binding':True,
                               'pre_post_bank_stats_and_marker_hashes':True,
                               'contrast_and_pooled_cauchy_bounds':True,
                               'denominator_rule_applied_per_summary':True,
                               'same_permutation_mappings_all_encoders':True,
                               'no_independent_numerical_review':True}}
    require(complete['cpu_seconds']<=180 and elapsed<=300 and complete['max_rss_bytes']<=2*1024**3,
            'runtime budget exceeded; no completion certification')
    write_json(OUT/'completion.json',complete)
    print(json.dumps({'completion':str(OUT/'completion.json'),'wall_seconds':elapsed,
                      'feature_bytes':feature_bytes,'output_bytes':complete['output_bytes']}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','run'])
    args=p.parse_args()
    if args.mode=='prepare': prepare(args)
    else: run(args)


if __name__=='__main__':
    main()
