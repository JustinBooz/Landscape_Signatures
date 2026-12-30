"""Finite development-panel instrument sensitivity, using retained measurements.

No fresh confirmation, significance test, family ranking or yaw-invariance gate.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import resource
import time
from pathlib import Path

import numpy as np

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
PANEL = BASE/'panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt'
OUT = BASE/'broadening_B_20261230/measurements'
ROLLS = [0, 38, 132, 264, 528]
LAYERS = [6, 12, 18, 24]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def roster():
    m = json.loads((PANEL/'input_manifest.json').read_text())
    src = json.loads(Path(m['source_manifest']['path']).read_text())
    groups, meta, inputs = {}, {}, []
    for binding in src['source_inputs']:
        p = Path(binding['path'])
        if 'graphs' not in p.parts and 'selection' not in p.name:
            continue
        assert sha(p) == binding['sha256']
        d = json.loads(p.read_text()); inputs.append(binding)
        for row in d.get('roster', []):
            groups[row['id']] = row
        for q in d.get('quartets', []):
            meta[q['quartet_id']] = q
    rows = []
    for q in m['first_12_quartets_lexical']:
        qid = q['quartet_id']; a,b = groups[qid+':0'],groups[qid+':1']
        assert q['keys'] == [a['a'],a['b'],b['a'],b['b']]
        assert a['stl_type'] == b['stl_type']
        assert a['month_a'] == b['month_a'] and a['month_b'] == b['month_b']
        row = meta[qid]
        rows.append({'quartet_id':qid, 'keys':q['keys'], 'type':a['stl_type'],
                     'separation_m':row['distance_m'],
                     'repeat_offsets_m':row['repeat_offsets_m'],
                     'recorded_datepair':row['datepair'],
                     'local_dependency_component':a['dependency_component'],
                     'acquisition_sequence_pair':a.get('acquisition_sequence_pair')})
    assert len(rows) == 12 and len(m['capture_order']) == 48
    return m,rows,inputs


def visual():
    started=time.monotonic(); m,groups,inputs=roster()
    OUT.mkdir(parents=True, exist_ok=True)
    run=json.loads((PANEL/'full_12_quartets/run.json').read_text())
    assert run['completed_captures']==48 and run['input_manifest']['sha256']==sha(PANEL/'input_manifest.json')
    vectors={'teacher_global':[], 'biel_pool':[]}
    for layer in LAYERS:
        vectors['attention_'+str(layer)]=[]
    provenance=[]; raw_bytes=0
    for key in m['capture_order']:
        stem=hashlib.sha256(key.encode()).hexdigest()[:24]
        p=PANEL/'full_12_quartets'/(stem+'.npz')
        sidepath=p.with_suffix('.json'); side=json.loads(sidepath.read_text())
        assert side['capture_key']==key and side['roll_px']==ROLLS
        assert p.stat().st_size==side['feature_bytes'] and side['version_key']==run['version_key']
        assert side['rgb_sha256_rows']==[x['rgb_sha256'] for x in m['items'] if x['capture_key']==key]
        # Full unchanged-file hashes are checked by the concurrent scorer, not repeated here.
        provenance.append({'capture_key':key, 'feature':str(p), 'expected_sha256':side['feature_sha256'],
                           'signature':[p.stat().st_size,p.stat().st_mtime_ns], 'sidecar_sha256':sha(sidepath)})
        with np.load(p, allow_pickle=False) as z:
            glob=z['global']; ids=z['biel_atom_ids']; val=z['biel_atom_values']
            att=z['attention_patch_key_mass']
            assert glob.shape==(5,2048) and att.shape==(5,4,2178)
            assert ids.shape==val.shape and ids.shape[0]==5
            assert np.isfinite(glob).all() and np.isfinite(val).all() and np.isfinite(att).all()
            assert np.max(np.abs(att.sum(-1)-1))<1e-5
            pooled=[]
            for i in range(5):
                ix=ids[i].ravel().astype(np.int64); v=val[i].ravel().astype(np.float64)
                keep=(ix>=0)&(v>0); assert np.all(ix[keep]<32768)
                pooled.append(np.bincount(ix[keep], weights=v[keep], minlength=32768))
            vectors['teacher_global'].append(glob)
            vectors['biel_pool'].append(np.stack(pooled))
            for j,layer in enumerate(LAYERS):vectors['attention_'+str(layer)].append(att[:,j])
            raw_bytes += sum(x.nbytes for x in (glob,ids,val,att))
    vectors={k:np.asarray(v,np.float64) for k,v in vectors.items()}
    np.savez(OUT/'visual_vectors.npz',**vectors)
    save(OUT/'visual_input_receipt.json',{'manifest':str(PANEL/'input_manifest.json'),
         'manifest_sha256':sha(PANEL/'input_manifest.json'),'source_run_sha256':sha(PANEL/'full_12_quartets/run.json'),
         'features':provenance,'hash_policy':'Reuse original producer hashes; full current file verification delegated to hq_scoring. These current signatures bound to extracted arrays.',
         'capture_order':m['capture_order'],'quartets':groups,'role_inputs':inputs,
         'loaded_array_bytes':raw_bytes,'output_bytes':(OUT/'visual_vectors.npz').stat().st_size,
         'wall_seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})


def sq(a,b):
    delta=a-b
    return float(np.sum(delta*delta,dtype=np.float64))


def analyze(score_path=None):
    started=time.monotonic(); info=json.loads((OUT/'visual_input_receipt.json').read_text())
    keys=info['capture_order']; index={k:i for i,k in enumerate(keys)}
    with np.load(OUT/'visual_vectors.npz',allow_pickle=False) as z:
        vectors={k:z[k] for k in z.files}
    valid={k:np.ones((48,5),bool) for k in vectors}
    for layer in LAYERS:
        name='attention_'+str(layer)
        vectors[name+'_vertical']=vectors[name].reshape(48,5,33,66).sum(-1)
        valid[name+'_vertical']=valid[name].copy()
    hq_receipt=None; support=[]; metric_identity=None
    if score_path:
        from panorama_family_heading_analyze import recovered_blocks
        d=json.loads(Path(score_path).read_text())
        assert set(d['captures'])==set(keys)
        blocks,hq_receipt=recovered_blocks(d)
        for name,dim in [('national_profile',2112),('H',2048),('Q',64)]:
            vectors[name]=np.zeros((48,5,dim),np.float64);valid[name]=np.zeros((48,5),bool)
        for ci,key in enumerate(keys):
            rows=d['captures'][key];assert len(rows)==5
            for ri,row in enumerate(rows):
                assert row['roll_px']==ROLLS[ri]
                support.append({'capture_key':key,'roll_px':ROLLS[ri],'status':row['status'],
                                'n_usable':row['n_usable'],'bits':row['support']['usable_bits_hex']})
                if row['status']=='complete':
                    h,q=blocks[key,ri]
                    for name,val in [('national_profile',row['scores']),('H',h),('Q',q)]:
                        vectors[name][ci,ri]=val;valid[name][ci,ri]=True
        errors=[]
        for ci in range(48):
            for a,b in itertools.combinations(range(5),2):
                if valid['H'][ci,a] and valid['H'][ci,b]:
                    z=sq(vectors['national_profile'][ci,a],vectors['national_profile'][ci,b])
                    hq=sq(vectors['H'][ci,a],vectors['H'][ci,b])+sq(vectors['Q'][ci,a],vectors['Q'][ci,b])
                    errors.append(abs(z-hq))
        metric_identity={'checks':len(errors),'max_absolute_squared_distance_error':max(errors,default=None)}
        assert not errors or max(errors)<1e-7
        np.savez(OUT/'hq_vectors.npz',H=vectors['H'],Q=vectors['Q'],national_profile=vectors['national_profile'],valid=valid['H'])
    results=[]
    for name,values in vectors.items():
        for normalization in ['stored','unit_norm']:
            norm=np.linalg.norm(values,axis=-1)
            usable=valid[name] & np.isfinite(values).all(-1)
            x=values
            if normalization=='unit_norm':
                usable=usable & (norm>1e-12)
                x=values/np.maximum(norm[...,None],1e-12)
            per=[]
            for q in info['quartets']:
                idx=[index[k] for k in q['keys']];v=x[idx];ok=usable[idx]
                # All-roll ranges are contextual baselines, not optimized registration.
                across=[];repeat=[]
                for a,b in itertools.product(range(5),repeat=2):
                    if ok[0,a] and ok[2,b] and ok[1,a] and ok[3,b]:
                        across.append((sq(v[0,a],v[2,b])+sq(v[1,a],v[3,b]))/2)
                    if ok[0,a] and ok[1,b] and ok[2,a] and ok[3,b]:
                        repeat.append((sq(v[0,a],v[1,b])+sq(v[2,a],v[3,b]))/2)
                shifts=[]
                for a,b in itertools.combinations(range(5),2):
                    if not ok[:,[a,b]].all():continue
                    numerator=float(np.mean([sq(v[c,a],v[c,b]) for c in range(4)]))
                    denominator=(sq(v[0,a],v[2,a])+sq(v[1,a],v[3,a]))/2
                    row={'reference_roll_px':ROLLS[a],'target_roll_px':ROLLS[b],
                         'circular_offset_px':min(ROLLS[b]-ROLLS[a],1056-(ROLLS[b]-ROLLS[a])),
                         'patch_phase_offset_px':(ROLLS[b]-ROLLS[a])%16,
                         'same_image_displacement':numerator,'between_place_reference':denominator,
                         'same_place_cross_visit_reference':(sq(v[0,a],v[1,a])+sq(v[2,a],v[3,a]))/2,
                         'ratio':numerator/denominator if denominator>0 else None}
                    if name in ['attention_'+str(l) for l in LAYERS] and a==0 and b==4:
                        transported=np.roll(v[:,4].reshape(4,33,66),-33,axis=2).reshape(4,2178)
                        row['countertransport_displacement']=float(np.mean([sq(v[c,0],transported[c]) for c in range(4)]))
                        row['countertransport_ratio']=row['countertransport_displacement']/denominator if denominator>0 else None
                    shifts.append(row)
                per.append({'quartet_id':q['quartet_id'],'separation_m':q['separation_m'],
                            'between_place_all_roll_combinations':across,
                            'cross_visit_all_roll_combinations':repeat,'comparisons':shifts})
            summaries=[]
            for shift in ROLLS[1:]:
                rows=[c for q in per for c in q['comparisons'] if c['reference_roll_px']==0 and c['target_roll_px']==shift]
                n=sum(r['same_image_displacement'] for r in rows);den=sum(r['between_place_reference'] for r in rows)
                aggregate={'target_roll_px':shift,'quartets':len(rows),'numerator_sum':n,'denominator_sum':den,
                           'ratio_of_sums':n/den if den>0 else None,
                           'per_quartet_ratio_range':[min(r['ratio'] for r in rows if r['ratio'] is not None),max(r['ratio'] for r in rows if r['ratio'] is not None)] if any(r['ratio'] is not None for r in rows) else None}
                if rows and 'countertransport_displacement' in rows[0]:
                    aggregate['countertransport_ratio_of_sums']=sum(r['countertransport_displacement'] for r in rows)/den if den>0 else None
                summaries.append(aggregate)
            results.append({'family_measure':name,'normalization':normalization,'primary':summaries,'quartets':per})
    # Pooled sparse supports and shared-weight change, independent of normalized distance.
    sparse=[];a=vectors['biel_pool']
    for ci,key in enumerate(keys):
        for ri,shift in enumerate(ROLLS[1:],1):
            aa=a[ci,0]>0;bb=a[ci,ri]>0;both=aa&bb;union=aa|bb
            sparse.append({'capture_key':key,'roll_px':shift,'support_intersection':int(both.sum()),
                           'support_union':int(union.sum()),'jaccard':float(both.sum()/union.sum()) if union.any() else None,
                           'shared_weight_squared_change':sq(a[ci,0,both],a[ci,ri,both]),
                           'lost_weight_squared':float(np.sum(a[ci,0,aa&~bb]**2)),
                           'gained_weight_squared':float(np.sum(a[ci,ri,bb&~aa]**2))})
    save(OUT/('analysis_full.json' if score_path else 'analysis_visual.json'),{
        'schema':'broadening_B_instrument_distances_v1','status':'development_panel_descriptive',
        'protocol_sha256':sha(OUT.parent/'measurement_protocol.json'), 'visual_cache_sha256':sha(OUT/'visual_vectors.npz'),
        'national_scores_sha256':sha(score_path) if score_path else None,
        'results':results,'sparse_support':sparse,'national_support':support,'hq_recovery':hq_receipt,
        'full_vs_block_metric_identity':metric_identity,'quartet_role_order':'iA,iB,jA,jB',
        'limits':['No world-aligned between-place baseline; denominator contains unregistered orientation/capture differences.',
                  'All-roll min/mean/spread describe sampled coordinates, not a selected alignment or uncertainty interval.',
                  'Synthetic seam rolls change coordinates/position embeddings, not physical camera acquisition.',
                  'No universal comparison across families, pass threshold or independent-sample inference.',
                  'Attention maps use model-native token mass, not solid-angle weighting; vertical profiles discard azimuth.',
                  'Spatial relationships not measured; non180 shifts confound patch phase and yaw.'],
        'wall_seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    print(json.dumps({'family_measures':len(vectors),'score_path':str(score_path),'wall_seconds':time.monotonic()-started}))


def transport_analysis(path):
    """Compare separately re-scored, coordinate-restored rows with raw roll zero."""
    started = time.monotonic()
    info = json.loads((OUT/'visual_input_receipt.json').read_text())
    original = json.loads((OUT/'analysis_full.json').read_text())
    data = json.loads(Path(path).read_text())
    keys = info['capture_order']; index = {k:i for i,k in enumerate(keys)}
    assert set(data['captures']) == set(keys)
    assert data['raw_240_scores']['sha256'] == original['national_scores_sha256']
    recovery = original['hq_recovery']; axes = Path(recovery['axes_path'])
    assert sha(axes) == recovery['axes_sha256']
    with np.load(axes, allow_pickle=False) as z:
        V = z['scene_V']; mean = z['scene_mean']
    assert V.dtype == mean.dtype == np.float64
    records = [data['captures'][k] for k in keys]
    assert all(r['transported_status'] == 'complete' for r in records)
    scores = np.asarray([r['transported_scores'] for r in records], np.float64)
    assert scores.shape == (48,2112) and np.isfinite(scores).all()
    theta = scores @ V.T + mean
    roundtrip = float(np.max(np.abs((theta-mean) @ V - scores)))
    assert roundtrip < 1e-7
    transported = {'national_profile':scores,'H':theta[:,:2048],'Q':theta[:,2048:]}
    with np.load(OUT/'hq_vectors.npz', allow_pickle=False) as z:
        assert z['valid'].all()
        raw = {k:z[k] for k in transported}
    results = []
    for name,t in transported.items():
        for normalization in ['stored','unit_norm']:
            baseline = raw[name][:,0]; target = t
            if normalization == 'unit_norm':
                a,b = np.linalg.norm(baseline,axis=1),np.linalg.norm(t,axis=1)
                assert np.all(a>1e-12) and np.all(b>1e-12)
                baseline = baseline/a[:,None]; target = t/b[:,None]
            per = []
            for q in info['quartets']:
                idx = [index[k] for k in q['keys']]; v = baseline[idx]; w = target[idx]
                numerator = float(np.mean([sq(v[c],w[c]) for c in range(4)]))
                denominator = (sq(v[0],v[2])+sq(v[1],v[3]))/2
                per.append({'quartet_id':q['quartet_id'], 'numerator':numerator,
                            'denominator':denominator, 'ratio':numerator/denominator if denominator>0 else None})
            num = sum(x['numerator'] for x in per); den = sum(x['denominator'] for x in per)
            results.append({'family_measure':name,'normalization':normalization,
                            'numerator_sum':num,'denominator_sum':den,'ratio_of_sums':num/den if den>0 else None,
                            'per_quartet_ratio_range':[min(x['ratio'] for x in per),max(x['ratio'] for x in per)],
                            'quartets':per})
    err = [abs(sq(raw['national_profile'][i,0],scores[i])-sq(raw['H'][i,0],transported['H'][i])-sq(raw['Q'][i,0],transported['Q'][i])) for i in range(48)]
    assert max(err) < 1e-7
    np.savez(OUT/'transport_vectors.npz',**transported)
    save(OUT/'analysis_transport.json',{
        'schema':'broadening_B_restored_coordinates_v1','status':'development_panel_descriptive',
        'transport_scores_sha256':sha(path), 'raw_analysis_sha256':sha(OUT/'analysis_full.json'),
        'axes_sha256':sha(axes),'results':results,'roundtrip_max_abs_error':roundtrip,
        'metric_identity_checks':48,'metric_identity_max_abs_error':max(err),
        'support':[{'capture_key':k,'raw_180_bits':data['captures'][k]['raw_usable_bits_hex'],
                    'restored_bits':data['captures'][k]['transported_support']['usable_bits_hex'],
                    'restored_n_usable':data['captures'][k]['transported_n_usable']} for k in keys],
        'limits':['Known permutation of post-encoding region codes and norms, not real-repeat alignment.',
                  'Fresh masks and original joint H/Q fit; residual includes feature/context/support response.',
                  'Same unregistered between-place denominator as primary raw score comparison; not a landscape-error fraction.'],
        'wall_seconds':time.monotonic()-started,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    print(json.dumps({r['family_measure']+'/'+r['normalization']:r['ratio_of_sums'] for r in results}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--build-visual',action='store_true');parser.add_argument('--scores',type=Path)
    parser.add_argument('--transport-scores',type=Path)
    args=parser.parse_args()
    if args.transport_scores:
        transport_analysis(args.transport_scores)
    else:
        if args.build_visual:visual()
        analyze(args.scores)
