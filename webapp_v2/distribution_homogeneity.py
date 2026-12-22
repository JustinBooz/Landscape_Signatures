"""Publish the distribution metric using the verified original capture geography."""
from pathlib import Path
import copy, json, shutil
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from homogeneity_field import package_homogeneity_field as legacy_package, write_gzip, sha, MODEL, ROWS

SOURCE = Path('/media/jubooz/DISK_4/distribution_recurrence_20261012')
METRIC = 'distribution-kernel-separated-destinations-v1'

def package_homogeneity_field(stage, source=SOURCE):
    stage, source = Path(stage), Path(source)
    proof = json.loads((source/'DISTRIBUTION_RECURRENCE.json').read_text())
    assert proof.get('complete') is True and proof['model'] == MODEL
    for name in ('cells.parquet','recurrence_distribution.npz','support.npz'):
        assert sha(source/name)==proof['files'][name]['sha256'],name
    review=json.loads((source/'INDEPENDENT_REVIEW.json').read_text())
    assert review['numerical_checks_passed'] is True
    assert review['recurrence_sha256']==sha(source/'recurrence_distribution.npz')
    assert review['core_proof_sha256']==sha(source/'DISTRIBUTION_RECURRENCE.json')
    for name,record in review['bindings'].items():
        assert record['sha256']==sha(source/name),name
    target = stage/'atlas/homogeneity_field'
    if not (target/'HOMOGENEITY_FIELD.json').exists():
        legacy_package(stage)
    original = json.loads((target/'HOMOGENEITY_FIELD.json').read_text())
    assert original['model'] == MODEL and original['rows'] == ROWS
    assert original['axis_field']['sha256'] == sha(stage/'atlas/axis_field/AXIS_FIELD.json')
    if original['schema'] == 'homogeneity-field-v1':
        archive = stage/'atlas/metric_archive/mean_profile'
        archive.mkdir(parents=True, exist_ok=True)
        for path in target.iterdir():
            if path.is_file(): shutil.copy2(path, archive/path.name)
    manifest = copy.deepcopy(original)
    frame = pd.read_parquet(source/'cells.parquet', columns=manifest['cells']['columns'])
    import gzip
    assert np.array_equal(frame.to_numpy(dtype='<f4'), np.frombuffer(gzip.decompress((target/'cells.bin.gz').read_bytes()),dtype='<f4').reshape(ROWS,12))
    data = np.load(source/'recurrence_distribution.npz')
    assert data['radii'].tolist() == manifest['radii_m'] and data['neighbor_ranks'].tolist() == manifest['neighbor_ranks']
    d = data['distance'].astype('<f4'); a = data['analogue'].astype('<u4'); cross = data['cross_family_distance'].astype('<f4')
    assert d.shape == a.shape == cross.shape == (ROWS,4,3)
    h = np.full(d.shape,np.nan,dtype='<f4')
    for r in range(4):
        for k in range(3):
            valid = np.isfinite(d[:,r,k]); n = int(valid.sum())
            assert n > 1 and np.all(d[valid,r,k]>=0) and np.all(a[valid,r,k]<ROWS)
            h[valid,r,k] = 100*(1-(rankdata(d[valid,r,k],method='average')-1)/(n-1))
            match=a[valid,r,k]; xy=frame[['e','n']].to_numpy()
            assert np.all(np.linalg.norm(xy[valid]-xy[match],axis=1)>=data['radii'][r])
    raw=bytearray(); layout={}
    for name, value in [('distance',d),('analogue',a),('cross_distance',cross),('homogeneity',h)]:
        layout[name]={'offset':len(raw),'dtype':value.dtype.str,'shape':list(value.shape)};raw.extend(value.tobytes())
    record=write_gzip(target,'metrics.bin.gz',bytes(raw));record['layout']=layout
    support=np.load(source/'support.npz'); support_layout={}; raw=bytearray()
    for name in ('capture_count','group_count','verified_group_count','verified_capture_count','split_count','split_distance','dominant_family','family_count'):
        if name not in support: continue
        value=np.asarray(support[name],dtype='<f4'); assert value.shape[0]==ROWS
        support_layout[name]={'offset':len(raw),'dtype':'<f4','shape':list(value.shape)};raw.extend(value.tobytes())
    assert 'split_distance' in support_layout
    support_record=write_gzip(target,'replication.bin.gz',bytes(raw));support_record['layout']=support_layout
    evidence={}
    for name in ('APPROXIMATION_EVIDENCE.json','INDEPENDENT_REVIEW.json','DESTINATION_SPACING_SENSITIVITY.json','SYNTHETIC.json'):
        if (source/name).exists():
            shutil.copy2(source/name,target/name)
            evidence[name]={'url':'/atlas/homogeneity_field/'+name,'sha256':sha(source/name)}
    assert all(name in evidence for name in ('APPROXIMATION_EVIDENCE.json','INDEPENDENT_REVIEW.json','DESTINATION_SPACING_SENSITIVITY.json'))
    manifest.update(schema='homogeneity-field-v2',evidence=evidence,metric_id=METRIC,metrics=record,replication=support_record,
        destination_separation_m=10000,metric_proof=proof,
        units={**original['units'],'distance':'Gaussian-kernel MMD between empirical capture-profile distributions, approximated with paired Fourier features',
            'cross_distance':'same distribution distance, different dominant registered source family'},
        explanations={
            'profile':'Equal-weight distribution of all recorded-capture profiles in each 500 m area; nonlinear features are calculated before area aggregation.',
            'homogeneity':'Reversed national midrank of distance to the selected geographically separated destination. Higher means closer recurring distributions of capture profiles.',
            'formula':'100 * (1 - (average rank of distance - 1)/(N_supported - 1)); rank separately for each radius and destination count among its nationally supported areas. Unsupported comparisons remain missing.',
            'reference':'Equal weight per supported national area. The reference remains fixed when the viewport changes; it can differ across comparison settings when support differs.',
            'uniqueness':'100 minus homogeneity; relative distinctiveness within this photographed corpus.',
            'rank':'First, fifth or twentieth destination, greedily selected in visual-distance order with centres at least 10 km apart.',
            'radius':'All selected destinations are at least the chosen distance from the query centre.',
            'separation':'The 10 km geographic thinning uses an existing dependence scale as a starting point; it does not certify independent places.',
            'support':'Registered supported acquisition groups are split as whole groups. Their distribution distance is replication evidence, not a confidence interval.',
            'cross_distance':'Matches require a different dominant source family. Mapillary ingestion streams are pooled as one family. Mixed sources can still overlap.',
            'limits':'Between-capture variation is preserved; profiles already average supported views within each capture. Sampling, season and source effects remain. No human-equivalence or historical-change claim.',
            'display':original['explanations']['display']},
        source_files={name:{'path':str(source/name),'sha256':sha(source/name)} for name in ('DISTRIBUTION_RECURRENCE.json','recurrence_distribution.npz','support.npz','cells.parquet')},
        packager_sha256=sha(__file__))
    manifest['checks']={'identical_original_area_order_and_support':True,'original_capture_geometry_binding_verified':True,
        'finite_ranked_distances_have_valid_distant_match_ids':True,'scientific_verification':proof.get('verification',proof.get('checks'))}
    (target/'HOMOGENEITY_FIELD.json').write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False))
    return manifest
