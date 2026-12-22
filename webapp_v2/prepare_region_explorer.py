"""Losslessly package completed regional hierarchies for the point atlas.

No regionalization is fitted here. Saved cuts and measured profile colours are
copied from the current-model campaign. The browser paints their membership at
actual capture positions; the analysis lattice remains explicit in the receipt.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import shutil
import struct

import numpy as np

SOURCE = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')
POINTS = Path('/media/jubooz/DISK_4/multilevel_point_field32_20261009')
CACHE = Path('/media/jubooz/DISK_4/multilevel_region_explorer_20261009')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
FROZEN_HANDOFF = SOURCE/'PRIMARY_COMPLETE_WEBSITE_HANDOFF.json'
FROZEN_HANDOFF_SHA256 = '681f2cfb097be22d8dceaed0f192959165261eced84e3a429b83da55f0abab7d'
PRIMARY_COMPLETION = SOURCE/'PRIMARY_DELIVERY_VERIFICATION_COMPLETE.json'
PRIMARY_COMPLETION_SHA256 = 'ca6d0d95f1185b3b88bff9d89630899e408aa446fee47d06964e1ed01fb10826'
DIAGNOSTIC_HANDOFF = SOURCE/'diagnostic_handoffs/DIAGNOSTIC_HANDOFF_20261010T084745Z.json'
DIAGNOSTIC_HANDOFF_SHA256 = '2b4f9299e5a9d35015607bfae041b12b4b88751ecc069d168b8d359ed4b6f3be'
CITY_FRAME_VERSION = 'city-centre-isotropic-contrast-v1'
DISPLAY_VERSION = 'smooth-chroma-hue-preserving-v1'
DISPLAY_RECIPE = {
    'version':DISPLAY_VERSION,
    'rule':'Using the fixed scope-centred coordinates z, L=0.68+0.12*tanh(z2/0.12), C=0.22*tanh(hypot(z0,z1)/0.06); retain atan2(z1,z0).',
    'gamut':'For out-of-gamut colours, reduce chroma by binary search while preserving hue and lightness. No RGB-channel clipping beyond floating-point roundoff.',
    'invariance':'Exactly the same smooth display rule for every K and support level; the national or city reference centre and gain remain fixed.',
    'limitation':'Colour expresses measured profile resemblance through a lossy three-coordinate projection. Nonlinear display contrast means colour distances are not numerical profile distances.',
    'lightness_range':[.56,.80],'chroma_soft_limit':.22,'chroma_transition':.06,
    'role':'Display contrast only; regional profiles, memberships, hierarchy and statistical results are unchanged.'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':')))
    temp.replace(path)


def compressed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as out:
        with gzip.GzipFile(filename='', fileobj=out, mode='wb', mtime=0) as f:
            f.write(data)
    temp.replace(path)


def city_colour_frame(scope, out):
    """One measured centre/gain for an entire city, frozen across all cuts."""
    reference = SOURCE/'regions'/scope/'adaptive_00030'
    receipt_path = reference/'public/PACKAGE.json'
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    assert receipt['complete'] and receipt['model']==MODEL
    reference_hash = sha(receipt_path)
    cache = out/'colour_frames'/f'{scope}.json'
    if cache.exists():
        frame=json.loads(cache.read_text())
        if frame.get('reference_package_sha256')==reference_hash and frame.get('version')==CITY_FRAME_VERSION:
            return frame
    basis_path=SOURCE/'colour_frame/display_basis.npz'
    basis=np.load(basis_path)
    mean=np.asarray(basis['mean'],np.float64)
    components=np.asarray(basis['components'],np.float64)
    values=np.load(reference/'field.npy',mmap_mode='r')
    assert values.shape==(receipt['cells'],2112)
    projected=np.empty((len(values),3),np.float64)
    offset=mean@components.T
    for start in range(0,len(values),4096):
        block=np.asarray(values[start:start+4096],np.float64)
        projected[start:start+len(block)]=block@components.T-offset
    centre=projected.mean(axis=0)
    radius=np.quantile(np.max(np.abs(projected-centre),axis=1),.95)
    scale=float(.22/max(radius,1e-9))
    frame={'version':CITY_FRAME_VERSION,'scope':scope,'model':MODEL,
           'reference_support_captures':30,'reference_package_sha256':reference_hash,
           'reference_field_sha256':receipt['sources'][str(reference/'field.npy')]['sha256'],
           'basis_sha256':sha(basis_path),'reference_locations':len(values),
           'centre':centre.tolist(),'scale':scale,'radius_95':float(radius),
           'orientation':'The three frozen national projection axes retain their original orientation; no rotation or whitening.',
           'rule':'Subtract this city centre and multiply all three coordinates by one constant gain; map p2 to Oklab lightness around0.68,p0 to a,p1 to b.',
           'contrast_selection':'95th percentile of maximum absolute centred reference coordinate maps to0.22 Oklab units. This is a display contrast convention, not an analytical threshold.',
           'invariance':'One frame from the complete15km support30 reference field, fixed for every K and every available support level in this city.',
           'comparability':'Compare colours within the same city; city colours have local contrast and are not quantitatively comparable with another city or the national view.',
           'gamut':'sRGB conversion and component clipping, matching the original renderer; clipped counts recorded per cut.'}
    frame['revision']=hashlib.sha256(json.dumps(frame,sort_keys=True).encode()).hexdigest()[:16]
    write_json(cache,frame)
    return frame


def _linear_rgb(lightness,a,b):
    lo=(lightness+.3963377774*a+.2158037573*b)**3
    mi=(lightness-.1055613458*a-.0638541728*b)**3
    si=(lightness-.0894841775*a-1.2914855480*b)**3
    return np.column_stack((4.0767416621*lo-3.3077115913*mi+.2309699292*si,
                            -1.2684380046*lo+2.6097574011*mi-.3413193965*si,
                            -.0041960863*lo-.7034186147*mi+1.7076147010*si))


def _encode_rgb(linear):
    srgb=np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,0)**(1/2.4)-.055)
    return np.rint(np.clip(srgb,0,1)*255).astype('u1')


def original_display_palette(projected,frame):
    """Unchanged original renderer for byte-exact archive palettes."""
    p=(np.asarray(projected,np.float64)-np.asarray(frame['centre']))*frame['scale']
    linear=_linear_rgb(.68+p[:,2],p[:,0],p[:,1])
    clipped=np.any((linear<0)|(linear>1),axis=1)
    return _encode_rgb(linear),int(clipped.sum())


def _display_palette_details(projected,frame):
    p=(np.asarray(projected,np.float64)-np.asarray(frame['centre']))*frame['scale']
    lightness=.68+.12*np.tanh(p[:,2]/.12)
    chroma=np.hypot(p[:,0],p[:,1]);target=.22*np.tanh(chroma/.06)
    gain=np.divide(target,chroma,out=np.ones_like(chroma),where=chroma>0)
    a=p[:,0]*gain;b=p[:,1]*gain
    original=_linear_rgb(lightness,a,b)
    outside=np.any((original<0)|(original>1),axis=1)
    # Work only on out-of-gamut colours. The radial chroma adjustment retains
    # the measured hue, unlike separately clipping the RGB channels.
    low=np.zeros(int(outside.sum()));high=np.ones_like(low)
    L=lightness[outside];aa=a[outside];bb=b[outside]
    for _ in range(24):
        mid=(low+high)/2;rgb=_linear_rgb(L,aa*mid,bb*mid)
        inside=np.all((rgb>=0)&(rgb<=1),axis=1)
        low=np.where(inside,mid,low);high=np.where(inside,high,mid)
    a[outside]*=low;b[outside]*=low
    linear=_linear_rgb(lightness,a,b)
    assert np.isfinite(linear).all() and linear.min(initial=0)>=-1e-12 and linear.max(initial=1)<=1+1e-12
    return _encode_rgb(linear),outside


def display_palette(projected,frame):
    """Enhanced fixed contrast; second return is gamut-compressed count."""
    rgb,outside=_display_palette_details(projected,frame)
    return rgb,int(outside.sum())


def package_level(receipt_path, out):
    package = json.loads(receipt_path.read_text())
    assert package['complete'] and package['model'] == MODEL
    directory = receipt_path.parent
    scope = directory.parent.parent.name
    key = scope + '/' + directory.parent.name
    ready_hash = sha(receipt_path)
    frame=city_colour_frame(scope,out) if scope!='national' else None
    if scope!='national' and frame is None:
        print('Awaiting fixed support30 colour reference for',scope,flush=True)
        return None
    display_revision=DISPLAY_VERSION+':'+(frame['revision'] if frame else 'national-fixed-frame')
    destination = out / key
    cached = destination / 'map.json'
    old=None
    if cached.exists():
        old = json.loads(cached.read_text())
        if old.get('package_sha256') == ready_hash and old.get('display_revision')==display_revision and (destination/'map.bin.gz').exists() and (destination/'national_palette.bin.gz').exists():
            return old
    for name in ('palettes.json', 'support.npz'):
        assert sha(directory/name) == package['outputs'][name]['sha256'], directory/name
    meta = json.loads((directory/'palettes.json').read_text())
    geometry = json.loads((directory.parent/'geometry.json').read_text())
    primary = json.loads((directory.parent/'PRIMARY.json').read_text())
    cuts = np.asarray(package['K'], dtype='<u2')
    assert np.array_equal(cuts, np.arange(2, int(cuts[-1])+1))
    count=package['cells'];prefix=None
    if old and old.get('package_sha256')==ready_hash and (destination/'map.bin.gz').exists():
        # Colour-only update: keep the already verified hierarchy bytes exact,
        # without decoding/testing every scientific label a second time.
        assert sha(destination/'map.bin.gz')==old['sha256']
        prior=gzip.decompress((destination/'map.bin.gz').read_bytes())
        header=np.frombuffer(prior,dtype='<u4',count=4)
        assert np.array_equal(header,[0x31584552,count,len(cuts),int(cuts[-1])])
        prefix=prior[:16+6*count+2*len(cuts)*int(cuts[-1])]
    if prefix is None:
        assert sha(directory/'labels.bin.gz')==package['outputs']['labels.bin.gz']['sha256']
        raw=gzip.decompress((directory/'labels.bin.gz').read_bytes())
        assert struct.unpack_from('<I',raw)[0]==count
        cells=np.frombuffer(raw,dtype='<u4',count=count,offset=4)
        labels=np.frombuffer(raw,dtype='<u2',offset=4+4*count).reshape(len(cuts),count)
        finest=labels[-1]
        unique,representatives=np.unique(finest,return_index=True)
        assert np.array_equal(unique,np.arange(int(cuts[-1])))
        mapping=labels[:,representatives].copy()
        for original,merged in zip(labels,mapping):assert np.array_equal(original,merged[finest]),key
        header=np.asarray([0x31584552,count,len(cuts),int(cuts[-1])],dtype='<u4')
        prefix=b''.join([header.tobytes(),cells.tobytes(),finest.tobytes(),mapping.astype('<u2').tobytes()])
    original_palette=np.asarray([v for row in meta['palette'] for v in row], dtype='u1')
    projected=np.concatenate([np.asarray(row,np.float64) for row in meta['projected_region_profiles']])
    starts=np.r_[0,np.cumsum(cuts,dtype=np.int64)[:-1]]
    national_frame={'scope':'national','centre':meta['colour']['projection_centre'],'scale':meta['colour']['scale']}
    national_palette,national_outside=_display_palette_details(projected,national_frame)
    national_counts=np.add.reduceat(national_outside.astype(np.int64),starts).tolist()
    palette=national_palette.ravel();compressed_counts=national_counts
    if frame:
        local_palette,local_outside=_display_palette_details(projected,frame)
        palette=local_palette.ravel()
        compressed_counts=np.add.reduceat(local_outside.astype(np.int64),starts).tolist()
    compressed(destination/'original_palette.bin.gz',original_palette.tobytes())
    compressed(destination/'national_palette.bin.gz',national_palette.tobytes())
    assert len(palette) == int(cuts.sum())*3
    payload=prefix+palette.tobytes()
    compressed(destination/'map.bin.gz', payload)
    assert gzip.decompress((destination/'map.bin.gz').read_bytes()) == payload
    with np.load(directory/'support.npz') as support:
        observed = support['observed']
        radii = support['radius']
        sides = (2*radii[radii >= 0]+1)*meta['cell_m']
    scale_m = package['level']*1000 if package['family']=='gaussian' else float(np.median(sides))
    diagnostic_paths = sorted(directory.parent.glob('*DIAGNOSTIC*.json'))
    record = {
        'id': key, 'scope': scope, 'name': geometry.get('name', 'Switzerland'),
        'family': package['family'], 'level': package['level'], 'scale_m': scale_m,
        'scale_label': (f"{package['level']} km surroundings" if package['family']=='gaussian'
                        else f"At least {package['level']} captures · typical width {scale_m/1000:g} km"),
        'model': MODEL, 'bounds': meta['bounds'], 'core_bounds': meta.get('core_bounds'),
        'width': meta['W'], 'height': meta['H'], 'analysis_spacing_m': meta['cell_m'],
        'cuts': [int(cuts[0]), int(cuts[-1])], 'cells': count,
        'file': key+'/map.bin.gz', 'sha256': sha(destination/'map.bin.gz'),
        'bytes': (destination/'map.bin.gz').stat().st_size,
        'package_sha256': ready_hash,
        'display_revision':display_revision,
        'source_package': str(receipt_path),
        'observed_analytical_locations': int(observed.sum()),
        'colour': meta['colour'],
        'colour_display':{**(frame or national_frame),'display_recipe':DISPLAY_RECIPE,'display_version':DISPLAY_VERSION,
            'gamut':DISPLAY_RECIPE['gamut'],'gamut_compressed_regions_by_cut':compressed_counts,
            'limitation':DISPLAY_RECIPE['limitation']},
        'national_palette_file':key+'/national_palette.bin.gz',
        'national_palette_sha256':sha(destination/'national_palette.bin.gz'),
        'national_colour_display':{**national_frame,'display_recipe':DISPLAY_RECIPE,
            'gamut_compressed_regions_by_cut':national_counts,'comparability':'One shared enhanced national colour frame across all cities, scales and K cuts.'},
        'original_palette_file':key+'/original_palette.bin.gz',
        'original_palette_sha256':sha(destination/'original_palette.bin.gz'),
        'diagnostics': 'available separately' if diagnostic_paths else primary.get('diagnostics','pending'),
        'checks': {'all_saved_cuts_exact': True, 'binary_roundtrip': True, 'original_palette_preserved': True,'display_uses_saved_region_centroids':True,
                   'hierarchy_prefix_sha256':hashlib.sha256(prefix).hexdigest(),'colour_gamut_hue_preserved':True},
        'display': 'Membership sampled from saved analysis at actual capture coordinates; small screen-space footprints, no filled lattice tiles.',
    }
    if len(sides): record['support_width_quantiles_m'] = np.quantile(sides,[0,.5,.9,1]).tolist()
    write_json(cached, record)
    return record


def package_points(out):
    source = json.loads((POINTS/'POINT_FIELD32.json').read_text())
    assert source['model'] == MODEL and source['captures'] == 9570939
    receipt_path = out/'points/POINTS.json'
    source_sha = sha(POINTS/'POINT_FIELD32.json')
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if old.get('source_sha256')==source_sha and all((out/p['file']).exists() for p in old['parts']):
            return old
    parts = []
    dtype = np.dtype({'names':['e','n'], 'formats':['<f4','<f4'], 'offsets':[0,4], 'itemsize':source['record_bytes']})
    for strip in source['strips']:
        for part in strip['parts']:
            path = POINTS/part['file']
            assert sha(path)==part['sha256'], path
            data = np.frombuffer(gzip.decompress(path.read_bytes()), dtype=dtype)
            assert len(data)==part['points']
            xy = np.column_stack((data['e'],data['n'])).astype('<f4')
            name = 'points/'+part['file'].replace('field_','xy_')
            compressed(out/name, xy.tobytes())
            parts.append({'file':name, 'points':len(data), 'bounds':[strip['west'],part['south'],strip['west']+source['strip_width_m'],part['north']], 'sha256':sha(out/name), 'bytes':(out/name).stat().st_size})
    assert sum(p['points'] for p in parts)==source['captures']
    record = {'model':MODEL, 'captures':source['captures'], 'source_sha256':source_sha,
              'dtype':'interleaved little-endian float32 e,n', 'parts':parts,
              'coordinates':'Exact canonical recorded capture coordinates copied from the verified point-field payload; no spatial resampling.'}
    write_json(receipt_path,record)
    return record


def load_frozen_primary_delivery():
    """Validate the completed frozen inventory without packaging or writing."""
    raw=FROZEN_HANDOFF.read_bytes();proof_raw=PRIMARY_COMPLETION.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==FROZEN_HANDOFF_SHA256
    assert hashlib.sha256(proof_raw).hexdigest()==PRIMARY_COMPLETION_SHA256
    handoff=json.loads(raw);proof=json.loads(proof_raw)
    assert handoff['model']==proof['model']==MODEL
    assert handoff['primary_delivery_complete'] and proof['complete'] and proof['scan_complete']
    assert proof['status']=='complete' and proof['pending_primary_count']==0 and not proof['pending']
    assert handoff['primary_completion_verification_sha256']==PRIMARY_COMPLETION_SHA256
    assert Path(handoff['primary_completion_verification'])==PRIMARY_COMPLETION
    assert handoff['staged_input_sha256']==proof['input_ready_sha256']
    assert handoff['expected_primary_jobs']==proof['expected_primary_jobs']==proof['scan_visited']==401
    approved=handoff['verified_primary_levels'];missing=handoff['unavailable_primary_levels']
    job_id=lambda r:r['scope']+'/'+r['family']+'_'+str(r['level']).zfill(5)
    available={job_id(r):r for r in approved};unavailable={job_id(r):r for r in missing}
    assert len(approved)==len(available)==handoff['verified_primary_count']==proof['verified_primary_count']==393
    assert len(missing)==len(unavailable)==handoff['verified_unavailable_primary_count']==proof['unavailable_primary_count']==8
    assert not (available.keys() & unavailable.keys())
    scopes={r['scope'] for r in approved+missing if r['scope']!='national'}
    assert len(scopes)==55
    national={f'national/adaptive_{n:05d}' for n in (30,100,300,1000,3000,10000)}|{f'national/gaussian_{n:05d}' for n in (1,2,3,5,7,10,15,20,30,50)}
    expected=national|{f'{scope}/adaptive_{n:05d}' for scope in scopes for n in (10,20,30,50,100,300,1000)}
    assert available.keys()|unavailable.keys()==expected and len(expected)==401
    assert {key for key in available if key.startswith('national/')}==national
    assert all(f'{scope}/adaptive_00030' in available for scope in scopes)
    proof_maps={r['job']:r for r in proof['verified']};proof_missing={r['job']:r for r in proof['unavailable']}
    assert proof_maps.keys()==available.keys() and proof_missing.keys()==unavailable.keys()
    for key,item in available.items():
        assert item['verification_sha256']==proof_maps[key]['verification_sha256']
    missing_records=[]
    for key,item in unavailable.items():
        bound=proof_missing[key]
        assert item['receipt_sha256']==bound['sha256'] and item['verification_sha256']==bound['verification_sha256']
        assert sha(item['receipt'])==item['receipt_sha256']
        assert sha(item['independent_verification'])==item['verification_sha256']
        verification=json.loads(Path(item['independent_verification']).read_text())
        assert verification['complete'] and verification['model']==MODEL
        assert verification['job']=={k:item[k] for k in ('scope','family','level')}
        assert verification['inputs'][item['receipt']]==item['receipt_sha256']
        missing_records.append({**item,'id':key,'status':'verified_unavailable',
                                'components':verification.get('components'),
                                'qualification':verification['qualification'],
                                'setting_scope':'Only this exact city, family and support level is unavailable; other levels are assessed independently.'})
    diagnostics={}
    for key,item in available.items():
        if not item.get('diagnostics_verification'):continue
        path=Path(item['diagnostics_verification'])
        assert sha(path)==item['diagnostics_verification_sha256']
        verification=json.loads(path.read_text())
        assert verification['complete'] and verification['model']==MODEL
        assert verification['job']=={k:item[k] for k in ('scope','family','level')}
        diagnostics[key]={'status':item['diagnostics_status'],
                          'verification_file':str(path),'verification_sha256':item['diagnostics_verification_sha256'],
                          'source_receipt':item['diagnostics_receipt'],
                          'qualifications':item['diagnostics_qualifications'],
                          'verified_cuts':[r['K'] for r in verification['regional_reductions']],
                          'verified_cut_count':len(verification['regional_reductions']),
                          'verified_variant_count':len(verification['verified_variants']),
                          'verified_families':sorted({v['family'] for v in verification['verified_variants']}),
                          'verification_checks':verification['checks'],
                          'scope':'Frozen diagnostic verification metadata; distinct from primary-map completeness and landscape interpretation.'}
    assert len(diagnostics)==handoff['verified_diagnostic_count']==1
    return {'handoff':handoff,'handoff_bytes':raw,'completion':proof,
            'unavailable':missing_records,'diagnostics':diagnostics,'city_scopes':sorted(scopes)}


def load_diagnostic_handoff():
    """Read the pinned cumulative evidence snapshot and its small receipts only.

    Independent verification already covers the scientific arrays. This step
    validates those receipt identities and bindings, without replaying models
    or reading the large arrays again.
    """
    assert sha(DIAGNOSTIC_HANDOFF)==DIAGNOSTIC_HANDOFF_SHA256
    handoff=json.loads(DIAGNOSTIC_HANDOFF.read_text())
    assert handoff['schema']=='multilevel-diagnostic-handoff-v1' and handoff['model']==MODEL
    assert handoff['primary_snapshot_sha256']==FROZEN_HANDOFF_SHA256
    assert Path(handoff['primary_snapshot'])==FROZEN_HANDOFF and sha(FROZEN_HANDOFF)==FROZEN_HANDOFF_SHA256
    primary=json.loads(FROZEN_HANDOFF.read_text())
    job_id=lambda r:r['scope']+'/'+r['family']+'_'+str(r['level']).zfill(5)
    approved={job_id(r):r for r in primary['verified_primary_levels']}
    records={}
    for item in handoff['verified_diagnostic_levels']:
        key=job_id(item);assert key in approved and key not in records,key
        frozen=approved[key];job={k:item[k] for k in ('scope','family','level')}
        assert item['primary_verification_sha256']==frozen['verification_sha256']
        for path_key,hash_key in [('primary_verification','primary_verification_sha256'),
                                  ('diagnostics_receipt','diagnostics_receipt_sha256'),
                                  ('diagnostics_verification','diagnostics_verification_sha256')]:
            assert sha(item[path_key])==item[hash_key],item[path_key]
        proof=json.loads(Path(item['primary_verification']).read_text())
        receipt=json.loads(Path(item['diagnostics_receipt']).read_text())
        verification=json.loads(Path(item['diagnostics_verification']).read_text())
        assert verification['complete'] and proof['complete']
        assert verification['status']=='verified_retained_diagnostics'
        assert verification['model']==receipt['model']==proof['model']==MODEL
        assert verification['job']==receipt['job']==job
        assert verification['binding']==receipt['binding']==proof['binding']
        assert item['diagnostic_binding']==verification['diagnostic_binding']==receipt['diagnostic_binding']
        assert item['diagnostic_binding']['primary_binding']==proof['binding']
        assert sha(frozen['package'])==frozen['package_sha256']==proof['inputs']['PACKAGE.json']
        package=json.loads(Path(frozen['package']).read_text())
        for name,binding in item['diagnostic_binding']['primary_artifacts'].items():
            primary_hash=(proof['inputs'][name] if name in proof['inputs'] else
                          package['sources'][str(Path(item['directory'])/name)]['sha256'])
            assert binding['sha256']==primary_hash,(key,name)
        cuts=item['tested_cuts']
        assert cuts==receipt['K']==[r['K'] for r in verification['regional_reductions']]
        assert cuts==sorted(set(cuts)) and all(frozen['cut_min']<=k<=frozen['cut_max'] for k in cuts)
        variants=verification['verified_variants']
        assert {v['name']:v['family'] for v in variants}=={v['variant']:v['family'] for v in item['variant_summary']}
        assert len(variants)==len(item['variant_summary'])==len(receipt['variants'])
        assert all(v['cuts']==len(cuts) for v in variants)
        assert item['qualifications']==verification['qualifications']
        assert verification['checks']['all_expected_variants'] and verification['checks']['all_required_cuts']
        metadata={'status':item['diagnostics_status'],
                  'verification_file':item['diagnostics_verification'],
                  'verification_sha256':item['diagnostics_verification_sha256'],
                  'source_receipt':item['diagnostics_receipt'],
                  'source_receipt_sha256':item['diagnostics_receipt_sha256'],
                  'primary_verification_sha256':item['primary_verification_sha256'],
                  'handoff_sha256':DIAGNOSTIC_HANDOFF_SHA256,
                  'qualifications':item['qualifications'],
                  'verified_cuts':cuts,'verified_cut_count':len(cuts),
                  'verified_variant_count':len(variants),
                  'verified_families':sorted({v['family'] for v in variants}),
                  'verification_checks':verification['checks'],
                  'scope':handoff['qualification']}
        records[key]={'diagnostics':item['diagnostics_status'],
                      'diagnostics_status':item['diagnostics_status'],
                      'diagnostics_receipt':item['diagnostics_receipt'],
                      'diagnostics_receipt_sha256':item['diagnostics_receipt_sha256'],
                      'diagnostics_verification':item['diagnostics_verification'],
                      'diagnostics_verification_sha256':item['diagnostics_verification_sha256'],
                      'diagnostics_qualifications':item['qualifications'],
                      'diagnostics_metadata':metadata}
    assert len(records)==handoff['verified_diagnostic_count']
    assert len(approved)-len(records)==handoff['pending_available_primary_count']
    binding={'source':str(DIAGNOSTIC_HANDOFF),'sha256':DIAGNOSTIC_HANDOFF_SHA256,
             'primary_snapshot_sha256':FROZEN_HANDOFF_SHA256,'model':MODEL,
             'verified_diagnostic_count':len(records),
             'pending_available_primary_count':handoff['pending_available_primary_count'],
             'verified_map_ids':sorted(records),'qualification':handoff['qualification']}
    return {'handoff':handoff,'binding':binding,'records':records}


def apply_diagnostic_handoff(stage):
    """Merge frozen diagnostic evidence into an existing published inventory.

    Only index.json is written. Primary hashes, map payloads, original palettes,
    unavailable jobs and the separately fitted comparison remain untouched.
    Run publication consolidation afterwards to refresh its index binding.
    """
    path=Path(stage)/'atlas/region_explorer/index.json'
    index=json.loads(path.read_text());evidence=load_diagnostic_handoff()
    assert index['model']==MODEL and index['handoff_sha256']==FROZEN_HANDOFF_SHA256
    assert index['primary_delivery_complete'] and index['verified_primary_count']==393
    maps={r['id']:r for r in index['maps']};assert len(maps)==len(index['maps'])
    campaign={key:r for key,r in maps.items() if not r.get('local_extent_refit')}
    assert len(campaign)==index['verified_primary_count']
    assert evidence['records'].keys()<=campaign.keys()
    for key,record in campaign.items():
        update=evidence['records'].get(key)
        if update:
            assert record['verification_sha256']==update['diagnostics_metadata']['primary_verification_sha256'],key
            record.update(update)
        else:
            assert record.get('diagnostics_status')=='pending',key
    index['verified_diagnostic_count']=len(evidence['records'])
    index['pending_diagnostic_primary_count']=evidence['binding']['pending_available_primary_count']
    index['diagnostic_handoff']=evidence['binding']
    index['diagnostic_revision']=DIAGNOSTIC_HANDOFF_SHA256[:16]
    write_json(path,index)
    return {'index':'/atlas/region_explorer/index.json',**evidence['binding']}


def prepare(out=CACHE):
    out = Path(out)
    ready = json.loads((SOURCE/'READY.json').read_text())
    assert ready['model']==MODEL
    frozen=load_frozen_primary_delivery()
    handoff=frozen['handoff'];handoff_bytes=frozen['handoff_bytes']
    assert ready['schema'] and sha(SOURCE/'READY.json')==handoff['staged_input_sha256']
    approved=handoff['verified_primary_levels']
    reference_scopes={m['scope'] for m in approved if m['family']=='adaptive' and m['level']==30}
    records=[]
    for delivery in approved:
        receipt=Path(delivery['package'])
        verification_path=Path(delivery['verification'])
        verification_hash=sha(verification_path)
        assert verification_hash==delivery['verification_sha256'],verification_path
        verification=json.loads(verification_path.read_text())
        assert verification['complete'] and verification['model']==MODEL
        assert delivery['primary_status']=='independently_verified'
        assert sha(receipt)==delivery['package_sha256']==verification['inputs']['PACKAGE.json']
        assert sha(Path(delivery['primary']))==verification['inputs']['PRIMARY.json']
        assert verification['checks']['tree_complete_valid']
        if delivery['scope']!='national' and delivery['scope'] not in reference_scopes:
            print('Awaiting independently verified support30 colour reference for',delivery['scope'],flush=True)
            continue
        record=package_level(receipt,out)
        if record is None:continue
        record['delivery_verified']=True
        record['verification_sha256']=verification_hash
        record['verification_receipt_refreshed_since_handoff']=verification_hash!=delivery['verification_sha256']
        record['diagnostics']=delivery['diagnostics_status']
        for key in ('diagnostics_status','diagnostics_receipt','diagnostics_verification','diagnostics_verification_sha256','diagnostics_qualifications'):
            record[key]=delivery.get(key)
        record['diagnostics_metadata']=frozen['diagnostics'].get(record['id'],{'status':'pending','scope':'No independent diagnostic verification supplied in the frozen website handoff.'})
        record['verification_scope']=verification['meaning']
        write_json(out/record['id']/'map.json',record)
        records.append(record)
        print('Packaged',record['id'],flush=True)
    assert len(records)==393 and len({r['scope'] for r in records if r['scope']!='national'})==55
    assert any(r['scope']=='national' and r['family']=='gaussian' for r in records)
    points=package_points(out)
    index={'schema':'point-region-explorer-v1','model':MODEL,'maps':records,
           'point_index':'points/POINTS.json','captures':points['captures'],
           'method':'Saved spatially constrained Ward hierarchies in all 2,112 unchanged scene coordinates. Regional profiles use equal recorded-capture means. Every available integer hierarchy cut is preserved.',
           'display':'Actual capture positions coloured by their containing supported regional estimate. No square tiles are painted. The underlying regional estimator still uses a 500 m national or 50 m city lattice.',
           'colour':'National maps use the fixed national frame. Each city has one measured centre and gain from its support-30 reference field, fixed across every K and support level. A common smooth contrast curve preserves measured hue; gamut compression also preserves hue and lightness. Colour distances are not numerical profile distances. Original source palettes remain available for audit.',
           'geographic_detail':'A dot is a capture location, not an independently fitted region boundary; finer dots do not imply finer analytical resolution.'}
    index['handoff_sha256']=hashlib.sha256(handoff_bytes).hexdigest()
    index['handoff_source']=str(FROZEN_HANDOFF)
    index['primary_delivery_complete']=True
    index['primary_completion_verification']=str(PRIMARY_COMPLETION)
    index['primary_completion_verification_sha256']=PRIMARY_COMPLETION_SHA256
    index['delivery_status']=handoff['delivery_status']
    index['expected_primary_jobs']=handoff['expected_primary_jobs']
    index['verified_primary_count']=handoff['verified_primary_count']
    index['verified_unavailable_primary_count']=len(frozen['unavailable'])
    index['unavailable_primary_levels']=frozen['unavailable']
    index['registered_city_scopes']=frozen['city_scopes']
    index['pending_primary_count']=0
    index['verified_diagnostic_count']=len(frozen['diagnostics'])
    index['diagnostics']='All primary jobs are verified maps or explicitly verified unavailable settings. Diagnostic verification is frozen separately per map; primary completeness does not imply robustness certification.'
    index['resolution_comparison']=handoff.get('resolution_comparison')
    index['delivery_qualifications']=handoff['qualifications']
    index['colour_display_recipe']=DISPLAY_RECIPE
    index['revision']=hashlib.sha256(json.dumps([(r['id'],r['sha256']) for r in records],separators=(',',':')).encode()).hexdigest()[:16]
    write_json(out/'index.json',index)
    return index


def package_region_explorer(stage):
    index=prepare()
    target=Path(stage)/'atlas/region_explorer'
    if target.exists():shutil.rmtree(target)
    target.mkdir(parents=True,exist_ok=True)
    # The cache can contain earlier/unverified packaging experiments. Publish
    # only files explicitly referenced by this verified delivery inventory.
    files=['index.json','points/POINTS.json']
    points=json.loads((CACHE/'points/POINTS.json').read_text())
    files.extend(part['file'] for part in points['parts'])
    for record in index['maps']:
        # Full metadata already lives in index.json. The post-comparison
        # consolidator records its hash and pointer in one audit manifest.
        files.extend([record['file'],record['original_palette_file'],record['national_palette_file']])
        if record['scope']!='national':files.append('colour_frames/'+record['scope']+'.json')
    for relative in sorted(set(files)):
        destination=target/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(CACHE/relative,destination)
    diagnostic_handoff=apply_diagnostic_handoff(stage)
    return {'maps':len(index['maps']),'captures':index['captures'], 'index':'/atlas/region_explorer/index.json',
            'diagnostic_handoff':diagnostic_handoff}


def consolidate_region_publication(stage, *, planned_city_scopes=55):
    """Consolidate a frozen staged inventory without refreshing campaign data.

    Call after adding derived comparisons. The scientific cache, native source
    and full index metadata remain unchanged. Only redundant staged map.json
    files are removed, after every duplicate has passed semantic equivalence.
    """
    stage=Path(stage);directory=stage/'atlas/region_explorer'
    index_path=directory/'index.json';index_bytes=index_path.read_bytes()
    index=json.loads(index_bytes);assert index['model']==MODEL
    index_hash=hashlib.sha256(index_bytes).hexdigest()
    manifest_path=directory/'BUNDLE_MANIFEST.json'
    previous={}
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old.get('index_sha256')==index_hash:previous={m['id']:m for m in old['maps']}
    entries=[];remove=[];seen=set()
    for position,record in enumerate(index['maps']):
        key=record['id'];assert key not in seen;seen.add(key)
        relative=key+'/map.json';duplicate=directory/relative
        if duplicate.exists():
            raw=duplicate.read_bytes()
            if json.loads(raw)!=record:raise ValueError('Staged metadata differs from frozen index: '+key)
            metadata_hash=hashlib.sha256(raw).hexdigest();remove.append(duplicate)
            provenance='Original staged map.json bytes; content verified equal to the complete index entry.'
        elif key in previous:
            metadata_hash=previous[key]['metadata_sha256']
            provenance=previous[key]['metadata_hash_provenance']
        else:
            # write_json(), used by both source packagers, has this exact
            # deterministic serialization. No source/campaign rescan is needed.
            raw=json.dumps(record,separators=(',',':')).encode()
            metadata_hash=hashlib.sha256(raw).hexdigest()
            provenance='Complete index entry serialized with the original cache map.json writer (compact JSON, ASCII escapes).'
        payloads=[]
        for file_key,hash_key in [('file','sha256'),('original_palette_file','original_palette_sha256'),('national_palette_file','national_palette_sha256')]:
            path=directory/record[file_key]
            assert path.is_file(),path
            payloads.append({'file':record[file_key],'sha256':record[hash_key],'bytes':path.stat().st_size})
        entries.append({'id':key,'index_pointer':'/maps/'+str(position),'metadata_sha256':metadata_hash,
                        'original_metadata_file':relative,'metadata_hash_provenance':provenance,
                        'kind':'bounded_extent_comparison' if record.get('local_extent_refit') else 'registered_campaign',
                        'source_package':record.get('source_package'),
                        'source_package_sha256':record.get('source_package_sha256',record.get('package_sha256')),
                        'package_sha256':record.get('package_sha256'),
                        'verification_file':record.get('verification_file'),
                        'verification_sha256':record.get('verification_sha256'),
                        'payloads':payloads})
    current_files=sum(p.is_file() for p in stage.rglob('*'))
    after=current_files-len(remove)+(0 if manifest_path.exists() else 1)
    official=sum(not r.get('local_extent_refit') for r in index['maps'])
    derived=len(index['maps'])-official
    planned=int(index.get('expected_primary_jobs',official))
    unavailable=int(index.get('verified_unavailable_primary_count',0))
    publishable=planned-unavailable
    city_frames=sum(p.is_file() for p in (directory/'colour_frames').glob('*.json'))
    projected=after+3*max(0,publishable-official)+max(0,planned_city_scopes-city_frames)
    budget={'files_after_consolidation':after,'registered_campaign_maps_present':official,
            'registered_campaign_maps_planned':planned,'separate_comparison_maps':derived,
            'registered_unavailable_settings':unavailable,'publishable_campaign_hierarchies':publishable,
            'payload_files_per_map':3,'city_frame_files_present':city_frames,'city_frame_files_planned':planned_city_scopes,
            'projected_full_campaign_site_files':projected,'pages_file_limit':20000,
            'projected_headroom':20000-projected,
            'qualification':'Projection holds all other staged site files and current comparison count fixed; includes remaining city reference-frame files.'}
    manifest={'schema':'region-publication-bundle-v1','model':MODEL,'index_file':'index.json','index_sha256':index_hash,
              'metadata_home':'All complete map metadata is preserved in index.json maps[], addressed by the pointers below.',
              'source_policy':'Scientific sources, source caches and the v1 archive are unchanged. This manifest replaces redundant public per-map metadata copies only.',
              'maps':entries,'file_budget':budget}
    # Finish every equivalence check before changing any staged file.
    write_json(manifest_path,manifest)
    for duplicate in remove:duplicate.unlink()
    assert index_path.read_bytes()==index_bytes
    return {'maps':len(entries),'removed_metadata_files':len(remove),'manifest':'/atlas/region_explorer/BUNDLE_MANIFEST.json',**budget}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',type=Path)
    parser.add_argument('--output',type=Path,default=CACHE)
    parser.add_argument('--consolidate-stage',type=Path)
    parser.add_argument('--diagnostic-stage',type=Path)
    args=parser.parse_args()
    if args.diagnostic_stage:
        print(json.dumps(apply_diagnostic_handoff(args.diagnostic_stage)))
        raise SystemExit(0)
    if args.consolidate_stage:
        print(json.dumps(consolidate_region_publication(args.consolidate_stage)))
        raise SystemExit(0)
    result=package_region_explorer(args.stage) if args.stage else prepare(args.output)
    print(json.dumps({'maps':len(result['maps']) if isinstance(result['maps'],list) else result['maps'],'captures':result['captures']}))
