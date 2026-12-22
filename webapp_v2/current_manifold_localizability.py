"""Attach per-capture conditional entropy to the existing 3D display geometry.

This consumer never fits a density or changes coordinates. The PLONK-field
packager supplies equal-capture entropy means in the exact existing footprint
order, alongside scored and total capture counts. Every identity and count is
checked before replacing the current manifest's height source.
"""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC = 'swiss-conditional-geographic-entropy-v1'
CELLS = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/cells.parquet')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def payload(stage, record):
    url=record['url']
    if not url.startswith('/atlas/') or '..' in Path(url).parts:
        raise ValueError('Expected a local Atlas payload')
    path=Path(stage)/url.lstrip('/')
    if sha(path)!=record['sha256']:raise ValueError('Payload checksum differs: '+url)
    raw=path.read_bytes()
    if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
    if 'raw_bytes' in record and len(raw)!=record['raw_bytes']:
        raise ValueError('Payload length differs: '+url)
    return raw


def attach_current_localizability(stage):
    stage=Path(stage)
    manifest_path=stage/'atlas/current_manifold/MANIFOLD.json'
    field_path=stage/'atlas/plonk_field/PLONK_FIELD.json'
    m=json.loads(manifest_path.read_text());field=json.loads(field_path.read_text())
    if not (m['schema']=='current-manifold-v1' and m['complete'] and m['model']==MODEL and
            field['schema']=='plonk-capture-field-v1' and field['complete'] and field['model']==MODEL and
            field['metric_id']==METRIC and field['captures']==m['captures']):
        raise ValueError('Current field/manifold scientific binding differs')
    summary=field['manifold_summary'];n=m['rows']
    if summary['rows']!=n or summary['cell_source_sha256']!=sha(CELLS):
        raise ValueError('Entropy aggregation does not use the current display footprints')
    raw=payload(stage,summary)
    values={}
    for name,dtype in [('mean_entropy_bits','<f4'),('scored_capture_count','<u4'),
                       ('total_capture_count','<u4'),('mean_entropy_se_bits','<f4'),('mean_inside_fraction','<f4')]:
        row=summary['layout'][name]
        if row['shape']!=[n]:raise ValueError('Invalid entropy aggregation shape')
        values[name]=np.frombuffer(raw,dtype=dtype,count=n,offset=row['offset'])
    area=np.frombuffer(payload(stage,m['areas']),dtype='<f4').reshape(n,12)
    if not np.array_equal(values['total_capture_count'],area[:,2]):
        raise ValueError('Capture count conservation failed between height and geometry')
    count=values['scored_capture_count'];entropy=values['mean_entropy_bits']
    if np.any(count>values['total_capture_count']) or not np.array_equal(count>0,np.isfinite(entropy)):
        raise ValueError('Missing entropy or capture count is inconsistent')
    cdf=field['display']['entropy_cdf_knots'];x=np.asarray(cdf['entropy_bits']);y=np.asarray(cdf['percentile'])
    if len(x)<2 or len(x)!=len(y) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.all(np.diff(x)>0) or not np.all(np.diff(y)>=0) or np.any((y<0)|(y>100)):
        raise ValueError('National entropy display scale is invalid')
    m.update(metric_id=METRIC,metrics=summary,
        localizability_manifest={'url':'/atlas/plonk_field/PLONK_FIELD.json','sha256':sha(field_path)},
        display='Exact capture positions and existing occupied 500 m display footprints are preserved. '
            'Colours retain the existing 128-coordinate sketch. Heights average individual capture '
            'entropies equally within the display footprint, then apply the national capture-entropy '
            'percentile. This is a summary of per-capture predictions, not an area posterior.',
        display_height={'aggregation':'equal-capture mean entropy_bits over all finite in-domain captures, including numerical-precision flags',
            'display_transform':'national capture entropy CDF evaluated after averaging entropy',
            'effective_area':'2**mean_entropy_bits; geometric mean of individual effective areas in km²',
            'footprint_m':500,'footprint_purpose':'existing display aggregation; not a scoring unit',
            'supported_footprints':int(np.count_nonzero(count)),'scored_captures':int(count.sum()),
            'missing':'no interpolation or substituted height'},
        localizability_packager_sha256=sha(__file__))
    for key in ('homogeneity_manifest','radii_m','neighbor_ranks','destination_separation_m'):
        m.pop(key,None)
    temp=manifest_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(m,separators=(',',':'),allow_nan=False))
    temp.replace(manifest_path)
    return {'url':'/atlas/current_manifold/MANIFOLD.json','sha256':sha(manifest_path),
            'metric_id':METRIC,'rows':n,'scored_captures':int(count.sum()),
            'geometry_preserved':True,'area_posterior_fitted':False}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',type=Path)
    print(json.dumps(attach_current_localizability(parser.parse_args().stage)))
