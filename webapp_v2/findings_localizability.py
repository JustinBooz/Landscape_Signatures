"""Replace only the Discoveries homogeneity figure with current capture entropy.

Every finite in-country capture remains eligible. A screen pixel receives the
equal-capture mean entropy before the fixed national colour transform. Pixels
are a rendering operation; no area profiles or density models are fitted here.
"""
from pathlib import Path
import gzip
import hashlib
import json
import shutil

import numpy as np
from PIL import Image

MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC='swiss-conditional-geographic-entropy-v1'
CACHE=Path('/media/jubooz/DISK_4/current_findings_figures_localizability_20261013')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n');temp.replace(path)


def read_part(root,part):
    path=(root/part['file']).resolve()
    if not path.is_relative_to(root.resolve()) or sha(path)!=part['sha256']:
        raise ValueError('Capture-entropy payload identity differs')
    raw=gzip.decompress(path.read_bytes())
    if len(raw)!=part['raw_bytes'] or hashlib.sha256(raw).hexdigest()!=part['raw_sha256']:
        raise ValueError('Capture-entropy payload failed binary verification')
    cols={}
    for name in ('e','n','entropy_bits','supported'):
        layout=part['layout'][name]
        if layout['length']!=part['points']:raise ValueError('Capture column length differs')
        cols[name]=np.frombuffer(raw,dtype=layout['dtype'],count=layout['length'],offset=layout['offset'])
    good=cols['supported'].astype(bool)
    if not np.isfinite(cols['entropy_bits'][good]).all():raise ValueError('Admitted capture entropy is nonfinite')
    return cols


def update_homogeneity_figure(stage,*,width=1500):
    stage=Path(stage);root=stage/'atlas/plonk_field';dest=stage/'discoveries/assets'
    manifest_path=root/'PLONK_FIELD.json';field=json.loads(manifest_path.read_text())
    if not(field['complete'] and field['schema']=='plonk-capture-field-v1' and field['model']==MODEL and field['metric_id']==METRIC):
        raise ValueError('A completed current conditional-geography field is required')
    receipt_path=dest/'FIGURES.json';receipt=json.loads(receipt_path.read_text())
    if receipt['model']!=MODEL:raise ValueError('Discoveries and field models differ')
    bbox=receipt['figures']['national']['bounds'];west,south,east,north=bbox
    height=round(width*(north-south)/(east-west));size=width*height
    if width<=0 or height<=0:raise ValueError('Invalid figure dimensions')
    binding={'field_sha256':sha(manifest_path),'recipe_sha256':sha(__file__),
             'bounds':bbox,'width':width,'height':height}
    CACHE.mkdir(parents=True,exist_ok=True);cache_record=CACHE/'homogeneity.json';image_path=CACHE/'homogeneity.webp'
    cached=json.loads(cache_record.read_text()) if cache_record.exists() else {}
    if cached.get('binding')==binding and image_path.exists() and sha(image_path)==cached.get('sha256'):
        figure=cached
    else:
        counts=np.zeros(size,np.uint64);sums=np.zeros(size,np.float64)
        source_rows=source_supported=0
        for part in field['parts']:
            cols=read_part(root,part);source_rows+=len(cols['e']);source_supported+=int(cols['supported'].sum())
            e,n=cols['e'].astype(np.float64),cols['n'].astype(np.float64)
            take=cols['supported'].astype(bool)&(e>=west)&(e<east)&(n>=south)&(n<north)
            px=np.floor((e[take]-west)/(east-west)*width).astype(np.int64)
            py=np.minimum(height-1,np.floor((north-n[take])/(north-south)*height).astype(np.int64))
            valid=(px>=0)&(px<width)&(py>=0)&(py<height)
            pixel=py[valid]*width+px[valid]
            counts+=np.bincount(pixel,minlength=size).astype(np.uint64)
            sums+=np.bincount(pixel,weights=cols['entropy_bits'][take][valid],minlength=size)
        if source_rows!=field['captures'] or source_supported!=field['supported']:
            raise ValueError('The figure did not account for the complete national capture field')
        occupied=counts>0;mean=sums[occupied]/counts[occupied]
        cdf=field['display']['entropy_cdf_knots'];x=np.asarray(cdf['entropy_bits']);y=np.asarray(cdf['percentile'])
        if len(x)<2 or not np.all(np.diff(x)>0) or not np.all(np.diff(y)>=0):raise ValueError('Invalid national entropy display scale')
        ranks=np.interp(mean,x,y)/100
        stops=np.asarray(field['palette_stops_rgb'],dtype=np.float64)
        rgb=np.zeros((size,3),np.uint8)
        for channel in range(3):rgb[occupied,channel]=np.rint(np.interp(ranks,np.linspace(0,1,len(stops)),stops[:,channel]))
        Image.fromarray(rgb.reshape(height,width,3)).save(image_path,'WEBP',lossless=True,method=5)
        figure={'file':'homogeneity.webp','sha256':sha(image_path),'binding':binding,
            'metric_id':METRIC,'point_observations':int(counts.sum()),'source_captures':source_rows,
            'source_supported_captures':source_supported,'low_precision_captures':field.get('low_precision_captures'),
            'bounds':bbox,'width':width,'height':height,'source_manifest':'/atlas/plonk_field/PLONK_FIELD.json',
            'rendering':'Exact public capture coordinates. Equal-capture mean entropy within each occupied screen pixel, '
                'then fixed national capture-entropy CDF and the Atlas palette. No distance smoothing, old metric or 500 m score.',
            'missing':'Black pixels have no admitted captures; unavailable capture scores are not replaced.',
            'cdf_max_error_percentage_points':cdf['max_error_percentage_points']}
        write(cache_record,figure)
    shutil.copy2(image_path,dest/'homogeneity.webp')
    receipt['figures']['homogeneity']=figure
    receipt.setdefault('binding',{}).pop('distribution_resemblance',None)
    receipt['binding']['conditional_geography_field']=binding['field_sha256']
    receipt['binding']['conditional_geography_figure_recipe']=binding['recipe_sha256']
    receipt['homogeneity_method']=('Conditional geographic entropy from each complete 2,112-coordinate capture profile, '
        'normalized within Switzerland. Captures sharing a screen pixel contribute equally to mean entropy before '
        'the fixed national percentile colour transform. More uncertainty means higher displayed homogeneity; '
        'uniqueness is its complement. Finite estimates remain included when numerical precision is flagged.')
    write(receipt_path,receipt)
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',type=Path)
    result=update_homogeneity_figure(parser.parse_args().stage)
    print(json.dumps(result['figures']['homogeneity'],indent=2))
