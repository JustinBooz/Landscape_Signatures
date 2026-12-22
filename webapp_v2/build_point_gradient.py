"""Build the public point-derived Atlas display from frozen capture scores.

This is a *display* product: individual supported capture coordinates and their
observed score vectors are projected into the already fitted three-dimensional
display basis. No 500 m value is assigned to a point. The national picture is
a normalized Gaussian splat of those points, not an analytical cell estimate.
The local browser view uses the point records directly.

Run with baukultur_vpr from the repository root. Extraction checkpoints after
each of the 256 frozen score shards and trims partial appends on resume.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '8')
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter


ROOT = Path('/home/jubooz/landscape_signatures')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MAP = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
CACHE = Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')
OUT = Path('/media/jubooz/DISK_4/multilevel_point_gradient_20261009')
WEST, SOUTH, EAST, NORTH = 2480000.0, 1070000.0, 2840000.0, 1310000.0
STRIP_M = 10000.0
N_STRIPS = 36
PIXEL_M = 50.0
# One raster pixel of antialiasing. Do not turn photograph locations into a
# kilometre-wide field merely to make the national view appear continuous.
SIGMA_M = 50.0
RECORD = np.dtype([('e','<f4'),('n','<f4'),('p0','<f4'),('p1','<f4'),('p2','<f4')])


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(8 << 20): h.update(block)
    return h.hexdigest()


def checkpoint(data):
    path = OUT / 'extract_checkpoint.json'; temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2)); temp.replace(path)


def extract():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RELEASE / 'release/places/places.json').read_text())
    basis = np.load(OUT / 'display_basis.npz')
    check = json.loads((OUT / 'basis_check.json').read_text())
    assert max(abs(c-1) for c in check['corr_first3']) < 1e-9 and check['max_abs_first3'] < 1e-5
    assert manifest['model'] == json.loads((MAP / 'identity.json').read_text())['model']
    assert len(manifest['observed_shards']) == 256 and int(manifest['observed_captures']) == 9570939
    metadata = pd.read_parquet('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/files/metadata/capture_locations.parquet',
                               columns=['capture_id','capture_e','capture_n','capture_supported'])
    assert metadata.capture_id.is_unique
    metadata = metadata.set_index('capture_id')
    components = basis['components'].astype(np.float32)
    offset = basis['mean'].astype(np.float32) @ components.T
    strips = OUT / 'strips'; strips.mkdir(exist_ok=True)
    path = OUT / 'extract_checkpoint.json'
    state = json.loads(path.read_text()) if path.exists() else {
        'next_shard':0, 'count':0, 'sum_projection':[0.,0.,0.],
        'strip_bytes':[0]*N_STRIPS, 'model':manifest['model']}
    assert state['model'] == manifest['model']
    for j in range(N_STRIPS):
        p = strips / f'strip_{j:02}.bin'
        with open(p, 'ab') as f: f.truncate(state['strip_bytes'][j])
    for shard in range(state['next_shard'], len(manifest['observed_shards'])):
        z = np.load(manifest['observed_shards'][shard])
        ids = z['capture_id']; source = Path(str(z['mean_path']))
        cached = CACHE / source.name; receipt = json.loads(cached.with_suffix('.json').read_text())
        assert cached.stat().st_size == source.stat().st_size == receipt['source']['bytes']
        assert source.resolve() == Path(receipt['source']['path']).resolve()
        loc = metadata.loc[ids]
        assert loc.capture_supported.all()
        e = loc.capture_e.to_numpy(dtype=np.float32)
        n = loc.capture_n.to_numpy(dtype=np.float32)
        valid = np.isfinite(e) & np.isfinite(n) & (e >= WEST) & (e < EAST) & (n >= SOUTH) & (n < NORTH)
        assert valid.all(), (shard, int((~valid).sum()))
        x = np.load(cached, mmap_mode='r')
        assert x.shape == (len(ids), manifest['axes']) and np.isfinite(x).all()
        p3 = x @ components.T - offset
        block = np.empty(len(ids), RECORD)
        block['e'] = e; block['n'] = n
        for k in range(3): block[f'p{k}'] = p3[:, k]
        strip_id = np.floor((e-WEST)/STRIP_M).astype(np.int16)
        assert strip_id.min() >= 0 and strip_id.max() < N_STRIPS
        order = np.argsort(strip_id, kind='stable')
        sorted_id = strip_id[order]; sorted_block = block[order]
        starts = np.searchsorted(sorted_id, np.arange(N_STRIPS+1), side='left')
        for j in range(N_STRIPS):
            if starts[j] == starts[j+1]: continue
            with open(strips / f'strip_{j:02}.bin', 'ab') as f:
                f.write(sorted_block[starts[j]:starts[j+1]].tobytes())
        state['count'] += len(ids)
        state['sum_projection'] = (np.asarray(state['sum_projection']) + p3.sum(axis=0,dtype=np.float64)).tolist()
        state['next_shard'] = shard+1
        state['strip_bytes'] = [(strips / f'strip_{j:02}.bin').stat().st_size for j in range(N_STRIPS)]
        checkpoint(state)
        if (shard+1) % 32 == 0: print(f'extract {shard+1}/256, captures {state["count"]}', flush=True)
    assert state['count'] == manifest['observed_captures']
    assert sum(state['strip_bytes']) == state['count']*RECORD.itemsize
    state['complete'] = True; checkpoint(state)
    print('extracted',state['count'],'points',flush=True)


def oklab_to_rgb(projected, mean, scale):
    p = np.asarray(projected, np.float64) - mean
    # Neutral centre. Hue has no semantic pole; nearby projected profiles have
    # nearby Oklab colours and the three channels use one shared scale.
    L = .68 + p[:,2]*scale
    a = p[:,0]*scale
    b = p[:,1]*scale
    lo = (L + .3963377774*a + .2158037573*b)**3
    mi = (L - .1055613458*a - .0638541728*b)**3
    si = (L - .0894841775*a - 1.2914855480*b)**3
    linear = np.column_stack((
        4.0767416621*lo-3.3077115913*mi+.2309699292*si,
        -1.2684380046*lo+2.6097574011*mi-.3413193965*si,
        -.0041960863*lo-.7034186147*mi+1.7076147010*si))
    srgb = np.where(linear <= .0031308, 12.92*linear,
                    1.055*np.maximum(linear,0)**(1/2.4)-.055)
    return (np.clip(srgb,0,1)*255).round().astype(np.uint8), float(np.any((linear<0)|(linear>1),axis=1).mean())


def render():
    state = json.loads((OUT / 'extract_checkpoint.json').read_text())
    assert state.get('complete') and state['count'] == 9570939
    strips = OUT / 'strips'; count = state['count']
    mean = np.asarray(state['sum_projection'])/count
    sample = []
    for j in range(N_STRIPS):
        points = np.memmap(strips / f'strip_{j:02}.bin', dtype=RECORD, mode='r')
        step = max(1,len(points)//6000)
        sample.append(np.column_stack([points[f'p{k}'][::step] for k in range(3)]))
    sample = np.vstack(sample)
    q = float(np.quantile(np.max(np.abs(sample-mean),axis=1),.99))
    scale = .16/q
    # Keep a readable hue range without excessively contracting out-of-gamut
    # colours; one shared scale preserves projected-profile distance order.
    while oklab_to_rgb(sample,mean,scale)[1] > .01: scale *= .9
    width = int((EAST-WEST)/PIXEL_M); height = int((NORTH-SOUTH)/PIXEL_M)
    size = width*height
    mass = np.zeros(size,np.float32)
    sums = np.zeros((3,size),np.float32)
    for j in range(N_STRIPS):
        points = np.memmap(strips / f'strip_{j:02}.bin', dtype=RECORD, mode='r')
        col = np.floor((points['e']-WEST)/PIXEL_M).astype(np.int32)
        row = np.floor((NORTH-points['n'])/PIXEL_M).astype(np.int32)
        good = (col>=0)&(col<width)&(row>=0)&(row<height)
        pixel = row[good].astype(np.int64)*width + col[good]
        unique, inverse = np.unique(pixel,return_inverse=True)
        mass[unique] += np.bincount(inverse,minlength=len(unique)).astype(np.float32)
        for k in range(3):
            sums[k,unique] += np.bincount(inverse,weights=points[f'p{k}'][good],minlength=len(unique)).astype(np.float32)
        if (j+1)%6 == 0: print('raster strips',j+1,'/36',flush=True)
    sigma = SIGMA_M/PIXEL_M
    smooth_mass = gaussian_filter(mass.reshape(height,width),sigma,output=np.float32)
    supported = smooth_mass > .0008
    fields = np.empty((int(supported.sum()),3),np.float32)
    for k in range(3):
        smoothed = gaussian_filter(sums[k].reshape(height,width),sigma,output=np.float32)
        fields[:,k] = smoothed[supported]/smooth_mass[supported]
    rgb, clipped = oklab_to_rgb(fields,mean,scale)
    rgba = np.zeros((height,width,4),np.uint8)
    rgba[supported,:3] = rgb
    rgba[supported,3] = np.rint(255*(1-np.exp(-smooth_mass[supported]/.015))).astype(np.uint8)
    path = OUT / 'point_gradient_national.webp'
    Image.fromarray(rgba,'RGBA').save(path,'WEBP',quality=92,method=5)
    assert path.stat().st_size <= 25*1024*1024, path.stat().st_size
    colour = {'mean_projection':mean.tolist(),'scale':float(scale),'rotation':'Oklab L=0.68 + p2*scale; a=p0*scale; b=p1*scale; neutral-centred, no fixed hue bias',
              'sample_points':len(sample),'sample_q99_max_abs':q,'sample_out_of_gamut_fraction':oklab_to_rgb(sample,mean,scale)[1],
              'render_out_of_gamut_fraction':clipped}
    receipt = {'model':state['model'],'captures':count,'source':'observed capture-mean scores and exact capture coordinates',
               'display_basis_check':json.loads((OUT/'basis_check.json').read_text()),
               'record_dtype':'little endian float32 e,n,p0,p1,p2; 20 bytes; each record is one distinct observed capture',
               'strip_west':WEST,'strip_width_m':STRIP_M,'strips':[],
               'national':{'file':path.name,'sha256':sha(path),'bounds':[WEST,SOUTH,EAST,NORTH],
                           'pixel_m':PIXEL_M,'sigma_m':SIGMA_M,'rule':'normalized Gaussian splat of observed capture scores; alpha from support mass; no cell profiles or unobserved model predictions',
                           'bytes':path.stat().st_size},'colour':colour,
               'limitations':'display interpolation only; 3D colour does not preserve all 2112 score distances; no landscape interpretation or change-over-time inference'}
    for j in range(N_STRIPS):
        source = strips / f'strip_{j:02}.bin'
        target = OUT / f'strip_{j:02}.bin.gz'
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            with open(source,'rb') as src, open(target,'wb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=6,mtime=0) as dst:
                while block := src.read(4 << 20): dst.write(block)
        assert target.stat().st_size < 25*1024*1024
        receipt['strips'].append({'file':target.name,'sha256':sha(target),'points':source.stat().st_size//RECORD.itemsize,
                                  'bytes':target.stat().st_size,'west':WEST+j*STRIP_M})
    assert sum(r['points'] for r in receipt['strips']) == count
    (OUT/'POINT_GRADIENT.json').write_text(json.dumps(receipt,indent=2))
    print('rendered',path.stat().st_size,'bytes; total points',count,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage',choices=['extract','render'])
    args = parser.parse_args()
    if args.stage == 'extract': extract()
    else: render()
