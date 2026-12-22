"""Small browser payload for exact viewport ranking of frozen map directions.

The 500 m cells are the current map's measured unit. The payload preserves all
2,112 scores per occupied cell; its 5 km file partitions only limit downloads.
Photograph sprites contain the finished score-selected low/high examples.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import shutil

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

MAP = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
EXAMPLES = Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009/public')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
WEST, EAST, STRIP = 2480000, 2840000, 5000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_axis_explorer(stage: Path) -> dict:
    destination = stage / 'atlas/directions'
    destination.mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(MAP / 'cells.parquet', columns=['e', 'n', 'captures'])
    scores = np.load(MAP / 'observed.npy', mmap_mode='r')
    assert scores.shape == (len(cells), 2112)
    assert json.loads((MAP/'identity.json').read_text())['model'] == MODEL
    examples = json.loads((EXAMPLES/'examples.json').read_text())
    assert examples['model'] == MODEL and len(examples['axes']) == 2112
    assert not examples['missing_capture_images']
    (destination/'examples.json').write_text(json.dumps(examples,separators=(',',':')))
    expanded=destination/'photos';expanded.mkdir(exist_ok=True)
    for axis in range(1,129):
        for item in examples['axes'][str(axis)]:
            source=EXAMPLES/item['image'];target=destination/item['image']
            if not target.exists() or sha(target)!=sha(source):shutil.copy2(source,target)

    positions = cells[['e', 'n']].to_numpy(dtype='<f4')
    bins = np.floor((positions[:, 0]-WEST)/STRIP).astype(np.int16)
    assert bins.min() >= 0 and bins.max() < (EAST-WEST)//STRIP
    files = []
    for part in range((EAST-WEST)//STRIP):
        selection = np.flatnonzero(bins == part)
        path = destination / f'cells_{part:02}.bin.gz'
        import gzip
        with path.open('wb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=6, mtime=0) as stream:
                stream.write(struct.pack('<I', len(selection)))
                for start in range(0, len(selection), 2048):
                    ids = selection[start:start+2048]
                    record = np.empty(len(ids), dtype=[('e','<f4'),('n','<f4'),('scores','<f2',(2112,))])
                    record['e'] = positions[ids, 0]
                    record['n'] = positions[ids, 1]
                    record['scores'] = scores[ids].astype('<f2')
                    stream.write(record.tobytes())
        assert path.stat().st_size < 25*1024*1024, (path, path.stat().st_size)
        files.append({'file':path.name,'cells':len(selection),'sha256':sha(path),'bytes':path.stat().st_size})

    # The visible shortlist is recomputed from the full 2,112-axis covariance
    # trace. National figures use every occupied cell with equal geographic weight.
    x = np.asarray(scores, dtype=np.float64)
    variances = x.var(axis=0)
    ranked = np.argsort(-variances, kind='stable')
    national = {'cells':len(cells),'total_variance':float(variances.sum()),
                'ranked_axes':[int(i+1) for i in ranked],
                'variance':[float(v) for v in variances]}
    (destination/'national.json').write_text(json.dumps(national,separators=(',',':')))

    # Sprite groups avoid thousands of individual public files and permit any
    # locally leading direction to display both score-selected photographs.
    tile_w,tile_h,cols,axes_per_sprite = 192,170,8,64
    sprites=[]
    for group in range((2112+axes_per_sprite-1)//axes_per_sprite):
        sheet=Image.new('RGB',(cols*tile_w,16*tile_h),'#111111')
        for offset in range(axes_per_sprite):
            axis=group*axes_per_sprite+offset+1
            if axis>2112:break
            for pole in range(2):
                item=examples['axes'][str(axis)][pole]
                source=EXAMPLES/item['image']
                with Image.open(source) as original:
                    picture=ImageOps.contain(original.convert('RGB'),(tile_w-4,tile_h-4))
                slot=offset*2+pole
                px=(slot%cols)*tile_w+(tile_w-picture.width)//2
                py=(slot//cols)*tile_h+(tile_h-picture.height)//2
                sheet.paste(picture,(px,py))
        path=destination/f'photos_{group:02}.webp'
        sheet.save(path,'WEBP',quality=78,method=5)
        assert path.stat().st_size<25*1024*1024
        sprites.append({'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size})

    meta={'model':MODEL,'axis_count':2112,'source_unit':'equal-weight occupied 500 m cells',
          'ranking':'descending variance of frozen observed direction scores within the viewport; share is axis variance divided by summed variance of all 2112 coordinates',
          'cell_score_type':'float16 little-endian, matching source score precision',
          'strip_west':WEST,'strip_width_m':STRIP,'strips':files,
          'record_bytes':8+2112*2,'national':national,'examples':{
              'selection':examples['selection'],'sample_rule':examples['sample_rule'],
              'tile_width':tile_w,'tile_height':tile_h,'columns':cols,
              'axes_per_sprite':axes_per_sprite,'sprites':sprites},
          'limitations':'map rankings use supported 500 m cell means, not each individual view; score-selected examples illustrate poles but do not certify semantic names',
          'expanded_example_axes':128}
    (destination/'DIRECTIONS.json').write_text(json.dumps(meta,separators=(',',':')))
    return {'receipt':'/atlas/directions/DIRECTIONS.json','model':MODEL,'strips':len(files),
            'sprites':len(sprites),'national_top':national['ranked_axes'][:12]}
