#!/usr/bin/env python3
"""Read-only source audit of one fixed first-panel original; no model or GPU work."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO/'graph_pipeline'),str(REPO/'scripts/archive_ingestion')]
import corpus_tars
from s37c_region_crop_select import square518
from extract_vitl_patch_stream import _decode


def digest(b):return hashlib.sha256(b).hexdigest()


def jpeg_metadata(b):
    with Image.open(io.BytesIO(b)) as im:
        return {'size':list(im.size),'mode':im.mode,'format':im.format,
                'exif_orientation':im.getexif().get(274),'quantization':getattr(im,'quantization',None)}


def main():
    base=REPO/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
    protocol=base/'local_perturbation_baseline_generation_01/protocol.json'
    out=base/'local_perturbation_pixel_audit';out.mkdir(exist_ok=True)
    x=json.loads(protocol.read_text())['examples'][0]
    start=time.monotonic();tar,path,status=corpus_tars.open_tar(embedding_file=x['stem']+'.pt')
    raw=None;seen=0
    with tar:
        for m in tar:
            seen+=1
            if m.name==x['member']:
                raw=tar.extractfile(m).read();offset=m.offset_data;member_size=m.size;break
    assert raw is not None
    cached=Path(x['cache_raw']['path']).read_bytes()
    row,decoded=_decode((x['local_row'],raw));assert row==x['local_row'] and decoded is not None
    with Image.open(io.BytesIO(raw)) as im:current=np.asarray(square518(im.convert('RGB')))
    with Image.open(io.BytesIO(cached)) as im:cache_crop=np.asarray(square518(im.convert('RGB')))
    with Image.open(x['canonical_crop']['path']) as im:staged=np.asarray(im.convert('RGB'))
    original=np.moveaxis(decoded,0,-1)
    arr=lambda a,b:{'equal':bool(np.array_equal(a,b)),'different_channel_values':int(np.count_nonzero(a!=b)),
                     'max_absolute_error':int(abs(a.astype(int)-b.astype(int)).max()),
                     'mean_absolute_error':float(abs(a.astype(float)-b.astype(float)).mean())}
    report={'image_uid':x['image_uid'],'member':x['member'],'stem':x['stem'],
        'protocol_sha256':digest(protocol.read_bytes()),'tar':str(path),'status':status,
        'tar_size':Path(path).stat().st_size,'tar_mtime_ns':Path(path).stat().st_mtime_ns,
        'headers_read_until_member':seen,'offset_data':offset,'member_size':member_size,
        'canonical_member_sha256':digest(raw),'cached_jpeg_sha256':digest(cached),
        'raw_bytes_equal':raw==cached,'canonical_jpeg_metadata':jpeg_metadata(raw),
        'cached_jpeg_metadata':jpeg_metadata(cached),'producer_decode_vs_square518':arr(original,current),
        'producer_decode_vs_cached_crop':arr(original,cache_crop),'producer_decode_vs_staged_png':arr(original,staged),
        'seconds':time.monotonic()-start,
        'inputs':{str(p):digest(p.read_bytes()) for p in [Path(__file__),Path(_decode.__code__.co_filename),Path(square518.__code__.co_filename),Path(corpus_tars.__file__)]}}
    (out/'canonical_member.jpg').write_bytes(raw)
    Image.fromarray(original).save(out/'producer_crop.png')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['raw_bytes_equal','producer_decode_vs_square518','producer_decode_vs_cached_crop','producer_decode_vs_staged_png','seconds']}))


if __name__=='__main__':main()
