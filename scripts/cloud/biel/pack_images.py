"""Create cloud transfer shards containing only admitted original JPEG bytes.

Canonical decode is CPU-only and bitwise checked against the upstream decoder
in tests. No re-encoding, no EXIF reinterpretation, no masks or teacher inference.
Every candidate remains in indexed_candidates; this is a separate byte payload.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import digest, save_json, sha
from collection import atomic_parquet
from pixels import decode,stat_key,decoder_identity

VERSION = 'biel_cloud_pixels_v1'


def select_for_transfer(candidates):
    # Preserve the existing mask exclusions of native observations. Acquisition
    # rows have no mask verdict yet. A fresh teacher pass cannot rehabilitate a
    # historically excluded native observation as a side effect of migration.
    native = candidates.generation.eq('native_corpus')
    allowed = ~native | candidates.historical_mask_eligible.fillna(False)
    return candidates[candidates.metadata_admissible & allowed].copy()


def inspect_jpeg(row,b):
    rec=dict(observation_id=row['observation_id'],jpeg_sha256=hashlib.sha256(b).hexdigest())
    reference=row.get('reference_jpeg_sha256')
    if pd.notna(reference) and rec['jpeg_sha256']!=reference:
        raise ValueError('cached JPEG differs from original cache receipt')
    try:
        chw,w,h=decode(b)
    except Exception as e:
        rec.update(pixel_status='decode_failed',failure=f'{type(e).__name__}: {e}')
        return row,b,rec
    pixel_sha=hashlib.sha256(chw.tobytes()).hexdigest()
    reference=row.get('reference_pixel_sha256')
    if pd.notna(reference) and pixel_sha!=reference:
        raise ValueError('cached pixels differ from verified native scene')
    rec.update(pixel_status='decoded',pixel_sha256=pixel_sha,stored_width=w,stored_height=h)
    return row,b,rec


def decoded_rows(source,rows,workers):
    """One sequential disk reader, bounded parallel decode/hash, ordered writes."""
    pending=deque();iterator=iter(sorted(rows,key=lambda r:int(r['verified_offset'])))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        exhausted=False
        while pending or not exhausted:
            while len(pending)<4*workers and not exhausted:
                row=next(iterator,None)
                if row is None:exhausted=True;break
                source.seek(int(row['verified_offset']));b=source.read(int(row['verified_size']))
                if len(b)!=int(row['verified_size']):raise ValueError('short JPEG read')
                pending.append(pool.submit(inspect_jpeg,row,b))
            if pending:yield pending.popleft().result()


def pack_one(path, rows, out, binding, expected_stat, workers=4):
    key = digest(str(path)); shard = out/'images'/f'{key}.tar'
    table = out/'pixel_checkpoints'/f'{key}.parquet'; receipt=table.with_suffix('.json')
    dependency = dict(binding=binding, source_path=str(path), source_stat=expected_stat,
                      observations=sorted(r['observation_id'] for r in rows))
    if stat_key(path) != expected_stat: raise ValueError(f'source archive changed: {path}')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['dependencies'] != dependency: raise ValueError(f'stale pixel checkpoint: {path}')
        if sha(table)!=old['table_sha256'] or sha(shard)!=old['archive_sha256']:
            raise ValueError(f'corrupt pixel checkpoint: {path}')
        return pd.read_parquet(table), old
    tmp=shard.with_suffix('.tmp.tar'); records=[]
    with open(path,'rb') as source, tarfile.open(tmp,'w',format=tarfile.USTAR_FORMAT) as target:
        for row,b,rec in decoded_rows(source,rows,workers):
            if rec['pixel_status']!='decoded':records.append(rec);continue
            name=row['observation_id']+'.jpg'
            info=tarfile.TarInfo(name);info.size=len(b);info.mode=0o644;info.mtime=0
            offset=target.offset+512
            target.addfile(info,io.BytesIO(b))
            rec.update(payload_archive='images/'+shard.name,
                payload_member=name,payload_offset=offset,payload_size=len(b))
            records.append(rec)
    if stat_key(path)!=expected_stat: raise ValueError(f'source archive changed while packing: {path}')
    os.replace(tmp,shard)
    df=pd.DataFrame(records);atomic_parquet(df,table)
    rec=dict(dependencies=dependency,table_sha256=sha(table),archive_sha256=sha(shard),
        bytes=shard.stat().st_size,rows=len(df),decoded=int(df.pixel_status.eq('decoded').sum()),
        payload_archive='images/'+shard.name)
    save_json(receipt,rec)
    return df,rec


def run(root,out,workers):
    start=time.monotonic()
    index=json.loads((root/'archive_index.json').read_text())
    if sha(root/'indexed_candidates.parquet')!=index['output_sha256']:
        raise ValueError('indexed manifest changed')
    candidates=pd.read_parquet(root/'indexed_candidates.parquet')
    selected=select_for_transfer(candidates)
    binding=dict(version=VERSION,archive_index_sha256=sha(root/'archive_index.json'),
        decoder=decoder_identity(),
        code={n:sha(Path(__file__).with_name(n)) for n in ('pack_images.py','pixels.py','archive_index.py','collection.py','common.py')})
    for name in ('images','pixel_checkpoints'): (out/name).mkdir(parents=True,exist_ok=True)
    groups=list(selected.groupby('archive_path',sort=True))
    def work(group):
        path,frame=group
        previous=json.loads((root/'archive_checkpoints'/f'{digest(path)}.json').read_text())
        if previous['dependencies']['binding']!=index['binding']:
            raise ValueError('stale archive metadata')
        return pack_one(path,frame.to_dict('records'),out,binding,previous['dependencies']['stat'],workers)
    tables=[]; receipts=[]
    for i,group in enumerate(groups):
        df,rec=work(group);tables.append(df);receipts.append(rec)
        print(f'pixel packing {i+1}/{len(groups)} archives, {sum(r["decoded"] for r in receipts)} images',flush=True)
    pixels=pd.concat(tables,ignore_index=True)
    frame=selected.merge(pixels,on='observation_id',validate='one_to_one',suffixes=('_previous',''))
    good=frame[frame.pixel_status.eq('decoded')]
    # Keep ALL observation/metadata links, including exact pixel duplicates.
    # Visual extraction may share a pixel result; geometry also binds FOV/frame.
    frame['pixel_observation_count']=frame.groupby('pixel_sha256').observation_id.transform('size').astype('Int64')
    atomic_parquet(frame,out/'images.parquet')
    files={r['payload_archive']:dict(bytes=r['bytes'],sha256=r['archive_sha256']) for r in receipts}
    files['images.parquet']=dict(bytes=(out/'images.parquet').stat().st_size,sha256=sha(out/'images.parquet'))
    save_json(out/'images.json',dict(status='image_payload_complete',binding=binding,files=files,
        selected_renditions=len(frame),decoded=int(len(good)),unique_pixels=int(good.pixel_sha256.nunique()),
        duplicate_pixel_renditions=int(good.pixel_sha256.duplicated().sum()),
        historical_mask_exclusions_preserved=int((candidates.generation.eq('native_corpus') &
            ~candidates.historical_mask_eligible.fillna(False)).sum()),
        decode_failures=int(frame.pixel_status.ne('decoded').sum()),bytes=sum(x['bytes'] for x in files.values()),
        masks='not_extracted',teacher_extraction='not_run',seconds=round(time.monotonic()-start,3)))
    print(f'pixel payload complete: {len(good)} decoded, {good.pixel_sha256.nunique()} unique canonical pixels',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.pack.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.root,a.out,a.workers)
