"""Hash acquired archives needed by eligible Biel crops, without copying imagery.

This is a transfer inventory, not a teacher-generation or eligibility receipt.
Some archives ALSO contain excluded crops; collection_manifest.eligible remains
the authoritative row filter. No Bing-only archive is added.
"""
import argparse
import json
from pathlib import Path
import time
from common import sha, save_json

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('prep', type=Path)
    a = ap.parse_args()
    rows = json.loads((a.prep / 'expansion_archives.json').read_text())
    progress = a.prep / 'expansion_hash_progress.json'
    cache = json.loads(progress.read_text()) if progress.exists() else {}
    root = Path('/media/jubooz/Data_1/biel_acquisition_20260930')
    result = []
    for i, row in enumerate(rows):
        p = Path(row['path']); st = p.stat()
        stamp = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        old = cache.get(str(p), {})
        h = old.get('sha256') if old.get('stat') == stamp else sha(p)
        st2 = p.stat()
        if stamp != [st2.st_size, st2.st_mtime_ns, st2.st_ctime_ns]:
            raise ValueError(f'archive changed while hashing: {p}')
        cache[str(p)] = dict(stat=stamp, sha256=h); save_json(progress, cache)
        result.append(dict(path=p.relative_to(root).as_posix(), bytes=st.st_size, sha256=h,
                           eligible_crops=row['eligible_crops'], eligible_jpeg_bytes=row['eligible_jpeg_bytes']))
        print(time.strftime('%H:%M:%S'), f'archive {i+1}/{len(rows)} {p.name}', flush=True)
    save_json(a.prep / 'expansion_transfer_manifest.json', dict(status='inventory_complete',
              source_root=str(root), files=result, required_row_filter='collection_manifest.parquet: eligible == true',
              teacher_preprocessing='not_complete', new_training_population='not_frozen'))
    with (a.prep / 'expansion_rsync_files.txt').open('w') as f:
        for row in result: f.write(row['path'] + '\n')
