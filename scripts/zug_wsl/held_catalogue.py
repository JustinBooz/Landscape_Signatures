#!/usr/bin/env python3
"""Complete national capture identities for conservative Zug novelty checks."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/captures_partition.parquet')
OUT = ROOT / 'v2_data/zug_wsl_20261102/held_national_provider_ids.parquet'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def main():
    receipt = OUT.with_suffix('.json')
    identity = dict(path=str(SOURCE), bytes=SOURCE.stat().st_size, mtime_ns=SOURCE.stat().st_mtime_ns,
                    script_sha256=sha(Path(__file__)))
    if receipt.exists() and OUT.exists():
        old = json.loads(receipt.read_text())
        if old['input_identity'] == identity and old['sha256'] == sha(OUT):
            print(json.dumps({'status': 'resumed_complete', 'captures': old['captures']})); return
        raise RuntimeError('National capture catalogue binding changed')
    temporary = OUT.with_suffix('.tmp.parquet')
    writer = None
    count = 0
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=200000, columns=['capture_key']):
        parts = pc.split_pattern(batch.column(0), pattern=':', max_splits=1)
        t = pa.table({'provider': pc.list_element(parts, 0), 'provider_id': pc.list_element(parts, 1)})
        if writer is None: writer = pq.ParquetWriter(temporary, t.schema, compression='zstd')
        writer.write_table(t); count += len(t)
    writer.close(); temporary.replace(OUT)
    receipt.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),
        input_identity=identity, source_sha256=sha(SOURCE), captures=count, sha256=sha(OUT),
        interpretation='Includes supported and unsupported national corpus captures. Held IDs are not independent new captures; unseen IDs still require cross-provider/near-duplicate/campaign audit.'), indent=2)+'\n')
    print(json.dumps({'captures': count, 'output': str(OUT)}))


if __name__ == '__main__': main()
