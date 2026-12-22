"""Identity-checked national study inputs; registration in v2/human_study_preparation_completion_20261007.md."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007')
DEFAULT_OUT = Path('/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1')
KEYS = ('capture_id', 'capture_e', 'capture_n')
OVERRIDE = {'outside_zone_nearest_building_distance_m', 'outside_zone_distance_status'}

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()

def dump(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(p)

def guard(out):
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))) * 1024
    if available < 32 * 2**30: raise RuntimeError('Less than 32 GiB system memory available')
    if shutil.disk_usage(out).free < 20 * 2**30: raise RuntimeError('Less than 20 GiB destination reserve')

def binding(paths):
    result = []
    for p in paths:
        p = Path(p).resolve(); st = p.stat()
        result.append(dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns))
    return result

def equal(a, b):
    # Arrow equality treats matching nulls correctly; numeric NaNs need explicit equality.
    if a.equals(b): return True
    try: return np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)
    except (TypeError, ValueError): return False

def merge(tables):
    out = tables[0]; origins = {c: 0 for c in out.column_names}
    for index, table in enumerate(tables[1:], 1):
        if len(table) != len(out): raise ValueError('Row count mismatch')
        for c in KEYS:
            if c in table.column_names and not equal(out[c], table[c]): raise ValueError('Identity mismatch: ' + c)
        if 'capture_id' not in table.column_names: raise ValueError('Missing capture_id')
        for c in table.column_names:
            if c in KEYS: continue
            if c in out.column_names:
                if c in OVERRIDE and index == 3:
                    out = out.set_column(out.column_names.index(c), c, table[c]); origins[c] = index
                elif not equal(out[c], table[c]): raise ValueError('Unregistered conflicting field: ' + c)
            else: out = out.append_column(c, table[c]); origins[c] = index
    xy = np.column_stack([out[c].to_numpy() for c in KEYS[1:]])
    out = out.append_column('candidate_coordinate_finite', pa.array(np.isfinite(xy).all(axis=1)))
    # Eligibility is not inferred from training support or national coverage.
    return out, origins

def flatten(record, prefix=''):
    result = {}
    for key, value in record.items():
        name = prefix + key
        if isinstance(value, dict): result.update(flatten(value, name + '__'))
        elif value is None or isinstance(value, (str, bool, int, float)): result[name] = value
        else: result[name] = json.dumps(value)
    return result

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, default=DEFAULT_OUT); args = ap.parse_args()
    out = args.out / 'captures'; out.mkdir(parents=True, exist_ok=True)
    sources = [BASE/'v1/capture_context', BASE/'completion_v1/capture_rasters', BASE/'completion_v1/capture_context_repairs', BASE/'completion_v1/zoning_validity']
    parts = [sorted(p.glob('part-*.parquet')) for p in sources]
    if any([p.name for p in parts[0]] != [p.name for p in pp] for pp in parts[1:]): raise ValueError('Part sets differ')
    contract = dict(sources=[str(p) for p in sources], inputs=binding([p for pp in parts for p in pp]), implementation_sha256=digest(__file__), population='Every canonical capture coordinate; no eligibility exclusions or thinning', coordinate_crs='EPSG:2056')
    receipt = out/'INPUTS.json'
    if receipt.exists() and json.loads(receipt.read_text()) != contract: raise ValueError('Changed-input resume refused')
    dump(receipt, contract)
    if (out/'DONE.json').exists(): print('Already complete', flush=True); return
    start = time.time(); total = 0; next_id = 0; counts = {}; fields = None
    for group in zip(*parts):
        guard(out); target = out/group[0].name; checkpoint = target.with_suffix('.json')
        if target.exists() and checkpoint.exists():
            stat = json.loads(checkpoint.read_text())
            if digest(target) != stat['sha256']: raise ValueError('Output digest mismatch')
        else:
            table, origins = merge([pq.read_table(p) for p in group]); ids = table['capture_id'].to_numpy()
            if not np.array_equal(ids, np.arange(next_id, next_id+len(ids))): raise ValueError('Capture IDs are not exhaustive and sequential')
            fields = dict(origins=origins, source_directories=contract['sources'], precedence={c: str(sources[3]) for c in OVERRIDE}, columns=[dict(name=f.name, type=str(f.type)) for f in table.schema])
            temporary = target.with_suffix('.tmp'); pq.write_table(table, temporary, compression='zstd'); temporary.replace(target)
            status = table['outside_zone_distance_status'].to_pylist()
            stat = dict(rows=len(table), first_id=int(ids[0]), last_id=int(ids[-1]), sha256=digest(target), zoning_status_counts={v: status.count(v) for v in set(status)})
            dump(checkpoint, stat)
        if stat['first_id'] != next_id: raise ValueError('Part identity sequence mismatch')
        total += stat['rows']; next_id = stat['last_id']+1
        for k,v in stat['zoning_status_counts'].items(): counts[k] = counts.get(k,0)+v
        if total % 500000 == 0: print(json.dumps(dict(rows=total, seconds=time.time()-start)), flush=True)
    if fields is None:
        table, origins = merge([pq.read_table(pp[0]) for pp in parts]); fields=dict(origins=origins,source_directories=contract['sources'],columns=[dict(name=f.name,type=str(f.type)) for f in table.schema])
    dump(out/'FIELDS.json', fields)
    dump(out/'DONE.json', dict(rows=total, parts=len(parts[0]), columns=len(fields['columns']), complete_population=True, eligibility_applied=False, zoning_status_counts=counts, seconds=time.time()-start, inputs_sha256=digest(receipt)))
    print((out/'DONE.json').read_text(), flush=True)

if __name__ == '__main__': main()
