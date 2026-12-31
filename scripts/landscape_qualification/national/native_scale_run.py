#!/usr/bin/env python3
"""Admitted native capture-mean, grouped diagonal FP64 moments (Task 13 companion).

One variant per invocation. The source digest covers the exact interpreted FP16
rows, not the whole native bank. No capture-mean materialization is retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step13_remaining_families_20261231')
WORK = Path('/media/jubooz/DISK_1/landscape_native_scale_work_20261231')
BINDING = E/'native_source_binding.json'
MAPPING = E/'native_population/mapping.npz'
PROTOCOL = Path('/home/jubooz/landscape_signatures/v2/step13_native_scale_protocol_20261231.md')
GIB = 1024**3
VARIANTS = ('7b_v2', 'aim_v2', 'vjepa2_v2')


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    sync_dir(path.parent)


def save_npz(path: Path, **arrays: np.ndarray) -> str:
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    digest = sha_file(tmp)
    tmp.replace(path)
    sync_dir(path.parent)
    return digest


def merge(n0, m0, s0, n1, m1, s1):
    n = n0+n1
    d = m1-m0
    return n, m0+d*(n1/n)[..., None], s0+s1+d*d*(n0*n1/n)[..., None]


def moments(values: np.ndarray, labels: np.ndarray):
    """Centered two-pass group M2; caller permits mutation of values."""
    order = np.argsort(labels, kind='stable')
    values = values[order]
    sorted_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_labels))+1]
    n = np.diff(np.r_[starts, len(values)]).astype(np.int64)
    mean = np.add.reduceat(values, starts, axis=0)/n[:, None]
    values -= np.repeat(mean, n, axis=0)
    np.square(values, out=values)
    m2 = np.add.reduceat(values, starts, axis=0)
    return sorted_labels[starts], n, mean, m2


def available_ram() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def process_rss() -> int:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])*1024
    raise RuntimeError('VmRSS unavailable')


def free_bytes(path: Path) -> int:
    stat = os.statvfs(path)
    return stat.f_bavail*stat.f_frsize


def process_io() -> dict:
    out = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        name, value = line.split(':',1)
        if name in ('read_bytes','write_bytes','rchar','wchar'):
            out[name] = int(value)
    return out


def source_stat(path: Path) -> dict:
    st = path.stat()
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'dev': st.st_dev, 'ino': st.st_ino}


def apply_postimage(work: Path, receipts: Path, mean, m2, counts) -> dict:
    journal = work/'postimage.npz'
    with np.load(journal, allow_pickle=False) as z:
        g = z['group_index']
        n1, m1, s1 = z['n'], z['mean'], z['m2']
        state = json.loads(bytes(z['state_json']).decode())
        receipt = json.loads(bytes(z['receipt_json']).decode())
        digest_receipt = receipts/f"batch_{receipt['batch']:04d}_journal.json"
        if not digest_receipt.exists():
            raise IOError('Journal digest receipt missing')
        if json.loads(digest_receipt.read_text())['sha256'] != sha_file(journal):
            raise IOError('Journal digest mismatch')
        mean[g], m2[g], counts[g] = m1, s1, n1
        for array, filename in ((mean,'mean.npy'), (m2,'m2.npy'), (counts,'n.npy')):
            array.flush()
            with (work/filename).open('rb') as f:
                os.fsync(f.fileno())
        if not (np.array_equal(mean[g], m1) and np.array_equal(m2[g], s1)
                and np.array_equal(counts[g], n1)):
            raise IOError('Postimage readback mismatch')
    save_json(receipts/f"batch_{receipt['batch']:04d}.json", receipt)
    save_json(work/'progress.json', state)
    journal.unlink()
    sync_dir(work)
    return state


def load_mapping(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        r = {k:z[k] for k in z.files}
    required = {'capture_id','offsets','row_7b_v2','row_aim_v2','row_vjepa2_v2',
                'cell_col','cell_row','source_code','block_id','n_views'}
    if not required <= set(r):
        raise ValueError(f'Mapping missing: {sorted(required-set(r))}')
    n = len(r['capture_id'])
    if n != 2_829_796 or len(r['offsets']) != n+1 or int(r['offsets'][0]) != 0:
        raise ValueError('Capture population or offsets mismatch')
    if np.any(np.diff(r['offsets']) <= 0) or int(r['offsets'][-1]) != 5_047_131:
        raise ValueError('View population or nonempty offsets mismatch')
    if not np.array_equal(np.diff(r['offsets']), r['n_views']):
        raise ValueError('n_views disagrees with offsets')
    if len(np.unique(r['capture_id'])) != n:
        raise ValueError('Duplicate capture ID')
    for field in required-{'offsets'}:
        expected = 5_047_131 if field.startswith('row_') else n
        if len(r[field]) != expected:
            raise ValueError(f'{field} length mismatch')
    for field in ('row_7b_v2','row_aim_v2','row_vjepa2_v2'):
        if np.any(r[field] < 0) or np.any(r[field] >= 16_576_564):
            raise ValueError(f'{field} row out of bounds')
    return r


def capture_means(bank, rows: np.ndarray, ends: np.ndarray, *, fixture_limit=64):
    """Read exact selected FP16 row bytes, then FP64 capture means."""
    raw = np.asarray(bank[rows], dtype=np.float16)
    if raw.shape[0] != int(ends[-1]) or not np.isfinite(raw).all():
        raise ValueError('Nonfinite or incomplete native views')
    if np.any(np.count_nonzero(raw, axis=1)==0):
        raise ValueError('Zero admitted native view vector')
    digest = hashlib.sha256()
    digest.update(np.asarray(rows, dtype='<i8').tobytes())
    digest.update(raw.tobytes(order='C'))
    x = raw.astype(np.float64)
    starts = np.r_[0, ends[:-1]]
    means = np.add.reduceat(x, starts, axis=0)/np.diff(np.r_[0, ends])[:,None]
    if not np.isfinite(means).all() or np.any(np.einsum('ij,ij->i', means, means)==0):
        raise ValueError('Nonfinite or zero capture mean')
    end_fixture = int(ends[min(fixture_limit,len(ends))-1])
    fixture = {'rows':rows[:end_fixture].copy(), 'raw_views':raw[:end_fixture].copy(),
               'ends':ends[:min(fixture_limit,len(ends))].copy(),
               'means':means[:min(fixture_limit,len(ends))].copy()}
    return means, digest.hexdigest(), int(raw.nbytes), fixture


def crossbatch_fixture(r: dict, q: np.ndarray, local_group: np.ndarray,
                       selected_group: int, capture_mean: np.ndarray,
                       row: np.ndarray, group_key: int) -> dict:
    """All captures of one shared group in this batch, with exact view references."""
    take = np.flatnonzero(local_group==selected_group)
    offsets = r['offsets']
    selected = q[take]
    lengths = r['n_views'][selected].astype(np.int64)
    view_rows = np.concatenate([row[offsets[i]:offsets[i+1]] for i in selected])
    return {'capture_id':r['capture_id'][selected],
            'capture_index':selected.astype(np.int64),
            'group_index':np.asarray([selected_group],dtype=np.int64),
            'group_key':np.asarray([group_key],dtype=np.int64),
            'view_offsets':np.r_[0,np.cumsum(lengths)],
            'native_rows':view_rows.astype(np.int64),
            'capture_mean':capture_mean[take].copy()}


def capture_order(r: dict) -> np.ndarray:
    """Common capture order derived only from DINO native view row positions."""
    mins = np.minimum.reduceat(r['row_7b_v2'], r['offsets'][:-1])
    return np.lexsort((r['capture_id'], mins))


def run(variant: str, stop_after: int, admission_path: Path) -> None:
    t0 = time.monotonic()
    if variant not in VARIANTS or stop_after < 0:
        raise ValueError('Invalid variant or stop-after count')
    admission = json.loads(admission_path.read_text())
    if (admission.get('feature_access_admitted') is not True or
            admission.get('admitted') is not True or
            admission.get('variant') not in (variant, 'all')):
        raise PermissionError('Exact native feature admission missing')
    if admission.get('mapping_sha256') != sha_file(MAPPING) or admission.get('binding_sha256') != sha_file(BINDING):
        raise PermissionError('Admission metadata digest mismatch')
    if admission.get('protocol_sha256') != sha_file(PROTOCOL):
        raise PermissionError('Protocol digest mismatch')
    r = load_mapping(MAPPING)
    bank_def = json.loads(BINDING.read_text())['banks'][variant]
    shape = tuple(bank_def['shape'])
    if shape[0] != 16_576_564 or bank_def['dtype'] != 'float16':
        raise ValueError('Unexpected native bank format')
    feature = Path(bank_def['feature_path'])
    before = source_stat(feature)
    if before['size'] != int(bank_def['logical_bytes']):
        raise ValueError('Native source size mismatch')
    if admission.get('source_stats',{}).get(variant) != before:
        raise PermissionError('Exact admitted source stat mismatch')
    row = r['row_'+variant].astype(np.int64, copy=False)
    offsets = r['offsets'].astype(np.int64, copy=False)
    # This order is shared by every variant; their individual native row orders differ.
    order = capture_order(r)
    key = (((r['cell_row'].astype(np.int64)*702+r['cell_col'])*8+
            r['source_code'])*100_000_000+r['block_id'])*2+(r['n_views']==1)
    unique, inverse, expected = np.unique(key, return_inverse=True, return_counts=True)
    dim = shape[1]
    work = WORK/variant
    receipts = E/'native_run'/variant
    work.mkdir(parents=True,exist_ok=True)
    receipts.mkdir(parents=True,exist_ok=True)
    binding = {'variant':variant,'mapping_sha256':admission['mapping_sha256'],
               'source_binding_sha256':admission['binding_sha256'],
               'protocol_sha256':admission['protocol_sha256'],
               'admission_sha256':sha_file(admission_path),'source_stat':before,
               'script_sha256':sha_file(Path(__file__)), 'capture_count':len(order),
               'view_count':len(row),'group_count':len(unique),'dimension':dim,
               'batch_size':8192,'order':'minimum native 7b row, then capture_id'}
    bpath = work/'binding.json'
    if bpath.exists():
        if json.loads(bpath.read_text()) != binding:
            raise ValueError('Resume binding changed')
    else:
        save_json(bpath,binding)
    # Reserve practical headroom for the output bank, journal and process.
    output_bytes = len(unique)*dim*16+len(unique)*8
    missing = 0 if (work/'allocated.json').exists() else output_bytes
    if free_bytes(work)-missing < 40*GIB:
        raise MemoryError('DISK_1 would fall below 40 GiB free')
    if available_ram() < 24*GIB or process_rss() > 60*GIB:
        raise MemoryError('RAM available headroom below 24 GiB or process RSS exceeds 60 GiB')
    if not (work/'allocated.json').exists():
        if (work/'postimage.npz').exists() or (work/'progress.json').exists():
            raise ValueError('Partial allocation without receipt')
        save_npz(work/'groups.npz',key=unique,expected_n=expected)
        for name,dtype,layout in (('mean',np.float64,(len(unique),dim)),
                                  ('m2',np.float64,(len(unique),dim)),('n',np.int64,(len(unique),))):
            a = np.lib.format.open_memmap(work/f'{name}.npy',mode='w+',dtype=dtype,shape=layout)
            a.flush()
            del a
        save_json(work/'allocated.json',{'groups':len(unique),'dimension':dim,'complete':True})
    mean = np.load(work/'mean.npy',mmap_mode='r+')
    m2 = np.load(work/'m2.npy',mmap_mode='r+')
    counts = np.load(work/'n.npy',mmap_mode='r+')
    if (work/'postimage.npz').exists():
        state = apply_postimage(work,receipts,mean,m2,counts)
    elif (work/'progress.json').exists():
        state = json.loads((work/'progress.json').read_text())
    else:
        state = {'next_batch':0,'global_n':0,'global_mean':[0.0]*dim,
                 'global_m2':[0.0]*dim,'source_chain_sha256':hashlib.sha256(b'').hexdigest(),
                 'selected_fp16_bytes':0,'wall_seconds_batches':0.0}
    first = int(state['next_batch'])
    total_batches = (len(order)+8191)//8192
    if first > total_batches:
        raise ValueError('Checkpoint beyond population')
    gn = np.int64(state['global_n'])
    gm = np.asarray(state['global_mean'],dtype=np.float64)
    gs = np.asarray(state['global_m2'],dtype=np.float64)
    overlap = np.intersect1d(inverse[order[:8192]],inverse[order[8192:16384]])
    overlap_group = int(overlap[0]) if len(overlap) else None
    bank = np.memmap(feature,mode='r',dtype='<f2',shape=shape)
    for batch in range(first,min(stop_after,total_batches)):
        if available_ram() < 24*GIB or process_rss() > 60*GIB or free_bytes(work) < 42*GIB:
            raise MemoryError('Batch would violate 24 GiB available RAM, 60 GiB process RSS or 40 GiB disk headroom')
        bt = time.monotonic()
        io_before = process_io()
        q = order[batch*8192:(batch+1)*8192]
        lengths = r['n_views'][q].astype(np.int64)
        ends = np.cumsum(lengths)
        view_positions = np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in q])
        selected_rows = row[view_positions]
        x,digest,selected_bytes,fixture = capture_means(bank,selected_rows,ends)
        # Global accumulator sees capture means only; grouping has no role in it.
        bm = x.mean(axis=0)
        centered = x-bm
        bs = np.einsum('ij,ij->j',centered,centered)
        gn,gm,gs = merge(gn,gm,gs,np.int64(len(q)),bm,bs)
        g,n,mm,ss = moments(x,inverse[q])
        nn,new_mean,new_m2 = merge(counts[g],mean[g],m2[g],n,mm,ss)
        if not (np.isfinite(new_mean).all() and np.isfinite(new_m2).all() and
                np.all(new_m2 >= 0)):
            raise ValueError('Invalid merged moments')
        if batch == 0:
            save_npz(receipts/'first_batch_oracle.npz',capture_id=r['capture_id'][q[:64]],
                     group_key=key[q[:64]],group_inverse=inverse[q[:64]],
                     **fixture)
        if batch in (0,1) and overlap_group is not None:
            save_npz(receipts/f'crossbatch_{batch:04d}.npz',
                     **crossbatch_fixture(r,q,inverse[q],overlap_group,x,row,int(unique[overlap_group])))
        chain = hashlib.sha256(bytes.fromhex(state['source_chain_sha256'])+
                               batch.to_bytes(8,'little')+bytes.fromhex(digest)).hexdigest()
        elapsed = time.monotonic()-bt
        next_state = {'next_batch':batch+1,'global_n':int(gn),'global_mean':gm.tolist(),
                      'global_m2':gs.tolist(),'source_chain_sha256':chain,
                      'selected_fp16_bytes':int(state['selected_fp16_bytes'])+selected_bytes,
                      'wall_seconds_batches':float(state['wall_seconds_batches'])+elapsed}
        receipt = {'batch':batch,'captures':len(q),'views':len(selected_rows),
                   'selected_fp16_bytes':selected_bytes,'selected_rows_sha256':digest,
                   'source_chain_sha256':chain,'source_stat_before':before,
                   'source_stat_after':source_stat(feature),'compute_seconds':elapsed,
                   'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   'groups_touched':len(g),'cumulative_captures':int(gn)}
        if receipt['source_stat_after'] != before:
            raise IOError('Native source changed during batch')
        save_npz(work/'postimage.npz',group_index=g,n=nn,mean=new_mean,m2=new_m2,
                 state_json=np.frombuffer(json.dumps(next_state,allow_nan=False).encode(),dtype=np.uint8),
                 receipt_json=np.frombuffer(json.dumps(receipt,allow_nan=False).encode(),dtype=np.uint8))
        # Journal is fsynced and hashed before any mutable output page changes.
        receipt['postimage_sha256'] = sha_file(work/'postimage.npz')
        # Store digest in a side receipt; replay verifies it before applying.
        save_json(receipts/f'batch_{batch:04d}_journal.json',{'sha256':receipt['postimage_sha256']})
        state = apply_postimage(work,receipts,mean,m2,counts)
        io_after = process_io()
        save_json(receipts/f'batch_{batch:04d}_operation.json',
                  {'batch':batch,'full_operation_seconds':time.monotonic()-bt,
                   'io_delta':{k:io_after[k]-io_before[k] for k in io_before},
                   'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   'includes':'selected source read, FP64 averaging, grouped/global moments, journal write, output flush/fsync and postimage readback'})
        print(json.dumps({'event':'batch_complete',**receipt}),flush=True)
    if state['next_batch'] == total_batches:
        if int(state['global_n']) != len(order) or not np.array_equal(counts,expected):
            raise ValueError('Final capture/group count mismatch')
        after = source_stat(feature)
        if after != before:
            raise IOError('Native source changed')
        outputs = []
        for name in ('mean.npy','m2.npy','n.npy','groups.npz','progress.json','binding.json'):
            p=work/name
            outputs.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha_file(p)})
        save_json(receipts/'complete.json',{'complete':True,'variant':variant,
                 'captures':len(order),'views':len(row),'groups':len(unique),
                 'selected_fp16_bytes':state['selected_fp16_bytes'],
                 'source_digest_scope':'chain of batch SHA256 over ordered int64 row IDs and exact interpreted FP16 row bytes; not full bank digest',
                 'source_chain_sha256':state['source_chain_sha256'],
                 'source_stat_before_after':before,'outputs':outputs,
                 'wall_seconds_this_invocation':time.monotonic()-t0,
                 'wall_seconds_batches':state['wall_seconds_batches'],
                 'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    print(json.dumps({'event':'invocation_complete','variant':variant,
                      'next_batch':state['next_batch'],'total_batches':total_batches,
                      'seconds':time.monotonic()-t0}),flush=True)


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--stop-after',type=int,required=True,
                   help='Exclusive absolute batch index; 1 runs first batch, larger resumes')
    p.add_argument('--admission',type=Path,required=True)
    a=p.parse_args()
    run(a.variant,a.stop_after,a.admission)


if __name__=='__main__':
    main()
