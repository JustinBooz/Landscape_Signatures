"""Two-pass streamed exact first-moment map F: observed nodes × fit rows.

F[o,i] is the sum over every original fitting attachment candidate ending at
node o of (g_i/G)*first(endpoint).  Duplicate endpoints/candidates and exact
zeros are retained in the raw CSR; sparse multiplication sums them.  No
attachment is replaced by a mean position.  The full graph is unchanged: O
only compresses the observation RHS.  Caller owns source binding and inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def _sha(path: Path, block=8<<20):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(block):h.update(b)
    return h.hexdigest()


def _save_json(path, obj):
    tmp=Path(str(path)+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def _positions(observed, node, contribution):
    node=np.asarray(node)
    if node.dtype.kind not in 'iu' or np.any(node<0):
        raise ValueError('invalid original node ID')
    pos=np.searchsorted(observed,node)
    inside=(pos<len(observed))
    inside[inside]=observed[pos[inside]]==node[inside]
    if np.any(~inside & (contribution!=0.)):
        raise ValueError('nonzero attachment endpoint missing from compact R support')
    return pos[inside],inside


def _digest(ids, chunk):
    h=hashlib.sha256()
    for arr in (ids,chunk.candidate_ptr,chunk.u,chunk.v,chunk.first,chunk.g):
        a=np.ascontiguousarray(arr)
        h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def _check_chunk(chunk, ids, n_nodes, fit_rows, G):
    ids=np.asarray(ids)
    ptr=np.asarray(chunk.candidate_ptr)
    u=np.asarray(chunk.u);v=np.asarray(chunk.v)
    first=np.asarray(chunk.first);g=np.asarray(chunk.g)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or
            ptr.shape!=(len(ids)+1,) or ptr.dtype.kind not in 'iu' or
            ptr[0]!=0 or ptr[-1]!=len(u) or np.any(np.diff(ptr)<0) or
            len(v)!=len(u) or u.dtype.kind not in 'iu' or v.dtype.kind not in 'iu' or
            first.shape!=(len(u),2) or first.dtype!=np.float64 or
            g.shape!=(len(ids),) or g.dtype!=np.float64 or
            np.any(ids<0) or np.any(ids>=fit_rows) or
            np.any(u<0) or np.any(v<0) or np.any(u>=n_nodes) or np.any(v>=n_nodes) or
            np.any(~np.isfinite(first)) or np.any(first<0) or
            np.any(~np.isfinite(g)) or np.any(g<0) or
            np.any(np.diff(ptr)==0)):
        raise ValueError('invalid original fit first moments, IDs or weights')
    if len(np.unique(ids))!=len(ids):
        raise ValueError('duplicate fit row within chunk')
    row=np.searchsorted(ptr[1:],np.arange(len(u)),side='right')
    mass=np.zeros(len(ids),np.float64)
    np.add.at(mass,row,first.sum(axis=1))
    if np.any(np.abs(mass-1.)>1e-10):
        raise ValueError('capture first moments do not sum to one')
    return ids,ptr,u,v,first,g


def _place(local, columns, weights, cursor, out_indices, out_values):
    """Place one endpoint tile at unique CSR positions, including duplicates."""
    order=np.argsort(local,kind='stable')
    rows=local[order]
    unique,starts,counts=np.unique(rows,return_index=True,return_counts=True)
    bases=np.repeat(cursor[unique],counts)
    offsets=np.arange(len(rows))-np.repeat(starts,counts)
    positions=bases+offsets
    out_indices[positions]=columns[order]
    out_values[positions]=weights[order]
    cursor[unique]+=counts


def _row_sums(ptr,values):
    result=np.zeros(len(ptr)-1,np.float64)
    nonempty=np.flatnonzero(np.diff(ptr))
    if len(nonempty):result[nonempty]=np.add.reduceat(values,ptr[nonempty])
    return result


def _seeded_h0_gate(got, rhs):
    """Require both nodewise and global relative accuracy of saved H0 RHS."""
    got=np.asarray(got,np.float64);rhs=np.asarray(rhs,np.float64)
    if got.shape!=rhs.shape or got.ndim!=1 or not np.isfinite(got).all() or not np.isfinite(rhs).all():
        raise ValueError('invalid seeded H0 comparison vectors')
    diff=np.abs(got-rhs)
    limit=1e-12+1e-10*np.maximum(np.abs(got),np.abs(rhs))
    reference_norm=float(np.linalg.norm(rhs))
    error_norm=float(np.linalg.norm(got-rhs))
    relative_l2=error_norm/reference_norm if reference_norm else (0. if error_norm==0 else float('inf'))
    result=dict(max_absolute_error=float(np.max(diff,initial=0.)),
                max_scaled_error=float(np.max(diff/limit,initial=0.)),
                reference_l2=reference_norm,error_l2=error_norm,
                relative_l2=relative_l2)
    if result['max_scaled_error']>1. or relative_l2>1e-10:
        raise ValueError('seeded H0 differs from original scatter RHS: '
                         f'max_scaled={result["max_scaled_error"]} relative_l2={relative_l2}')
    return result


def build_first_moment_map(chunks_factory, observed_nodes, *, n_nodes, fit_rows, G,
                           output_dir, source_binding, r_row_mass,
                           seed_h0=None, seed_rhs_compact=None, tile=8192,
                           write_complete=True, guard=None):
    """Build fail-closed disk CSR from a repeatable ``(chunk,fit_ids)`` factory.

    ``r_row_mass`` is the original full-R row sum indexed by compact O.  A
    national admission should also supply one bound fit H0 column and the
    independently saved compact H0 RHS.  This routine never reads outcomes.
    """
    obs=np.asarray(observed_nodes)
    r_mass=np.asarray(r_row_mass)
    if (obs.ndim!=1 or obs.dtype.kind not in 'iu' or len(obs)<1 or
            np.any(obs<0) or np.any(obs>=n_nodes) or np.any(np.diff(obs)<=0) or
            r_mass.shape!=(len(obs),) or r_mass.dtype!=np.float64 or
            np.any(~np.isfinite(r_mass)) or np.any(r_mass<0) or
            not callable(chunks_factory) or not np.isfinite(G) or G<=0 or
            fit_rows<1 or tile<1 or not isinstance(source_binding,dict) or
            not source_binding):
        raise ValueError('invalid compact map binding or original R mass')
    if (seed_h0 is None)!=(seed_rhs_compact is None):
        raise ValueError('seeded H0 input and independent RHS must be paired')
    out=Path(output_dir)
    if out.exists() and any(x.name not in {'registration.json','preparation.json'}
                            for x in out.iterdir()):
        raise FileExistsError('first-moment output already exists; preserve it')
    out.mkdir(parents=True,exist_ok=True)
    part=out/'partial';part.mkdir()
    seen=np.zeros(fit_rows,bool)
    expected_cols=np.zeros(fit_rows,np.float64)
    counts=np.zeros(len(obs),np.int64)
    digests=[];candidates=0;skipped_zero_endpoints=0
    for chunk,ids in chunks_factory():
        if guard is not None:guard()
        ids,ptr,u,v,first,g=_check_chunk(chunk,ids,n_nodes,fit_rows,G)
        if np.any(seen[ids]):raise ValueError('duplicate original fit row across chunks')
        seen[ids]=True;expected_cols[ids]=g/G
        digests.append(_digest(ids,chunk))
        candidates+=len(u)
        for lo in range(0,len(u),tile):
            hi=min(lo+tile,len(u))
            row=np.searchsorted(ptr[1:],np.arange(lo,hi),side='right')
            wt=g[row]/G
            pu,inside_u=_positions(obs,u[lo:hi],wt*first[lo:hi,0])
            pv,inside_v=_positions(obs,v[lo:hi],wt*first[lo:hi,1])
            np.add.at(counts,pu,1);np.add.at(counts,pv,1)
            skipped_zero_endpoints+=int((~inside_u).sum()+(~inside_v).sum())
    if not seen.all() or not candidates:
        raise ValueError('original fit population is incomplete')
    ptr=np.lib.format.open_memmap(part/'indptr.npy',mode='w+',dtype=np.int64,
                                  shape=(len(obs)+1,))
    ptr[0]=0;np.cumsum(counts,out=ptr[1:])
    if ptr[-1]!=2*candidates-skipped_zero_endpoints:
        raise ValueError('endpoint count differs')
    indices=np.lib.format.open_memmap(part/'indices.npy',mode='w+',dtype=np.int32,
                                      shape=(int(ptr[-1]),))
    values=np.lib.format.open_memmap(part/'values.npy',mode='w+',dtype=np.float64,
                                     shape=(int(ptr[-1]),))
    cursor=np.array(ptr[:-1],copy=True)
    second_chunks=0
    for chunk,ids in chunks_factory():
        if guard is not None:guard()
        ids,cp,u,v,first,g=_check_chunk(chunk,ids,n_nodes,fit_rows,G)
        if second_chunks>=len(digests) or _digest(ids,chunk)!=digests[second_chunks]:
            raise ValueError('fit source changed between CSR passes')
        second_chunks+=1
        for lo in range(0,len(u),tile):
            hi=min(lo+tile,len(u))
            row=np.searchsorted(cp[1:],np.arange(lo,hi),side='right')
            wt=g[row]/G
            wu,wv=wt*first[lo:hi,0],wt*first[lo:hi,1]
            pu,inside_u=_positions(obs,u[lo:hi],wu)
            pv,inside_v=_positions(obs,v[lo:hi],wv)
            node=np.concatenate((pu,pv))
            col=np.concatenate((ids[row][inside_u],ids[row][inside_v])).astype(np.int32,copy=False)
            data=np.concatenate((wu[inside_u],wv[inside_v]))
            _place(node,col,data,cursor,indices,values)
    if second_chunks!=len(digests) or np.any(cursor!=ptr[1:]):
        raise ValueError('CSR write did not cover every original endpoint')
    if guard is not None:guard()
    for array in (ptr,indices,values):array.flush()
    del ptr,indices,values
    np.save(part/'global_nodes.npy',obs)
    # Read back the persisted CSR.  Duplicates and exact zeros remain legal.
    p=np.load(part/'indptr.npy',mmap_mode='r',allow_pickle=False)
    j=np.load(part/'indices.npy',mmap_mode='r',allow_pickle=False)
    x=np.load(part/'values.npy',mmap_mode='r',allow_pickle=False)
    if (not np.array_equal(np.diff(p),counts) or
            len(j)!=2*candidates-skipped_zero_endpoints or
            np.any(j<0) or np.any(j>=fit_rows) or np.any(~np.isfinite(x))):
        raise ValueError('persisted first-moment CSR differs')
    col_sums=np.bincount(j,weights=x,minlength=fit_rows)
    row_sums=_row_sums(p,x)
    col_error=float(np.max(np.abs(col_sums-expected_cols),initial=0.))
    row_error=float(np.max(np.abs(row_sums-r_mass),initial=0.))
    if col_error>2e-12 or row_error>2e-12:
        raise ValueError(f'first-moment identity failed: columns={col_error}, R1={row_error}')
    seeded=None
    if seed_h0 is not None:
        h=np.asarray(seed_h0);rhs=np.asarray(seed_rhs_compact)
        if (h.shape!=(fit_rows,) or rhs.shape!=(len(obs),) or
                h.dtype!=np.float64 or rhs.dtype!=np.float64):
            raise ValueError('seeded original H0/RHS shapes differ')
        F=sp.csr_matrix((x,j,p),shape=(len(obs),fit_rows))
        got=F@h
        seeded=_seeded_h0_gate(got,rhs)
    hashes={name:_sha(part/f'{name}.npy') for name in
            ('global_nodes','indptr','indices','values')}
    os.replace(part,out/'cache')
    receipt=dict(schema='bodily_first_moment_map/1',status='complete',
                 source_binding=source_binding,observed_nodes=len(obs),
                 fit_rows=fit_rows,candidates=candidates,stored_entries=int(p[-1]),
                 exact_zero_endpoints_outside_O=skipped_zero_endpoints,
                 duplicates_and_in_O_zeros='retained in raw CSR',
                 max_column_mass_error=col_error,max_R1_error=row_error,
                 seeded_H0=seeded,output_sha256=hashes)
    if write_complete:_save_json(out/'complete.json',receipt)
    return receipt
