"""Exact fit-weighted P1 observation Gram; unresolved locations stay explicit.

This builds only the observed network block. The denominator includes every
original fit capture. It does not decide the missing-connector model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import scipy.sparse as sp


def accumulate(diag, off, eu, ev, chunk, capture_weight):
    """Add one chunk, retaining parallel segments and summing self-loop terms."""
    w = np.repeat(np.asarray(capture_weight, np.float64), np.diff(chunk['candidate_ptr']))
    u, v, edge = chunk['u'], chunk['v'], chunk['source_segment_row']
    second = chunk['second']
    if len(w) != len(u) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError('invalid candidate weights')
    if np.any((eu[edge] != -1) & (eu[edge] != u)) or np.any((ev[edge] != -1) & (ev[edge] != v)):
        raise ValueError('segment endpoint identity changed')
    eu[edge], ev[edge] = u, v
    np.add.at(diag, u, w * second[:, 0])
    np.add.at(diag, v, w * second[:, 2])
    np.add.at(off, edge, w * second[:, 1])


def assemble(diag, off, eu, ev):
    live = np.flatnonzero(off)
    if np.any(eu[live] < 0) or np.any(ev[live] < 0):
        raise ValueError('missing endpoint')
    R = sp.coo_matrix((np.r_[off[live], off[live]],
                      (np.r_[eu[live], ev[live]], np.r_[ev[live], eu[live]])),
                     shape=(len(diag), len(diag))).tocsr()
    R = (R + sp.diags(diag, format='csr')).tocsr()
    R.eliminate_zeros(); R.sort_indices()
    return R


def bind_rows(ids, fit_ids, order):
    sorted_ids = fit_ids[order]
    loc = np.searchsorted(sorted_ids, ids)
    valid = loc < len(sorted_ids)
    valid[valid] &= sorted_ids[loc[valid]] == ids[valid]
    rows = np.full(len(ids), -1, np.int64)
    rows[valid] = order[loc[valid]]
    return rows


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def verify_input_bindings(moments, domain, operator_receipt, nodes=None, edges=None,
                          require_zero_unresolved=False):
    """Bind the independently certified products, without replaying data scans."""
    dc=json.loads((domain/'complete.json').read_text())
    mc=json.loads((moments/'complete.json').read_text())
    if dc.get('status')!='complete' or mc.get('status')!='complete':
        raise ValueError('domain or moments incomplete')
    graph=dc['binding']['graph_manifest']
    if mc['domain_binding']!=dc['binding'] or mc['graph_manifest']!=graph:
        raise ValueError('moment/domain graph binding mismatch')
    if dc.get('rows')!=9_570_939 or mc.get('rows')!=dc['rows'] or mc.get('chunks')!=dc['chunks']:
        raise ValueError('new observation inputs do not cover all release captures')
    if require_zero_unresolved and mc.get('unresolved_connectors')!=0:
        raise ValueError('new-union moments retain unresolved connectors')
    gp=Path(graph['path']); st=gp.stat()
    if (st.st_size,st.st_mtime_ns)!=(graph['bytes'],graph['mtime_ns']):
        raise ValueError('bound graph manifest changed')
    manifest_sha=sha(gp)
    if graph.get('sha256') is not None and graph['sha256']!=manifest_sha:
        raise ValueError('registered graph manifest SHA-256 changed')
    graph_manifest=json.loads(gp.read_text())
    if graph_manifest.get('status')!='complete':
        raise ValueError('bound graph is incomplete')
    for name in ('nodes.npy','segments.npy'):
        if gp.with_name(name).stat().st_size!=graph_manifest['outputs'][name]['bytes']:
            raise ValueError(f'bound graph {name} size changed')
    actual_nodes=int(graph_manifest['nodes']); actual_edges=int(graph_manifest['segments'])
    if (nodes is not None and nodes!=actual_nodes) or (edges is not None and edges!=actual_edges):
        raise ValueError('requested graph dimensions differ from bound manifest')
    metric=json.loads(Path(operator_receipt).read_text())
    if metric.get('status')!='complete':
        raise ValueError('new-union metric receipt is incomplete')
    if metric.get('graph_binding',{}).get('manifest_sha256')!=manifest_sha:
        raise ValueError('new-union metric graph manifest SHA-256 mismatch')
    if (Path(metric['source'])!=gp.with_name('segments.npy') or
        Path(metric['original_node_table'])!=gp.with_name('nodes.npy') or
        metric['node_count']!=actual_nodes or metric['census']['segments']!=actual_edges):
        raise ValueError('observation/metric graph identity mismatch')
    for ci in range(int(dc['chunks'])):
        name=f'chunk_{ci:05d}.json'
        src=json.loads((domain/name).read_text()); mom=json.loads((moments/name).read_text())
        if (mom['graph_manifest']!=graph or mom['source_sha256']!=src['sha256'] or
                src['binding']!=dc['binding']):
            raise ValueError('moment chunk source/graph identity mismatch')
    return dict(status='passed',chunks=int(dc['chunks']),graph_manifest=graph,
                metric_source=metric['source'],metric_nodes=actual_nodes,metric_edges=actual_edges,
                operator_receipt=str(Path(operator_receipt).resolve()),
                zero_unresolved_required=require_zero_unresolved)


def observation_receipt_labels(unresolved_fit):
    if unresolved_fit == 0:
        return ('complete_full_observation_system',
                'none; all original fit rows resolved, no G renormalization')
    return ('complete_network_block_only',
            'pending; no fit row excluded or G renormalized')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--moments', type=Path, required=True)
    p.add_argument('--domain', type=Path, required=True)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--operator-receipt', type=Path, required=True)
    p.add_argument('--nodes', type=int)
    p.add_argument('--edges', type=int)
    p.add_argument('--require-zero-unresolved', action='store_true')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if (a.out/'receipt.json').exists(): raise RuntimeError('completed output exists')
    t = time.monotonic()
    binding=verify_input_bindings(a.moments,a.domain,a.operator_receipt,a.nodes,a.edges,
                                  a.require_zero_unresolved)
    a.nodes=binding['metric_nodes'];a.edges=binding['metric_edges']
    fit_ids = np.load(a.fit/'capture.npy'); weight = np.load(a.fit/'weight.npy')
    delta = np.load(a.fit/'delta.npy'); coords = np.load(a.fit/'coords.npy')
    order = np.argsort(fit_ids, kind='stable')
    if np.any(np.diff(fit_ids[order]) <= 0): raise ValueError('fit IDs not unique')
    g = weight * delta
    if np.any(g < 0) or not np.isfinite(g).all(): raise ValueError('invalid full fit weights')
    G = float(g.sum(dtype=np.float64))
    if G <= 0: raise ValueError('empty original fit mass')
    diag, off = np.zeros(a.nodes), np.zeros(a.edges)
    eu, ev = np.full(a.edges, -1, np.int32), np.full(a.edges, -1, np.int32)
    seen = np.zeros(len(fit_ids), bool)
    resolved_G = unresolved_G = 0.; unresolved_fit = 0
    logical = sum((a.fit/(n+'.npy')).stat().st_size for n in ['capture','weight','delta','coords'])
    chunks = []
    complete = json.loads((a.domain/'complete.json').read_text())
    for ci in range(int(complete['chunks'])):
        path = a.moments/f'chunk_{ci:05d}.npz'
        rec = json.loads(path.with_suffix('.json').read_text())
        digest = sha(path)
        if digest != rec['sha256']: raise ValueError('changed moment chunk')
        with np.load(path) as f:
            ch = {k:f[k] for k in ['capture_id','capture_track','candidate_ptr','source_segment_row',
                                   'u','v','second','unresolved_connector']}
        rows = bind_rows(ch['capture_id'], fit_ids, order)
        valid = rows >= 0; vr = rows[valid]
        if seen[vr].any() or len(np.unique(vr)) != len(vr): raise ValueError('duplicated fit row')
        if not np.array_equal(valid, ch['capture_track'] == 0): raise ValueError('fit/domain track mismatch')
        source = a.domain/path.name
        with np.load(source) as f:
            xy = np.column_stack((f['capture_e'], f['capture_n']))
        if not np.array_equal(coords[vr], xy[valid]): raise ValueError('fit/domain coordinate mismatch')
        seen[vr] = True
        weights = np.zeros(len(rows)); weights[valid] = g[vr] / G
        latent = ch['unresolved_connector'] & valid
        unresolved_fit += int(latent.sum())
        unresolved_G += float(g[rows[latent]].sum())
        resolved_G += float(g[rows[valid & ~ch['unresolved_connector']]].sum())
        accumulate(diag, off, eu, ev, ch, weights)
        mapping = a.out/f'fit_rows_{ci:05d}.npy'; np.save(mapping, rows)
        logical += 2*path.stat().st_size + source.stat().st_size
        entry = dict(chunk=ci, fit_rows=int(valid.sum()), unresolved_fit=int(latent.sum()),
                     moment_sha256=digest, mapping_sha256=sha(mapping))
        chunks.append(entry)
        if ci % 8 == 0: print(json.dumps(dict(chunk=ci, elapsed_s=time.monotonic()-t)), flush=True)
    if not seen.all(): raise ValueError(f'missing original fit rows: {int((~seen).sum())}')
    if a.require_zero_unresolved and unresolved_fit:
        raise ValueError(f'new-union observation system retains {unresolved_fit} unresolved fit rows')
    R = assemble(diag, off, eu, ev)
    rsum = np.asarray(R.sum(axis=1)).ravel()
    total = float(rsum.sum())
    if not np.isclose(total, resolved_G/G, rtol=1e-12, atol=1e-14):
        raise ValueError('observation mass identity failed')
    dest = a.out/'R_network.npz'; sp.save_npz(dest, R, compressed=False)
    status_label, treatment_label = observation_receipt_labels(unresolved_fit)
    receipt = dict(schema='bodily_observation_network_block/1',
                   status=status_label,
                   unresolved_full_model_treatment=treatment_label,
                   binding=binding,
                   mapping_convention='one entry per original moment capture row; original fit-cache row index, -1 for nonfit',
                   original_fit_rows=len(g), original_G=G, resolved_G=resolved_G,
                   unresolved_G=unresolved_G, unresolved_fit_rows=unresolved_fit,
                   resolved_normalized_mass=resolved_G/G, R_sum=total,
                   n_nodes=a.nodes, n_edges=a.edges, R_nnz=int(R.nnz),
                   nodes_with_observation_mass=int((rsum>0).sum()),
                   R_bytes=dest.stat().st_size, R_sha256=sha(dest),
                   logical_read_upper_bytes=logical, wall_seconds=time.monotonic()-t,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   fit_metadata_bindings={n:dict(path=str(a.fit/(n+'.npy')),
                                               bytes=(a.fit/(n+'.npy')).stat().st_size,
                                               sha256=sha(a.fit/(n+'.npy')))
                                          for n in ['capture','weight','delta','coords']},
                   chunks=chunks)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['chunks','fit_metadata_bindings']}),flush=True)


if __name__ == '__main__': main()
