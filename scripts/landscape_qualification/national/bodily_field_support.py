"""Outcome-blind network arclength and fitting-support sidecar."""

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def file_binding(path):
    st=path.stat()
    return {'path':str(path.resolve()),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}


def physical_read_bytes():
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split()[1])
    return None


def support_arrays(M,R):
    if not sp.isspmatrix_csr(M) or not sp.isspmatrix_csr(R):
        raise ValueError('M and R must be CSR')
    if M.shape!=R.shape or M.shape[0]!=M.shape[1] or M.dtype!=np.float64 or R.dtype!=np.float64:
        raise ValueError('M/R dimension or precision mismatch')
    mass=np.asarray(M.sum(axis=1),dtype=np.float64).ravel()
    fit=np.asarray(R.sum(axis=1),dtype=np.float64).ravel()
    if not np.isfinite(mass).all() or np.any(mass<=0):
        raise ValueError('nonpositive or nonfinite physical arclength mass')
    if not np.isfinite(fit).all() or np.any(fit<0):
        raise ValueError('negative or nonfinite fit mass')
    ncomp,labels=connected_components(M,directed=False,return_labels=True)
    labels=labels.astype(np.int32,copy=False)
    component_fit=np.bincount(labels,weights=fit,minlength=ncomp).astype(np.float64)
    component_mass=np.bincount(labels,weights=mass,minlength=ncomp).astype(np.float64)
    ratio=np.divide(fit,mass,out=np.empty_like(fit))
    return mass,fit,ratio,labels,component_fit,component_mass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--graph-manifest',type=Path,required=True)
    p.add_argument('--metric-receipt',type=Path,required=True)
    p.add_argument('--observation-receipt',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected-graph-sha256',required=True)
    p.add_argument('--max-output-bytes',type=int,required=True)
    a=p.parse_args();t=time.monotonic();io0=physical_read_bytes()
    if a.max_output_bytes<=0 or (a.out/'receipt.json').exists():
        raise ValueError('positive output allowance and fresh sidecar required')
    metric=json.loads(a.metric_receipt.read_text())
    obs=json.loads(a.observation_receipt.read_text())
    graph_sha=digest(a.graph_manifest)
    if graph_sha!=a.expected_graph_sha256 or metric.get('status')!='complete' or \
       metric.get('graph_binding',{}).get('manifest_sha256')!=graph_sha:
        raise ValueError('graph/metric binding or completion changed')
    bound=obs.get('binding',{})
    if obs.get('status')!='complete_full_observation_system' or \
       obs.get('unresolved_fit_rows')!=0 or bound.get('operator_receipt')!=str(a.metric_receipt) or \
       bound.get('graph_manifest')!=file_binding(a.graph_manifest):
        raise ValueError('observation completion or graph/metric binding changed')
    M=Path(metric['saved']['M_p1']['path'])
    R=a.observation_receipt.with_name('R_network.npz')
    initial={str(q):file_binding(q) for q in (a.graph_manifest,a.metric_receipt,a.observation_receipt,M,R)}
    if M.stat().st_size!=metric['saved']['M_p1']['bytes'] or R.stat().st_size!=obs['R_bytes']:
        raise ValueError('operator size changed')
    if digest(R)!=obs['R_sha256']:
        raise ValueError('observation R SHA-256 changed')
    m=sp.load_npz(M).tocsr();r=sp.load_npz(R).tocsr()
    if m.shape[0]!=metric['node_count'] or r.shape[0]!=obs['n_nodes'] or \
       m.nnz!=metric['M_nnz'] or r.nnz!=obs['R_nnz']:
        raise ValueError('operator matrix dimensions or nnz changed')
    mass,fit,ratio,labels,component_fit,component_mass=support_arrays(m,r)
    if len(component_fit)!=metric['connected_components'] or \
       not np.isclose(fit.sum(dtype=np.float64),obs['R_sum'],rtol=1e-12,atol=1e-13):
        raise ValueError('operator component or fit-mass identity changed')
    arrays={'physical_arclength_mass.npy':mass,'normalized_fit_mass.npy':fit,
            'fit_mass_per_arclength.npy':ratio,'component_id.npy':labels,
            'component_fit_mass.npy':component_fit,'component_arclength_mass.npy':component_mass}
    estimated=sum(v.nbytes+128 for v in arrays.values())
    if estimated>a.max_output_bytes:
        raise ValueError('sidecar output allowance exceeded before write')
    if {str(q):file_binding(q) for q in (a.graph_manifest,a.metric_receipt,a.observation_receipt,M,R)}!=initial:
        raise ValueError('source files changed during sidecar computation')
    a.out.mkdir(parents=True,exist_ok=True)
    saved={}
    for name,value in arrays.items():
        dest=a.out/name;tmp=a.out/(name+'.tmp')
        with tmp.open('wb') as f:
            np.save(f,value,allow_pickle=False)
        os.replace(tmp,dest)
        saved[name]=file_binding(dest)
    if sum(x['bytes'] for x in saved.values())>a.max_output_bytes:
        raise ValueError('sidecar output allowance exceeded after write')
    if {str(q):file_binding(q) for q in (a.graph_manifest,a.metric_receipt,a.observation_receipt,M,R)}!=initial:
        raise ValueError('source files changed during sidecar write')
    io1=physical_read_bytes()
    receipt={'schema':'bodily_field_support/1','status':'complete','graph_manifest_sha256':graph_sha,
       'inputs':initial,'output_arrays':saved,'nodes':len(mass),'components':len(component_fit),
       'physical_arclength_mass_sum':float(mass.sum(dtype=np.float64)),
       'normalized_fit_mass_sum':float(fit.sum(dtype=np.float64)),
       'components_without_fit_mass':int(np.count_nonzero(component_fit==0)),
       'nodes_in_components_without_fit_mass':int(np.count_nonzero(component_fit[labels]==0)),
       'nodes_without_direct_fit_mass':int(np.count_nonzero(fit==0)),
       'ratio_interpretation':'normalized original fitting mass per metre of physical arclength mass; density/support only, not calibrated uncertainty',
       'logical_input_read_bytes':M.stat().st_size+2*R.stat().st_size,
       'physical_read_bytes_delta':None if io0 is None or io1 is None else io1-io0,
       'wall_seconds':time.monotonic()-t,
       'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       'scientific_limits':'No outcome read, field fit, spatial radius, zero-support exclusion, route verification or independence claim.'}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','nodes','components','components_without_fit_mass','nodes_in_components_without_fit_mass','wall_seconds','peak_rss_kib')}),flush=True)


if __name__=='__main__':main()
