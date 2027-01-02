"""One registered full-graph H/Q fit using a qualified live scalar mixed factor.

This module does not select penalties or launch national work. The caller
supplies the immutable fit/factor/cache binding, disk-backed work arrays and
resource limits. H is recovered in structured component coordinates in
individually hashed H8 blocks; Q is one globally coupled 64-column PCG solve.
No full n×2048 allocation or 64 independent Q solutions are made.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
from typing import Callable

import numpy as np

from .bodily_cell_schur_adapters import CellObservationAdapter,CellCrossAdapter
from .bodily_compact_schur import CompactObservedInverse,CompactSchur,CompactFitRHS
from .bodily_coupled_cg import MMapWorkingSetPolicy,solve_coupled_pcg
from .bodily_schur_integration_gate import LiveH8SchurGate
from .bodily_structured_q import StructuredQAction,MixedUpperLeftPreconditioner


Q=64
REQUIRED_BUFFERS=frozenset({'q_a','q_b','q_c','q_physical','q_work',
    'compact_obs_in','compact_obs_out','compact_cross_q',
    'h_rhs','h_u','h_eval','compact_h_rhs','compact_h_sol'})


def _sha_array(a,tile=65536):
    d=hashlib.sha256()
    for lo in range(0,len(a),tile):
        hi=min(len(a),lo+tile)
        d.update(memoryview(np.ascontiguousarray(a[lo:hi])).cast('B'))
    return d.hexdigest()


def _sha_file(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            d.update(chunk)
    return d.hexdigest()


def _atomic_json(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def _available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def _finite_norm(a,tile=65536):
    total=0.
    for lo in range(0,len(a),tile):
        hi=min(len(a),lo+tile)
        x=np.asarray(a[lo:hi])
        if not np.isfinite(x).all():raise FloatingPointError('nonfinite residual array')
        total+=float(np.einsum('ij,ij->',x,x))
    return total


def _require_buffers(buffers,n,o,hblock,scratch_root):
    if set(buffers)!=REQUIRED_BUFFERS:raise ValueError('caller-owned buffer names differ')
    shapes={name:(n,Q) for name in ('q_a','q_b','q_c','q_physical','q_work')}
    shapes.update({name:(o,Q) for name in ('compact_obs_in','compact_obs_out','compact_cross_q')})
    shapes.update({name:(n,8) for name in ('h_rhs','h_u','h_eval')})
    shapes.update({name:(o,hblock) for name in ('compact_h_rhs','compact_h_sol')})
    paths=[]
    for name,shape in shapes.items():
        a=buffers[name]
        if (not isinstance(a,np.memmap) or a.shape!=shape or a.dtype!=np.float64 or
                not a.flags.c_contiguous or not a.flags.writeable or a._mmap is None):
            raise ValueError(f'{name} must be writable C-order float64 memmap {shape}')
        path=Path(a.filename).resolve()
        if not path.is_relative_to(Path(scratch_root).resolve()):
            raise ValueError(f'{name} outside registered scratch root')
        if path in paths:raise ValueError('distinct buffer files required')
        paths.append(path)
    return sum(a.nbytes for a in buffers.values())


def _transpose_physical_q(b,out,roots,labels,tile):
    out[:]=b
    for lo in range(0,len(b),tile):
        hi=min(len(b),lo+tile)
        rows=np.arange(lo,hi);r=roots[labels[lo:hi]]
        mask=rows!=r
        if np.any(mask):
            np.add.at(out,r[mask],np.array(b[lo:hi][mask],copy=True))


def _observed_physical_h(u,nodes,roots,labels,out,tile):
    for lo in range(0,len(nodes),tile):
        hi=min(len(nodes),lo+tile)
        ids=nodes[lo:hi];r=roots[labels[ids]]
        out[lo:hi]=u[r]
        mask=ids!=r
        out[lo:hi][mask]+=u[ids[mask]]


class _FinalPhysicalGate:
    """Fresh combined H/Q equations; candidate blocks persist on failure."""

    def __init__(self,*,fit,scalar,qa,cross,resident,original_h_action,rhs_h_reader,buffers,
                 output_root,pcg_workspace,registration_sha,rtol,max_checks,tile=65536):
        self.fit=fit;self.scalar=scalar;self.qa=qa;self.cross=cross
        self.resident=resident;self.original_h_action=original_h_action
        self.rhs_h_reader=rhs_h_reader
        self.b=buffers;self.out=Path(output_root);self.reg_sha=registration_sha
        self.rtol=rtol;self.tile=tile;self.last=None
        self.max_checks=max_checks
        self.pcg_workspace=Path(pcg_workspace)
        self.blocks=self.out/'h_blocks';self.blocks.mkdir(parents=True,exist_ok=True)

    def _save_block(self,path,u):
        tmp=path.with_name(path.name+'.tmp')
        arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float64,shape=u.shape,
                                      fortran_order=False)
        for lo in range(0,len(u),self.tile):
            hi=min(len(u),lo+self.tile);arr[lo:hi]=u[lo:hi]
        arr.flush();del arr
        os.replace(tmp,path)
        return _sha_file(path)

    def __call__(self,q):
        n=self.scalar.n;o=self.cross.count;H=self.cross.h_columns
        digest=_sha_array(q,self.tile)
        manifest_path=self.out/'h_candidate_manifest.json'
        history_path=self.out/'h_physical_check_history.json'
        history=json.loads(history_path.read_text()) if history_path.exists() else []
        if len(history)>=self.max_checks:
            raise RuntimeError('registered physical check count exhausted')
        if manifest_path.exists():
            prior=json.loads(manifest_path.read_text())
            if prior.get('registration_sha256')!=self.reg_sha:
                raise ValueError('existing candidate H binding differs')
            if prior.get('q_sha256')!=digest:
                if prior.get('status')=='accepted':
                    raise RuntimeError('accepted H candidate may not be replaced')
                # Failed iterates are disposable computational intermediates.
                # Retain hashes/residuals and reuse one bank. Historical Q
                # snapshots may be retired by PCG; do not promise exact replay.
                for name in prior['blocks']:(self.blocks/name).unlink(missing_ok=True)
                manifest=dict(schema='bodily_joint_h_candidate/1',status='in_progress',
                    registration_sha256=self.reg_sha,q_sha256=digest,blocks={})
                _atomic_json(manifest_path,manifest)
            else:manifest=prior
        else:
            if any(self.blocks.iterdir()):
                raise FileExistsError('unbound H candidate blocks exist')
            manifest=dict(schema='bodily_joint_h_candidate/1',status='in_progress',
                          registration_sha256=self.reg_sha,q_sha256=digest,blocks={})
            _atomic_json(manifest_path,manifest)
        b=self.b;nodes=self.cross.observed
        q_eval=b['q_b'];q_eval.fill(0.)
        self.qa._physical_normal(q,q_eval)
        h_error2=h_rhs2=0.;block_max=0.
        for lo in range(0,H,8):
            hi=min(lo+8,H);width=hi-lo
            rhs=b['h_rhs'][:,:width];u=b['h_u'][:,:width];evaluated=b['h_eval'][:,:width]
            compact=b['compact_h_rhs'][:,:width]
            h_compact=b['compact_h_sol'][:,:width]
            # The same immutable compact H bank used for the Schur RHS is
            # authoritative here. Its values are physical b_H on observed
            # nodes; no capture moment replay is needed for final recovery.
            rhs.fill(0.)
            self.rhs_h_reader(lo,hi,h_compact)
            for a in range(0,o,self.tile):
                z=min(o,a+self.tile)
                rhs[nodes[a:z]]=h_compact[a:z]
            original_norm2=_finite_norm(rhs,self.tile)
            cross_term=compact
            self.cross.j_compact(q,lo,hi,cross_term)
            for a in range(0,o,self.tile):
                z=min(o,a+self.tile)
                rhs[nodes[a:z]]-=cross_term[a:z]
            name=f'h_{lo:04d}_{hi:04d}.npy';path=self.blocks/name
            saved=manifest['blocks'].get(name)
            if saved and saved.get('sha256')==(_sha_file(path) if path.exists() else None):
                u[:]=np.load(path,mmap_mode='r')
            else:
                self.scalar.apply(rhs,u)
            evaluated.fill(0.)
            self.original_h_action(u,evaluated)
            err2=0.
            for a in range(0,n,self.tile):
                z=min(n,a+self.tile)
                d=rhs[a:z]-evaluated[a:z]
                err2+=float(np.einsum('ij,ij->',d,d))
            block_rel=math.sqrt(err2/original_norm2) if original_norm2>0 else math.inf
            if not np.isfinite(block_rel):raise RuntimeError('invalid H block physical residual')
            h_error2+=err2;h_rhs2+=original_norm2
            block_max=max(block_max,block_rel)
            if not saved or not path.exists() or saved.get('sha256')!=_sha_file(path):
                block_sha=self._save_block(path,u)
            else:block_sha=saved['sha256']
            manifest['blocks'][name]=dict(sha256=block_sha,shape=[n,width],
                 physical_relative_residual=block_rel,original_rhs_norm2=original_norm2)
            _atomic_json(manifest_path,manifest)
            _observed_physical_h(u,nodes,self.scalar.roots,self.scalar.labels,
                                 h_compact,self.tile)
            self.cross.compact_q.fill(0.)
            self.resident.action_h_block_to_q(h_compact,
                np.ascontiguousarray(self.cross.obs.B[:,lo:hi,:]),self.cross.compact_q)
            for a in range(0,o,self.tile):
                z=min(o,a+self.tile)
                q_eval[nodes[a:z]]+=self.cross.compact_q[a:z]
        q_rhs=b['q_a'];q_rhs2=_finite_norm(q_rhs,self.tile);q_error2=0.
        for lo in range(0,n,self.tile):
            hi=min(n,lo+self.tile)
            d=q_rhs[lo:hi]-q_eval[lo:hi]
            q_error2+=float(np.einsum('ij,ij->',d,d))
        h_relative=math.sqrt(h_error2/h_rhs2) if h_rhs2>0 else math.inf
        q_relative=math.sqrt(q_error2/q_rhs2) if q_rhs2>0 else math.inf
        global_relative=math.sqrt((h_error2+q_error2)/(h_rhs2+q_rhs2))
        worst=max(h_relative,q_relative,global_relative,block_max)
        self.last=dict(h_relative=h_relative,h_block_max=block_max,
            q_relative=q_relative,global_relative=global_relative,
            worst_relative=worst,rtol=self.rtol,q_sha256=digest,
            structured_H_blocks=len(manifest['blocks']),
            candidate_manifest=str(manifest_path))
        checkpoint=json.loads((self.pcg_workspace/'checkpoint.json').read_text())
        if checkpoint.get('snapshot_sha256')!=digest:
            raise RuntimeError('physical candidate differs from durable Q checkpoint')
        manifest.update(status='accepted' if worst<=self.rtol else 'physical_failed',
                        physical=self.last)
        _atomic_json(manifest_path,manifest)
        history.append(dict(q_sha256=digest,physical=self.last,
            pcg_iteration=checkpoint['iteration'],
            pcg_snapshot=checkpoint['file'],
            pcg_snapshot_sha256=checkpoint['snapshot_sha256'],
            checkpoint_retention='transient PCG checkpoint; may be replaced by a later iteration',
            candidate_h_block_hashes={k:v['sha256'] for k,v in manifest['blocks'].items()},
            h_block_bank='disposable until accepted'))
        _atomic_json(history_path,history)
        if not np.isfinite(worst):raise RuntimeError('nonfinite physical residual')
        return worst


def run_with_bound_factor(*,fit,mixed,scalar,resident,observed_nodes,B,metric,
        original_observation,original_chunks_factory,original_h_action,
        registration:dict,buffers:dict,output_root:Path,pcg_workspace:Path,
        scratch_root:Path,rhs_h_reader:Callable|None=None,
        stop_requested:Callable|None=None)->dict:
    """Run one frozen fit with one live factor; return accepted or stop receipt.

    Caller allocates all named C-order memmaps in ``buffers`` on scratch_root;
    PCG owns its five additional memmaps and two snapshots on pcg_workspace.
    Required registration fixes dimensions, penalties, source hashes, paths,
    iteration cap and memory/disk limits before any fit RHS is read.
    """
    required={'n','H','Q','kappa','lambda_h','lambda_q','rtol','total_maxiter',
        'maxiter_this_call','h_block_width','fit_binding_sha256','cache_complete_sha256',
        'factor_backend','source_sha256','output_root','pcg_workspace','scratch_root',
        'max_process_rss_bytes','min_host_available_bytes','min_scratch_free_bytes',
        'min_output_free_bytes','max_core_disk_bytes','min_core_free_bytes',
        'pcg_trigger_available_bytes','pcg_floor_available_bytes','max_physical_checks','rhs_id',
        'operator_id','preconditioner_id','physical_action_id','seed_pair'}
    if 'working_rtol' in registration or 'residual_refresh_interval' in registration:
        required |= {'working_rtol','residual_refresh_interval'}
    if set(registration)!=required:raise ValueError('production registration keys differ')
    n=registration['n'];H=registration['H'];bw=registration['h_block_width']
    if (n!=mixed.n or n!=resident.global_n or n!=fit.nodes or H!=resident.H or
        H!=fit.width-Q or H%8 or registration['Q']!=Q or
        registration['kappa']!=mixed.kappa or registration['lambda_h']!=mixed.lam or
        registration['lambda_q']!=registration['lambda_h'] or
        registration['kappa']!=metric.kappa or
        registration['factor_backend']!=scalar.backend or
        registration['fit_binding_sha256']!=fit.binding_sha256 or
        not 8<=bw<=resident.max_h_block or H%bw or
        registration['rtol']!=1e-8 or registration['total_maxiter']<1 or
        not 1<=registration['max_physical_checks']<=8 or
        not 0<=registration['maxiter_this_call']<=registration['total_maxiter']):
        raise ValueError('registered model dimensions, scalar factor or original criterion differ')
    if any(not isinstance(registration[k],str) or not registration[k] for k in
           ('rhs_id','operator_id','preconditioner_id','physical_action_id')):
        raise ValueError('registered callback identities required')
    if (str(Path(output_root).resolve())!=registration['output_root'] or
        str(Path(pcg_workspace).resolve())!=registration['pcg_workspace'] or
        str(Path(scratch_root).resolve())!=registration['scratch_root']):
        raise ValueError('registered storage paths differ')
    source=registration['source_sha256']
    for name in ('bodily_joint_production.py','bodily_cell_schur_adapters.py',
                 'bodily_scalar_factor_adapter.py','bodily_compact_schur.py',
                 'bodily_coupled_cg.py','bodily_schur_integration_gate.py',
                 'bodily_structured_q.py','bodily_cell_cuda.py'):
        path=Path(__file__).with_name(name)
        if source.get(name)!=_sha_file(path):raise ValueError(f'source hash differs: {name}')
    reg_sha=hashlib.sha256(json.dumps(registration,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()
    scalar._fixed()
    if scalar.mixed is not mixed or metric.M is not mixed.M or metric.S is not mixed.S:
        raise ValueError('live scalar factor and metric matrices differ')
    out=Path(output_root);work=Path(pcg_workspace);scratch=Path(scratch_root)
    for folder in (out,work,scratch):folder.mkdir(parents=True,exist_ok=True)
    prior_receipt=out/'production_receipt.json'
    if prior_receipt.exists():
        prior=json.loads(prior_receipt.read_text())
        if (prior.get('status') not in ('pcg_limit','pcg_stopped','pcg_resource_stopped',
                                      'stopped_after_gate','stopped_after_rhs') or
                prior.get('registration_sha256')!=hashlib.sha256(json.dumps(
                    registration,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()):
            raise FileExistsError('prior terminal production receipt exists or binding differs')
    o=resident.n
    external_bytes=_require_buffers(buffers,n,o,bw,scratch)
    core_vector_bytes=n*Q*8
    core_required=7*core_vector_bytes
    final_required=n*(H+Q)*8
    final_transport_margin=n*Q*8+n*8*8
    rhs_file=scratch/'schur_rhs.bin';rhs_meta_path=scratch/'schur_rhs.json'
    rhs_meta=json.loads(rhs_meta_path.read_text()) if rhs_meta_path.exists() else None
    if rhs_meta is not None and rhs_meta.get('registration_sha256')!=reg_sha:
        raise ValueError('durable Schur RHS registration differs')
    if rhs_file.exists() and rhs_meta is None:
        raise FileExistsError('unbound Schur RHS file exists')
    rhs_existing=(core_vector_bytes if rhs_meta is not None and
                  rhs_file.exists() and rhs_file.stat().st_size==core_vector_bytes else 0)
    # Credit only files named by this bound workspace, never arbitrary disk
    # contents. Core verifies checkpoint snapshot bytes when it restores.
    core_existing=0
    bind_path=work/'binding.json';checkpoint_path=work/'checkpoint.json'
    if bind_path.exists() and checkpoint_path.exists() and rhs_meta is not None:
        bound=json.loads(bind_path.read_text()).get('system_binding',{})
        checkpoint=json.loads(checkpoint_path.read_text())
        if (bound.get('rhs_sha256')==rhs_meta.get('sha256') and
            bound.get('rhs_id')==registration['rhs_id'] and
            bound.get('operator_id')==registration['operator_id'] and
            bound.get('preconditioner_id')==registration['preconditioner_id'] and
            bound.get('physical_action_id')==registration['physical_action_id'] and
            bound.get('source_sha256')==source and bound.get('rtol')==registration['rtol'] and
            bound.get('total_maxiter')==registration['total_maxiter'] and
            checkpoint.get('system_binding')==bound):
            for name in ('x.dat','r.dat','z.dat','p.dat','ap.dat'):
                path=work/name
                if path.exists() and path.stat().st_size==core_vector_bytes:
                    core_existing+=core_vector_bytes
            snapshots=sorted(work.glob('x_*.bin'))
            if len(snapshots)<=2 and any(p.name==checkpoint.get('file') for p in snapshots):
                core_existing+=sum(core_vector_bytes for p in snapshots
                                   if p.stat().st_size==core_vector_bytes)
    output_existing=0
    h_manifest=out/'h_candidate_manifest.json'
    if h_manifest.exists():
        manifest=json.loads(h_manifest.read_text())
        if manifest.get('registration_sha256')==reg_sha:
            for name,item in manifest.get('blocks',{}).items():
                path=out/'h_blocks'/name
                if path.exists() and item.get('sha256'):
                    arr=np.load(path,mmap_mode='r',allow_pickle=False)
                    if arr.shape==(n,8) and arr.dtype==np.float64:
                        output_existing+=path.stat().st_size
                    del arr
            q_target=out/'q_structured.dat'
            if (manifest.get('status')=='accepted' and q_target.exists() and
                    q_target.stat().st_size==core_vector_bytes):
                output_existing+=core_vector_bytes
                final_transport_margin-=core_vector_bytes
    admission=dict(core_free=shutil.disk_usage(work).free,
        output_free=shutil.disk_usage(out).free,scratch_free=shutil.disk_usage(scratch).free,
        host_available=_available(),peak_rss=_rss())
    if (admission['core_free']-(core_required-core_existing)<registration['min_core_free_bytes'] or
        core_required>registration['max_core_disk_bytes'] or
        admission['output_free']-max(0,final_required-output_existing)-final_transport_margin<registration['min_output_free_bytes'] or
        admission['scratch_free']-(core_vector_bytes-rhs_existing)<registration['min_scratch_free_bytes'] or
        admission['host_available']<registration['min_host_available_bytes'] or
        admission['peak_rss']>registration['max_process_rss_bytes']):
        raise MemoryError(f'registered live memory/disk admission fails: {admission}')
    # The resident constructor validates sorted support; the caller supplies
    # the corresponding bound global IDs rather than putting a 4M array in
    # the small source-binding dictionary.
    observed=np.asarray(observed_nodes)
    if (observed.shape!=(o,) or observed.dtype!=np.int64 or
            hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest()!=resident.support_sha256):
        raise ValueError('observed support differs from resident cache')
    obs=CellObservationAdapter(resident,B,fit.G,observed,
        buffers['compact_obs_in'],buffers['compact_obs_out'],
        fit_binding_sha256=fit.binding_sha256,
        cache_complete_sha256=registration['cache_complete_sha256'])
    qa=StructuredQAction(obs,lambda:None,metric,mixed,buffers['q_physical'],
        lambda_q=registration['lambda_q'],mass_rtol=1e-13,tile_rows=65536)
    cross=CellCrossAdapter(qa,buffers['compact_cross_q'],max_h_block=bw)
    gate=LiveH8SchurGate(cross,scalar,original_observation,original_chunks_factory,
        original_h_action,fit_binding_sha256=fit.binding_sha256)
    stage=dict(schema='bodily_joint_production/1',status='started',
        registration_sha256=reg_sha,external_buffer_bytes=external_bytes,
        core_workspace_preflight_bytes=core_required-core_existing,
        existing_bound_core_bytes=core_existing,
        existing_bound_output_bytes=output_existing,
        durable_schur_rhs_new_bytes=core_vector_bytes-rhs_existing,
        final_output_bytes=final_required,
        factor_id=id(mixed.factor),factor_backend=scalar.backend)
    _atomic_json(out/'production_progress.json',stage)
    def check_stop():
        return bool((out/'STOP').exists() or (stop_requested is not None and stop_requested()))
    def resource_check(label):
        if _available()<registration['min_host_available_bytes'] or _rss()>registration['max_process_rss_bytes']:
            raise MemoryError(f'resource gate at {label}')
    try:
        resource_check('before_h8_gate')
        stage['h8_gate']=gate.run(buffers['q_a'],buffers['q_b'],buffers['q_c'],
            buffers['h_rhs'],buffers['h_u'],buffers['h_eval'],
            buffers['compact_h_rhs'][:,:8],buffers['compact_h_sol'][:,:8],
            seeds=tuple(registration['seed_pair']),full_aq_action=qa.action)
        stage['status']='h8_gate_passed';_atomic_json(out/'production_progress.json',stage)
        if check_stop():
            stage['status']='stopped_after_gate';return stage
        resource_check('before_fit_rhs')
        fit.fill_rhs_block(buffers['q_a'],H)
        _transpose_physical_q(buffers['q_a'],buffers['q_b'],scalar.roots,scalar.labels,65536)
        inverse=CompactObservedInverse(scalar,observed,max_columns=bw)
        reader=rhs_h_reader if rhs_h_reader is not None else CompactFitRHS(
            fit,observed,max_columns=bw).fill
        schur=CompactSchur(H,bw,o,qa.action,cross.j_compact,cross.jt_compact,
                           inverse.apply,reader)
        q_rhs_sha=_sha_array(buffers['q_a'])
        if rhs_meta is None:
            schur.rhs(buffers['q_b'],buffers['q_c'],buffers['q_work'],
                      buffers['compact_h_rhs'],buffers['compact_h_sol'])
            rhs_sha=_sha_array(buffers['q_c'])
            tmp=rhs_file.with_name(rhs_file.name+'.tmp')
            if tmp.exists():raise FileExistsError('unbound partial Schur RHS exists')
            with tmp.open('xb') as stream:
                for lo in range(0,n,65536):
                    hi=min(n,lo+65536)
                    stream.write(np.ascontiguousarray(buffers['q_c'][lo:hi]).tobytes())
                stream.flush();os.fsync(stream.fileno())
            if tmp.stat().st_size!=core_vector_bytes or _sha_file(tmp)!=rhs_sha:
                raise RuntimeError('durable Schur RHS writeback differs')
            os.replace(tmp,rhs_file)
            rhs_meta=dict(schema='bodily_joint_schur_rhs/1',
                registration_sha256=reg_sha,path=str(rhs_file.resolve()),
                bytes=core_vector_bytes,sha256=rhs_sha,physical_q_rhs_sha256=q_rhs_sha)
            _atomic_json(rhs_meta_path,rhs_meta)
            stage['schur_rhs_origin']='computed_once_and_persisted'
        else:
            if (rhs_meta.get('path')!=str(rhs_file.resolve()) or
                rhs_meta.get('bytes')!=core_vector_bytes or
                rhs_meta.get('physical_q_rhs_sha256')!=q_rhs_sha or
                not rhs_file.exists() or rhs_file.stat().st_size!=core_vector_bytes):
                raise ValueError('durable Schur/physical Q RHS binding differs')
            digest=hashlib.sha256()
            with rhs_file.open('rb') as stream:
                for lo in range(0,n,65536):
                    hi=min(n,lo+65536)
                    raw=stream.read((hi-lo)*Q*8)
                    if len(raw)!=(hi-lo)*Q*8:
                        raise RuntimeError('short durable Schur RHS read')
                    digest.update(raw)
                    buffers['q_c'][lo:hi]=np.frombuffer(raw,dtype=np.float64).reshape(hi-lo,Q)
                if stream.read(1):raise RuntimeError('oversized durable Schur RHS')
            if digest.hexdigest()!=rhs_meta.get('sha256'):
                raise RuntimeError('durable Schur RHS hash differs')
            stage['schur_rhs_origin']='verified_durable_reload'
        stage['status']='rhs_ready';stage['schur_rhs_sha256']=rhs_meta['sha256']
        _atomic_json(out/'production_progress.json',stage)
        if check_stop():
            stage['status']='stopped_after_rhs';return stage
        physical=_FinalPhysicalGate(fit=fit,scalar=scalar,qa=qa,cross=cross,
            resident=resident,original_h_action=original_h_action,
            rhs_h_reader=reader,buffers=buffers,
            output_root=out,pcg_workspace=work,registration_sha=reg_sha,rtol=registration['rtol'],
            max_checks=registration['max_physical_checks'])
        pre=MixedUpperLeftPreconditioner(mixed)
        zero_schur_calls=0
        def schur_action(q,result):
            nonlocal zero_schur_calls
            # The registered initial PCG state is exactly zero. By linearity
            # its Schur image is zero, avoiding an otherwise full H inverse.
            if not np.count_nonzero(q):
                result.fill(0.)
                zero_schur_calls+=1
                return
            schur.action(q,result,buffers['q_work'],buffers['compact_h_rhs'],
                         buffers['compact_h_sol'])
        binding=dict(rhs_id=registration['rhs_id'],rhs_sha256=stage['schur_rhs_sha256'],
            operator_id=registration['operator_id'],
            preconditioner_id=registration['preconditioner_id'],
            physical_action_id=registration['physical_action_id'],
            source_sha256=source,rtol=registration['rtol'],
            total_maxiter=registration['total_maxiter'])
        if 'working_rtol' in registration:
            binding.update(working_rtol=registration['working_rtol'],
                residual_refresh_interval=registration['residual_refresh_interval'])
        policy=MMapWorkingSetPolicy(max_new_disk_bytes=registration['max_core_disk_bytes'],
            trigger_available_bytes=registration['pcg_trigger_available_bytes'],
            floor_available_bytes=registration['pcg_floor_available_bytes'],
            max_resident_bytes=registration['max_process_rss_bytes'],
            min_disk_free_bytes=registration['min_core_free_bytes'])
        for name in ('q_a','q_b','q_work','q_physical'):
            policy.register(name,buffers[name],boundary_safe=True)
        stage['status']='pcg_running';_atomic_json(out/'production_progress.json',stage)
        result=solve_coupled_pcg(buffers['q_c'],schur_action,pre.apply,work,
            rtol=registration['rtol'],maxiter=registration['maxiter_this_call'],
            physical_residual=physical,stop_requested=check_stop,working_set=policy,
            system_binding=binding,total_maxiter=registration['total_maxiter'],
            working_rtol=registration.get('working_rtol'),
            residual_refresh_interval=registration.get('residual_refresh_interval',1))
        stage['pcg']=result;stage['physical']=physical.last
        stage['exact_zero_schur_calls']=zero_schur_calls
        if not result['converged'] or physical.last is None:
            stage['status']='pcg_'+result['status']
            return stage
        # PCG workspace and Data_2 may be different filesystems. Transport
        # the exact bytes once, verify, then retire the workspace copy.
        q_source=work/'x.dat';q_target=out/'q_structured.dat'
        q_sha=physical.last['q_sha256']
        if q_source.exists() and _sha_file(q_source)!=q_sha:
            raise RuntimeError('accepted Q differs from physically checked candidate')
        q_temp=q_target.with_name(q_target.name+'.tmp')
        if q_target.exists():
            if q_target.stat().st_size!=core_vector_bytes or _sha_file(q_target)!=q_sha:
                raise RuntimeError('existing authoritative Q hash differs')
            if q_temp.exists():raise FileExistsError('partial Q transport exists beside accepted Q')
        else:
            if q_temp.exists():
                if q_temp.stat().st_size!=core_vector_bytes or _sha_file(q_temp)!=q_sha:
                    raise RuntimeError('partial Q transport hash differs')
            else:
                if not q_source.exists():raise FileNotFoundError('accepted Q source absent')
                with q_source.open('rb') as src,q_temp.open('xb') as dest:
                    for chunk in iter(lambda:src.read(1<<24),b''):
                        dest.write(chunk)
                    dest.flush();os.fsync(dest.fileno())
                if _sha_file(q_temp)!=q_sha:
                    raise RuntimeError('cross-disk Q transport checksum differs')
            os.replace(q_temp,q_target)
        if q_source.exists():q_source.unlink()
        roots_path=out/'component_roots.npy';labels_path=out/'component_labels.npy'
        for path,array in ((roots_path,scalar.roots),(labels_path,scalar.labels)):
            if path.exists():
                if not np.array_equal(np.load(path,mmap_mode='r'),array):
                    raise ValueError('existing component coordinates differ')
            else:
                temp=path.with_name(path.name+'.tmp')
                with temp.open('wb') as stream:np.save(stream,array,allow_pickle=False)
                os.replace(temp,path)
        stage.update(status='complete_original_physical_qualified',
            q_structured=dict(path=str(q_target),sha256=q_sha,shape=[n,Q],dtype='float64'),
            h_candidate_manifest=physical.last['candidate_manifest'],
            component_coordinates=dict(roots_sha256=_sha_file(roots_path),
                                        labels_sha256=_sha_file(labels_path)),
            final_full_float64_bytes=final_required)
        return stage
    except Exception as exc:
        stage.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        stage['peak_rss_bytes']=_rss();stage['MemAvailable_bytes']=_available()
        stage['factor_still_live']=mixed.factor is scalar.mixed.factor
        _atomic_json(out/'production_progress.json',stage)
        if (stage['status'] in ('complete_original_physical_qualified','failed',
                               'stopped_after_gate','stopped_after_rhs') or
                stage['status'].startswith('pcg_')):
            _atomic_json(out/'production_receipt.json',stage)
