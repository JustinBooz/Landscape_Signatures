#!/usr/bin/env python3
"""Frozen, CPU-only Step 9 conditional-adequacy decomposition.

All feature kernels are evaluated in blocks; no observation-by-observation Gram is retained.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg, eigsh

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_contribution_20261230')
PROTOCOL = ROOT/'protocol.json'
RUN = ROOT/'run'
OLD_ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/conditional_development')
PROTOCOL_HASH = 'd5c639da121690282ab42de52b3fb6007c9284fdbb20ade15e2006bef81f68dd'
BLOCK = 8
RTOL = 1e-11
ATOL = 1e-13
MAXITER = 500
PENALTIES = (1e-4, 1e-2, 1.0)


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def save_json(path: Path, data: dict) -> None:
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    os.replace(tmp,path)


def k2_rows(a: tuple[np.ndarray,np.ndarray], b: tuple[np.ndarray,np.ndarray]) -> np.ndarray:
    return (abs(a[0].conj()@b[0].T)**2 + abs(a[1].conj()@b[1].T)**2).real


def control_rows(a: np.ndarray,b: np.ndarray,scale: float) -> np.ndarray:
    return (1+(a@b.T)/scale)**2


class BlockKernel:
    def __init__(self, rows, gram, block=BLOCK):
        self.rows=rows
        self.gram=gram
        self.n=len(rows[0] if isinstance(rows,tuple) else rows)
        self.block=block
        self.calls=0
    def pair(self, a, b):
        if isinstance(self.rows,tuple):return self.gram(tuple(x[a] for x in self.rows),tuple(x[b] for x in self.rows))
        return self.gram(self.rows[a],self.rows[b])
    def matvec(self, v):
        self.calls+=1
        out=np.empty(self.n,dtype=np.float64)
        all_idx=np.arange(self.n)
        for start in range(0,self.n,self.block):
            sl=np.arange(start,min(start+self.block,self.n))
            out[sl]=self.pair(sl,all_idx)@v
        return out
    def operator(self):return LinearOperator((self.n,self.n),matvec=self.matvec,dtype=np.float64)


def solve_cg(op, rhs: np.ndarray, label: str) -> tuple[np.ndarray,dict]:
    rhs=np.asarray(rhs,dtype=np.float64)
    x,info=cg(op,rhs,rtol=RTOL,atol=ATOL,maxiter=MAXITER)
    residual=float(np.linalg.norm(op@x-rhs))
    relative=residual/max(float(np.linalg.norm(rhs)),ATOL)
    diag={'label':label,'return_code':int(info),'absolute_residual':residual,'relative_residual':relative}
    if info or not np.isfinite(relative) or relative>max(1e-8,10*RTOL):
        raise RuntimeError(f'CG failed {diag}')
    return x,diag


def spectrum(op, n: int) -> dict:
    vals=[]
    for which in ('SA','LA'):
        value,vector=eigsh(op,k=1,which=which,tol=RTOL,maxiter=MAXITER,v0=np.random.default_rng(20261230).normal(size=n))
        residual=float(np.linalg.norm(op@vector[:,0]-value[0]*vector[:,0]))
        vals.append((float(value[0]),residual))
    lo,hi=vals[0][0],vals[1][0]
    threshold=max(1e-14,1e-10*max(0,hi))
    return {'minimum':lo,'maximum':hi,'minimum_residual':vals[0][1],
            'maximum_residual':vals[1][1],'threshold':threshold,
            'full_rank':bool(lo>threshold and vals[0][1]<=max(1e-8,1e-7*hi))}


def psd_inverse(g: np.ndarray):
    values,vectors=np.linalg.eigh((g+g.T)/2)
    tol=max(1e-14,1e-10*max(0,float(values[-1])))
    if values[0]<-10*tol:raise RuntimeError('landmark gram not PSD')
    keep=values>tol
    if not keep.any():raise RuntimeError('empty landmark span')
    inv=(vectors[:,keep]/values[keep])@vectors[:,keep].T
    whit=vectors[:,keep]/np.sqrt(values[keep])
    return inv,whit,{'rank':int(sum(keep)),'minimum':float(values[0]),
                     'maximum':float(values[-1]),'threshold':tol}


def validate_floor(value: float,self_value: float,label: str) -> float:
    if value < -1e-8*max(1,abs(self_value)):
        raise RuntimeError(f'substantive negative {label}: {value}')
    return value


def error_from_coeff(selfval: float,cross: np.ndarray, coeff: np.ndarray,
                     kernel: BlockKernel) -> float:
    val=float(selfval-2*cross@coeff+coeff@kernel.matvec(coeff))
    return validate_floor(val,selfval,'prediction error')


def load_inputs():
    if digest(PROTOCOL)!=PROTOCOL_HASH:raise RuntimeError('protocol identity changed')
    protocol=json.loads(PROTOCOL.read_text())
    if protocol['schema']!='step9_contribution_adequacy_protocol/1':raise RuntimeError('protocol schema')
    old=json.loads(Path(protocol['inputs']['development']).read_text())
    with np.load(protocol['inputs']['fit'],allow_pickle=False) as f:keys=f['capture_keys'].tolist()
    if len(keys)!=48 or len(old['arrays'])!=96:raise RuntimeError('input count')
    arrays=[]; source_bytes=PROTOCOL.stat().st_size+Path(protocol['inputs']['development']).stat().st_size+Path(protocol['inputs']['fit']).stat().st_size
    for j,record in enumerate(old['arrays']):
        path=Path(record['path']);source_bytes+=path.stat().st_size
        with np.load(path,allow_pickle=False) as f:a=f['primary_unmasked_geometry_dense'].astype(np.complex128)
        if a.shape!=(1024,3,3) or hashlib.sha256(a.tobytes()).hexdigest()!=record['array_sha256']:
            raise RuntimeError(f'moment array mismatch: {path}')
        r=Path(record['receipt_path']);source_bytes+=r.stat().st_size
        if digest(r)!=record['receipt_sha256'] or json.loads(r.read_text())['capture_key']!=keys[j//2]:
            raise RuntimeError(f'receipt mismatch: {r}')
        arrays.append(a)
    moments=np.stack([(arrays[2*i]+arrays[2*i+1])*0.5 for i in range(48)])
    z=moments[:,:,:,0].reshape(48,-1)
    imag_max=float(np.max(abs(z.imag)))
    real_scale=float(np.max(abs(z.real)))
    if imag_max>1e-10*max(1,real_scale):raise RuntimeError(f'm0 not real: {imag_max}')
    groups=old['sources']['groups']['capture_to_dependency_group']
    labels=[groups[k] for k in keys]
    binding={'schema':'step9_contribution_input_binding/1','protocol_sha256':PROTOCOL_HASH,
             'development_sha256':digest(Path(protocol['inputs']['development'])),
             'fit_sha256':digest(Path(protocol['inputs']['fit'])),
             'moment_array_count':96,'source_bytes_read':source_bytes,
             'm0_max_imaginary':imag_max,'m0_max_real':real_scale,'keys':keys,
             'dependency_groups':labels,'array_sha256':[r['array_sha256'] for r in old['arrays']]}
    real=(moments[:,:,:,1].reshape(48,-1),moments[:,:,:,2].reshape(48,-1))
    synthetic=(z.copy(),np.zeros_like(z))
    return old,keys,labels,z.real.astype(np.float64),{'real_dense_K2':real,'deterministic_content_degree2_m1_equals_m0_m2_zero':synthetic},binding


def one_fold(target_name: str,features:tuple[np.ndarray,np.ndarray],z:np.ndarray,
             keys:list[str],labels:list[str],group:str,oldfold:dict,run_dir:Path) -> dict:
    train=np.array([i for i,g in enumerate(labels) if g!=group],int)
    test=np.array([i for i,g in enumerate(labels) if g==group],int)
    n=len(train);nt=len(test)
    land=np.random.default_rng(20261230).permutation(np.array(sorted(train,key=lambda i:keys[i])))[:24]
    scale=float(np.mean(np.sum(z[train]**2,axis=1)))
    target=BlockKernel(tuple(x[train] for x in features),k2_rows)
    fullspec=spectrum(target.operator(),n)
    yll=k2_rows(tuple(x[land] for x in features),tuple(x[land] for x in features))
    inv24,_,landspec=psd_inverse(yll)
    k_test_train=k2_rows(tuple(x[test] for x in features),tuple(x[train] for x in features))
    k_test_land=k2_rows(tuple(x[test] for x in features),tuple(x[land] for x in features))
    selfval=np.diag(k2_rows(tuple(x[test] for x in features),tuple(x[test] for x in features)))
    mean_coeff=np.ones(n)/n
    mean_cross=float(mean_coeff@target.matvec(mean_coeff))
    baseline=selfval-2*k_test_train@mean_coeff+mean_cross
    floor24=[];floorfull=[];oracle24=[];oraclefull=[];oracle_diag=[]
    for j in range(nt):
        c24=inv24@k_test_land[j]
        f24=validate_floor(float(selfval[j]-k_test_land[j]@c24),float(selfval[j]),'oracle24')
        oracle24.append(c24);floor24.append(f24)
        if fullspec['full_rank']:
            cf,diag=solve_cg(target.operator(),k_test_train[j],f'{group}:{target_name}:oracle:{j}')
            ff=validate_floor(float(selfval[j]-k_test_train[j]@cf),float(selfval[j]),'oraclefull')
            oraclefull.append(cf);floorfull.append(ff);oracle_diag.append(diag)
        else:
            oraclefull.append(np.full(n,np.nan));floorfull.append(float('nan'))
    floor24=np.array(floor24);floorfull=np.array(floorfull)
    # Input landmark basis is identical to the old model, but new outputs span all train targets.
    gxll=control_rows(z[land],z[land],scale)
    _,xwhite,xspec=psd_inverse(gxll)
    d=control_rows(z[train],z[land],scale)@xwhite
    dt=control_rows(z[test],z[land],scale)@xwhite
    dc=d-d.mean(axis=0);dtc=dt-d.mean(axis=0)
    input_kernel=BlockKernel(z[train],lambda a,b:control_rows(a,b,scale))
    ones=np.ones(n)/n
    rowmean=input_kernel.matvec(ones)
    grand=float(ones@rowmean)
    def centered_matvec(v):
        hv=v-ones*np.sum(v)
        out=input_kernel.matvec(hv)
        return out-ones*np.sum(out)
    ktest=control_rows(z[test],z[train],scale)
    ktestc=ktest-ktest.mean(axis=1,keepdims=True)-rowmean[None,:]+grand
    results={name:[] for name in ('24input_fulltrainingoutput_uncentered','24input_fulltrainingoutput_centered_unpenalizedmean','fullkernel_fulltrainingoutput_centered_unpenalizedmean')}
    coeff={name:[] for name in results};cgdiag=[]
    input_weights_uncentered=[];input_weights_centered=[]
    for penalty in PENALTIES:
        for name,design,evaldesign,centered in (
            ('24input_fulltrainingoutput_uncentered',d,dt,False),
            ('24input_fulltrainingoutput_centered_unpenalizedmean',dc,dtc,True)):
            lhs=design.T@design/n+penalty*np.eye(design.shape[1])
            weights=np.linalg.solve(lhs,design.T/n)
            (input_weights_centered if centered else input_weights_uncentered).append(weights)
            beta=evaldesign@weights
            if centered:beta=ones[None,:]+beta-beta.mean(axis=1,keepdims=True)
            errs=np.array([error_from_coeff(selfval[j],k_test_train[j],beta[j],target) for j in range(nt)])
            coeff[name].append(beta);results[name].append(errs)
        op=LinearOperator((n,n),matvec=lambda v:centered_matvec(v)+n*penalty*v,dtype=np.float64)
        betas=[];diags=[]
        for j in range(nt):
            alpha,diag=solve_cg(op,ktestc[j],f'{group}:{target_name}:fullinput:{penalty}:{j}')
            beta=ones+alpha-ones*np.sum(alpha)
            betas.append(beta);diags.append(diag)
        beta=np.stack(betas)
        errs=np.array([error_from_coeff(selfval[j],k_test_train[j],beta[j],target) for j in range(nt)])
        name='fullkernel_fulltrainingoutput_centered_unpenalizedmean'
        coeff[name].append(beta);results[name].append(errs)
        cgdiag.append(diags)
    for name in coeff:coeff[name]=np.stack(coeff[name]);results[name]=np.stack(results[name])
    replay_path=run_dir/'replay'/f'{group}_{target_name}.npz'
    np.savez_compressed(replay_path,train=train,test=test,input_landmark=land,target_landmark=land,
                        oracle24_coeff=np.stack(oracle24),oracle_full_coeff=np.stack(oraclefull),
                        oracle_floor24=floor24,oracle_floor_full=floorfull,
                        target_self=selfval,target_to_train=k_test_train,baseline=baseline,
                        input_whitening=xwhite,input_train_design=d,input_test_design=dt,
                        input_train_design_mean=d.mean(axis=0),
                        input_weights_uncentered=np.stack(input_weights_uncentered),
                        input_weights_centered=np.stack(input_weights_centered),
                        pred_24_uncentered_coeff=coeff['24input_fulltrainingoutput_uncentered'],
                        pred_24_centered_coeff=coeff['24input_fulltrainingoutput_centered_unpenalizedmean'],
                        pred_full_centered_coeff=coeff['fullkernel_fulltrainingoutput_centered_unpenalizedmean'],
                        err_24_uncentered=results['24input_fulltrainingoutput_uncentered'],
                        err_24_centered=results['24input_fulltrainingoutput_centered_unpenalizedmean'],
                        err_full_centered=results['fullkernel_fulltrainingoutput_centered_unpenalizedmean'])
    row={'group':group,'target':target_name,'train_count':n,'test_count':nt,
         'train_indices':train.tolist(),'test_indices':test.tolist(),'landmark_indices':land.tolist(),
         'input_landmark_spectrum':xspec,'target_landmark_spectrum':landspec,
         'full_target_spectrum':fullspec,'oracle_cg':oracle_diag,'full_input_cg':cgdiag,
         'target_kernel_matvec_calls':target.calls,'input_kernel_matvec_calls':input_kernel.calls,
         'oracle_floor24':float(np.mean(floor24)),
         'oracle_floor_fulltrain':float(np.mean(floorfull)) if fullspec['full_rank'] else None,
         'mean_baseline':float(np.mean(baseline)),
         'legacy24input24output_uncentered':{
             str(p):{'error':float((oldfold['candidates'][str(p)]['error'] if target_name=='real_dense_K2' else oldfold['synthetic_degree2']['candidates'][str(p)]['error'])),
                     'source':'frozen development.json fold error; not rerun'} for p in PENALTIES},
         'arms':{name:{str(p):{'error':float(np.mean(results[name][j]))} for j,p in enumerate(PENALTIES)} for name in results},
         'replay_path':str(replay_path),'replay_sha256':digest(replay_path)}
    return row


def enrich(row:dict):
    baseline=row['mean_baseline']
    for name,arms in [('legacy24input24output_uncentered',row['legacy24input24output_uncentered']),*row['arms'].items()]:
        floor=row['oracle_floor24'] if name=='legacy24input24output_uncentered' else row['oracle_floor_fulltrain']
        for d in arms.values():
            e=d['error'];d['error_divided_by_mean_baseline']=e/baseline if baseline>0 else None
            d['prediction_error_minus_corresponding_floor']=e-floor if floor is not None else None
            denom=baseline-floor if floor is not None else None
            d['fraction_of_oracle_headroom_closed']=(baseline-e)/denom if denom is not None and denom>0 else None
    for name in ('oracle_floor24','oracle_floor_fulltrain'):
        v=row[name];row[name+'_divided_by_mean_baseline']=v/baseline if v is not None and baseline>0 else None


def main():
    started=time.monotonic()
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/'replay').mkdir(exist_ok=True)
    if (RUN/'result.json').exists():
        if json.loads((RUN/'result.json').read_text()).get('status')=='complete':
            print('Existing complete run; refusing overwrite');return
        raise RuntimeError('Partial result exists; diagnose before retry')
    old,keys,labels,z,targets,binding=load_inputs()
    source=Path(__file__)
    binding['implementation_sha256']=digest(source)
    binding['test_sha256']=digest(source.with_name('test_step9_contribution_adequacy.py'))
    save_json(RUN/'input_binding.json',binding)
    rows=[]
    for target_name,features in targets.items():
        for fold in old['folds']:
            group=fold['heldout_group']
            path=RUN/f'{group}_{target_name}.json'
            if path.exists():
                row=json.loads(path.read_text())
                if row['replay_sha256']!=digest(Path(row['replay_path'])):raise RuntimeError('checkpoint replay mismatch')
            else:
                row=one_fold(target_name,features,z,keys,labels,group,fold,RUN)
                enrich(row)
                save_json(path,row)
            rows.append(row)
    summary={}
    for target_name in targets:
        subset=[r for r in rows if r['target']==target_name]
        agg={'groups':len(subset),'mean_baseline':float(np.mean([r['mean_baseline'] for r in subset])),
             'oracle_floor24':float(np.mean([r['oracle_floor24'] for r in subset])),
             'oracle_floor_fulltrain':float(np.mean([r['oracle_floor_fulltrain'] for r in subset])) if all(r['oracle_floor_fulltrain'] is not None for r in subset) else None,
             'arms':{}}
        for name in ('legacy24input24output_uncentered','24input_fulltrainingoutput_uncentered','24input_fulltrainingoutput_centered_unpenalizedmean','fullkernel_fulltrainingoutput_centered_unpenalizedmean'):
            agg['arms'][name]={}
            for p in PENALTIES:
                key=str(p)
                vals=[(r['legacy24input24output_uncentered'] if name.startswith('legacy') else r['arms'][name])[key] for r in subset]
                agg['arms'][name][key]={k:float(np.mean([v[k] for v in vals])) if all(v[k] is not None for v in vals) else None
                                          for k in ('error','error_divided_by_mean_baseline','prediction_error_minus_corresponding_floor','fraction_of_oracle_headroom_closed')}
        summary[target_name]=agg
    result={'schema':'step9_contribution_adequacy_result/1','status':'complete','protocol_sha256':PROTOCOL_HASH,
            'input_binding_sha256':digest(RUN/'input_binding.json'),'source_sha256':digest(source),
            'row_count':len(rows),'rows':rows,'summary':summary,
            'interpretation':'Exposed development adequacy only; no 414-panel evaluation or content-independence claim.',
            'elapsed_seconds':time.monotonic()-started}
    save_json(RUN/'result.json',result)
    receipt={'schema':'step9_contribution_implementation_receipt/1','status':'complete',
             'protocol_sha256':PROTOCOL_HASH,'source_sha256':digest(source),
             'test_sha256':binding['test_sha256'],'input_binding_sha256':digest(RUN/'input_binding.json'),
             'result_sha256':digest(RUN/'result.json'),'source_bytes_read':binding['source_bytes_read'],
             'elapsed_seconds':result['elapsed_seconds'],'output_bytes':sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()),
             'blas_threads':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
             'limits':'Coordinator resource forecasts, not user monetary limits.'}
    save_json(ROOT/'implementation_receipt.json',receipt)
    print(json.dumps({'summary':summary,'elapsed_seconds':result['elapsed_seconds'],'receipt':str(ROOT/'implementation_receipt.json')}))


if __name__=='__main__':main()
