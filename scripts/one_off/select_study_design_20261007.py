"""Legacy equal-cost site-design engine, retained for synthetic certification.

User clarification2026-10-08:18 counts images, including both dates of temporal
pairs. Production needs a mixed singleton/pair design with explicit image costs,
location identities and dependence; this engine does not implement that design.

All eligible candidates remain proposal-eligible. Bounded stochastic exchange reports
search termination, never global or one-exchange optimality. No NxN distance storage.
"""
from pathlib import Path
import argparse, itertools, json, math, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from assemble_study_population_20261007 import binding, digest, dump

def logdet(matrix):
    eig = np.linalg.eigvalsh(matrix)
    if not np.isfinite(eig).all() or eig[0] <= max(eig[-1], 1.) * 1e-12: return -np.inf
    return float(np.log(eig).sum())

def normalize_design(x, block=65536):
    """Invertible column scaling/whitening changes neither relative determinant nor rank."""
    n,p = x.shape; gram = np.zeros((p,p))
    for a in range(0,n,block):
        z = np.asarray(x[a:a+block], dtype=float)
        if not np.isfinite(z).all(): raise ValueError('Nonfinite explanatory terms; explicit eligibility/imputation required')
        gram += z.T @ z / n
    scale = np.sqrt(np.diag(gram))
    if np.any(scale <= 0): raise ValueError('Zero explanatory column')
    eig, vec = np.linalg.eigh(gram / scale[:,None] / scale[None,:])
    if eig[0] <= eig[-1]*1e-12: raise ValueError('Rank-deficient or numerically ill-conditioned full design')
    transform = ((vec/np.sqrt(eig)) @ vec.T) / scale[:,None]
    return transform

def information(x, selected, transform):
    z = np.asarray(x[selected], float) @ transform
    return z.T @ z / len(selected)

def upper_bound(x, k, iterations, gap_tolerance, block=65536):
    """Top-k capped-simplex tangent certificate, evaluated over EVERY candidate."""
    n,p = x.shape
    if k < p or n < k: raise ValueError('Insufficient sites for explanatory rank')
    transform = normalize_design(x, block); matrix = np.eye(p); best = np.inf; history=[]
    for iteration in range(iterations+1):
        inverse = np.linalg.inv(matrix); top_values=np.empty(0); top_ids=np.empty(0,dtype=int)
        for a in range(0,n,block):
            z=np.asarray(x[a:a+block],float) @ transform
            values=np.einsum('ij,jk,ik->i', z, inverse, z)/k
            take=np.argpartition(values, -min(k,len(values)))[-k:]
            vals=np.r_[top_values,values[take]]; ids=np.r_[top_ids,a+take]
            keep=np.argpartition(vals,-min(k,len(vals)))[-k:]; top_values=vals[keep];top_ids=ids[keep]
        current=logdet(matrix); gap=max(0.,float(top_values.sum()-p))
        # Conservative floating margin, separate from optimizer gap.
        bound=current+gap+1e-9*(1+abs(current)+float(top_values.sum()))
        best=min(best,bound);history.append(dict(iteration=iteration, logdet=current, gap=gap, upper_bound=best))
        if gap<=gap_tolerance or iteration==iterations: break
        vertex=information(x,top_ids,transform); direction=vertex-matrix
        result=minimize_scalar(lambda t: -logdet(matrix+t*direction), bounds=(0.,1.-1e-12), method='bounded',options={'xatol':1e-10})
        matrix=matrix+float(result.x)*direction
    return dict(upper_bound=best, transform=transform, history=history, bound_scope='All eligible candidates; relaxation omits geographic restrictions')

def efficiencies(designs, certificates, selected):
    answer=[]
    for x,c in zip(designs,certificates):
        value=logdet(information(x,selected,c['transform']))
        answer.append(float(np.exp((value-c['upper_bound'])/x.shape[1])) if np.isfinite(value) else 0.)
    return np.array(answer)

def separated(xy, selected, minimum):
    if len(set(selected)) != len(selected): return False
    if len(selected)<2: return True
    d=cdist(xy[selected],xy[selected]); d[np.diag_indices_from(d)]=np.inf
    # Coincident capture records cannot count as two physical sites, even at minimum=0.
    return bool(np.all(d>0) and np.all(d>=minimum))

def nearest(v, reference, scales, selected, block=8192):
    cent=np.asarray(v[selected],float)/scales
    for a in range(0,len(reference),block):
        yield a, cdist(np.asarray(reference[a:a+block],float)/scales,cent)

def coverage(v, reference, weights, scales, selected):
    total=0.
    for a,d in nearest(v,reference,scales,selected): total+=float(weights[a:a+len(d)] @ d.min(axis=1))
    return total/float(np.sum(weights))

def replacement_coverage(v, reference, weights, scales, selected, candidates, block=4096):
    """Exact objective for k × b one-site substitutions with O(block × (k+b)) storage."""
    result=np.zeros((len(selected),len(candidates))); points=np.asarray(v[candidates],float)/scales
    for a,d in nearest(v,reference,scales,selected,block):
        first=np.argmin(d,axis=1); ordered=np.partition(d,1,axis=1); best=ordered[:,0];second=ordered[:,1]
        new=cdist(np.asarray(reference[a:a+len(d)],float)/scales,points); w=weights[a:a+len(d)]
        for j in range(len(selected)):
            old=np.where(first==j,second,best);result[j]+=w @ np.minimum(old[:,None],new)
    return result/float(weights.sum())

def search(xy, v, reference, weights, scales, designs, certificates, thresholds,
           k, separation, starts, iterations, proposals, seed, checkpoint=None, resume=None):
    n=len(xy);rng=np.random.default_rng(seed); best=None; completed=[]
    if resume:
        rng.bit_generator.state=resume['rng_state'];best=resume['best'];completed=resume['completed_starts']
    for start in range(len(completed),starts):
        active=resume.get('active') if resume and resume.get('active') and resume['active']['start']==start else None
        if active:
            chosen=active['selected'];eff=np.asarray(active['efficiency_lower_bounds']);score=active['feasibility_score'];loss=active['coverage'];history=active['history'];begin=active['next_iteration']
        else:
            chosen=[]
            for idx in rng.permutation(n):
                trial=chosen+[int(idx)]
                if separated(xy,trial,separation):chosen=trial
                if len(chosen)==k:break
            if len(chosen)!=k:
                completed.append(dict(start=start,status='random_start_spacing_failed'));continue
            eff=efficiencies(designs,certificates,chosen);score=float(np.minimum(np.log(np.maximum(eff,1e-300)/thresholds),0).sum())
            loss=coverage(v,reference,weights,scales,chosen) if score>=-1e-12 else None
            history=[];begin=0
        for iteration in range(begin,iterations):
            candidates=rng.choice(n,size=min(proposals,n),replace=False); candidates=candidates[~np.isin(candidates,chosen)]
            feasible=[]; improvement=None
            for j in range(k):
                for ci,idx in enumerate(candidates):
                    trial=chosen.copy();trial[j]=int(idx)
                    if not separated(xy,trial,separation):continue
                    ef=efficiencies(designs,certificates,trial);s=float(np.minimum(np.log(np.maximum(ef,1e-300)/thresholds),0).sum())
                    if score < -1e-12 and s > score+1e-10 and (improvement is None or s>improvement[0]): improvement=(s,trial,ef)
                    if s>=-1e-12:feasible.append((j,ci,ef))
            if score < -1e-12:
                if improvement:score,chosen,eff=improvement
                if score>=-1e-12:loss=coverage(v,reference,weights,scales,chosen)
            elif feasible:
                # Each proposed feasible improvement is checked on the entire reference population.
                losses=replacement_coverage(v,reference,weights,scales,chosen,candidates)
                j,ci,ef=min(feasible,key=lambda t:losses[t[0],t[1]])
                if losses[j,ci] < loss-1e-12:
                    chosen[j]=int(candidates[ci]);loss=float(losses[j,ci]);eff=ef
            history.append(dict(iteration=iteration,feasibility_score=score,coverage=loss,efficiency_lower_bounds=eff.tolist()))
            if checkpoint:dump(checkpoint,dict(best=best,completed_starts=completed,rng_state=rng.bit_generator.state,active=dict(start=start,selected=chosen,efficiency_lower_bounds=eff.tolist(),feasibility_score=score,coverage=loss,history=history,next_iteration=iteration+1)))
        record=dict(start=start,status='feasible' if score>=-1e-12 else 'feasibility_not_found', selected=chosen, coverage=loss, efficiency_lower_bounds=eff.tolist(),history=history)
        completed.append(record)
        if score>=-1e-12 and (best is None or loss<best['coverage']):best=record
        if checkpoint:dump(checkpoint,dict(best=best,completed_starts=completed,rng_state=rng.bit_generator.state))
    return dict(best=best, completed_starts=completed, status='feasible_search_budget_exhausted' if best else 'feasibility_not_found', optimality_claim='none; bounded random-proposal exchange, every eligible candidate proposal-eligible')

def array(path): return np.load(path,mmap_mode='r',allow_pickle=False)

def canonical_coordinates(receipt, candidate_ids, xy):
    """Validate eligible coordinates against the hashed, exhaustive canonical frame."""
    receipt=Path(receipt);population=json.loads(receipt.read_text());n=population['rows']
    ids=np.asarray(candidate_ids)
    if not np.issubdtype(ids.dtype,np.integer) or (ids<0).any() or (ids>=n).any() or len(np.unique(ids))!=len(ids):raise ValueError('Invalid canonical candidate identities')
    if xy.shape!=(len(ids),2):raise ValueError('Candidate coordinate dimensions differ')
    inverse=np.full(n,-1,dtype=np.int64);inverse[ids]=np.arange(len(ids));seen=np.zeros(n,bool)
    for path in sorted(receipt.parent.glob('part-*.parquet')):
        if digest(path)!=json.loads(path.with_suffix('.json').read_text())['sha256']:raise ValueError('Canonical population part changed')
        table=pq.read_table(path,columns=['capture_id','capture_e','capture_n']);source=table['capture_id'].to_numpy()
        if not np.issubdtype(source.dtype,np.integer) or (source<0).any() or (source>=n).any() or len(np.unique(source))!=len(source) or seen[source].any():raise ValueError('Invalid or repeated population identities')
        seen[source]=True;positions=inverse[source];eligible=positions>=0
        coordinates=np.column_stack([table[c].to_numpy() for c in ['capture_e','capture_n']])
        if not np.array_equal(coordinates[eligible],xy[positions[eligible]]):raise ValueError('Candidate coordinates differ from canonical population')
    if not seen.all():raise ValueError('Canonical population omits identities')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    cfg=json.loads(args.config.read_text());out=args.out;out.mkdir(parents=True,exist_ok=True)
    if cfg.get('mode') == 'qualified_release':
        raise ValueError('Production selector superseded by the 2026-10-08 clarification: '
                         '18 images total, including temporal pairs at shared locations. '
                         'The legacy independent-site engine cannot enforce mixed image costs '
                         'or paired-observation dependence; use the forthcoming paired-image design.')
    required=['mode','k','candidate_ids','candidate_xy','candidate_visual','reference_visual','reference_weights','axis_scales','models','minimum_separation_m','minimum_relative_efficiency','starts','iterations','proposals_per_iteration','seed','relaxation_iterations','relaxation_gap','population_receipt','eligibility_receipt','release_receipt','candidate_visual_ids','candidate_xy_ids','reference_ids','reference_weight_ids','axis_ids','release_axis_ids']
    missing=(set(required)-cfg.keys())|{key for key in required if cfg.get(key) is None}
    if missing:raise ValueError('Missing explicit settings: '+str(sorted(missing)))
    if not cfg['models']:raise ValueError('At least one explicit explanatory model is required')
    if cfg['mode'] not in ['synthetic_certification','qualified_release']:raise ValueError('Unrecognized mode')
    if cfg['mode']=='qualified_release':
        if cfg.get('qualified_frozen_release_attested') is not True:raise ValueError('Qualified release attestation required; this tool does not qualify a model')
    elif cfg.get('synthetic') is not True:raise ValueError('Synthetic certification must be explicit')
    paths=[cfg[k] for k in ['candidate_ids','candidate_xy','candidate_visual','reference_visual','reference_weights','axis_scales','population_receipt','eligibility_receipt','release_receipt','candidate_visual_ids','candidate_xy_ids','reference_ids','reference_weight_ids','axis_ids','release_axis_ids']]+[m['ids'] for m in cfg['models']]+[m['matrix'] for m in cfg['models']]
    if cfg['mode']=='qualified_release':
        excluded_path=json.loads(Path(cfg['eligibility_receipt']).read_text())['excluded_records']
        paths.append(excluded_path)
        canonical_parts=sorted(Path(cfg['population_receipt']).parent.glob('part-*.parquet'))
        paths+=canonical_parts+[p.with_suffix('.json') for p in canonical_parts]
    contract=dict(configuration=cfg,files=binding(paths),receipt_sha256={k:digest(cfg[k]) for k in ['population_receipt','eligibility_receipt','release_receipt']},implementation_sha256=digest(__file__))
    if cfg['mode']=='qualified_release':contract['excluded_records_sha256']=digest(excluded_path)
    if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed-input resume refused')
    dump(out/'INPUTS.json',contract)
    if (out/'DONE.json').exists():print('Already complete');return
    ids=pq.read_table(cfg['candidate_ids']).to_pandas();xy=array(cfg['candidate_xy']);v=array(cfg['candidate_visual']);ref=array(cfg['reference_visual']);weights=array(cfg['reference_weights']);scales=array(cfg['axis_scales']);designs=[array(m['matrix']) for m in cfg['models']]
    if 'capture_id' not in ids or ids.capture_id.duplicated().any():raise ValueError('Missing/duplicate candidate capture identity')
    expected=ids['capture_id'].to_numpy()
    if cfg['mode']=='qualified_release':
        population=json.loads(Path(cfg['population_receipt']).read_text());eligibility=json.loads(Path(cfg['eligibility_receipt']).read_text())
        if population.get('complete_population') is not True:raise ValueError('Full canonical population receipt required')
        if eligibility.get('population_receipt_sha256')!=digest(cfg['population_receipt']) or eligibility.get('eligible_ids_sha256')!=digest(cfg['candidate_ids']):raise ValueError('Eligibility receipt does not bind population and eligible identities')
        if eligibility.get('eligible_count')!=len(ids) or eligibility.get('input_population_count')!=population.get('rows'):raise ValueError('Eligibility population counts differ')
        if not {'capture_e','capture_n'}.issubset(ids.columns) or not np.array_equal(ids[['capture_e','capture_n']].to_numpy(),xy):raise ValueError('Canonical candidate coordinates must accompany identities and match exactly')
        excluded=pq.read_table(eligibility['excluded_records']).to_pandas()
        if not {'capture_id','reason'}.issubset(excluded.columns) or excluded.reason.isna().any() or excluded.reason.astype(str).str.strip().eq('').any():raise ValueError('Every excluded record needs an explicit reason')
        if not np.array_equal(np.sort(np.r_[expected,excluded.capture_id.to_numpy()]),np.arange(population['rows'])):raise ValueError('Eligible plus excluded records do not exhaust the canonical population exactly once')
        canonical_coordinates(cfg['population_receipt'],expected,xy)
    for path in [cfg['candidate_visual_ids'],cfg['candidate_xy_ids']]+[m['ids'] for m in cfg['models']]:
        observed=pq.read_table(path,columns=['capture_id'])['capture_id'].to_numpy()
        if not np.array_equal(expected,observed):raise ValueError('Candidate array identity/order mismatch')
    reference_id_column=cfg.get('reference_id_column','reference_id')
    ri=pq.read_table(cfg['reference_ids'],columns=[reference_id_column])[reference_id_column]
    wi=pq.read_table(cfg['reference_weight_ids'],columns=[reference_id_column])[reference_id_column]
    if not ri.equals(wi) or len(ri)!=len(ref) or len(set(ri.to_pylist()))!=len(ri):raise ValueError('Reference identities/weights mismatch or duplicate identity')
    axis_ids=json.loads(Path(cfg['axis_ids']).read_text());release_axes=json.loads(Path(cfg['release_axis_ids']).read_text())
    if axis_ids!=release_axes or len(axis_ids)!=v.shape[1] or len(set(axis_ids))!=len(axis_ids):raise ValueError('Axis identity/order mismatch')
    if any(len(z)!=len(ids) for z in [xy,v,*designs]) or xy.shape!=(len(ids),2):raise ValueError('Candidate dimensions differ')
    if ref.shape[1]!=v.shape[1] or scales.shape!=(v.shape[1],) or weights.shape!=(len(ref),):raise ValueError('Metric dimensions differ')
    for z in [xy,v,ref,weights,scales]:
        for a in range(0,len(z),65536):
            if not np.isfinite(z[a:a+65536]).all():raise ValueError('Nonfinite input; eligibility must be explicit')
    if (weights<0).any() or weights.sum()<=0 or (scales<=0).any():raise ValueError('Invalid reference weights / scales')
    thresholds=np.broadcast_to(np.asarray(cfg['minimum_relative_efficiency'],float),(len(designs),))
    if not np.isfinite(thresholds).all() or (thresholds<=0).any() or (thresholds>1).any():raise ValueError('Invalid D-efficiency requirement')
    if not np.isfinite(cfg['minimum_separation_m']) or cfg['k']<2 or any(cfg[k]<1 for k in ['starts','iterations','proposals_per_iteration']) or cfg['minimum_separation_m']<0:raise ValueError('Invalid search settings')
    certs=[]
    for i,x in enumerate(designs):
        path=out/f'certificate-{i}.json'
        if path.exists():c=json.loads(path.read_text());c['transform']=np.asarray(c['transform'])
        else:
            c=upper_bound(x,cfg['k'],cfg['relaxation_iterations'],cfg['relaxation_gap']);dump(path,{**c,'transform':c['transform'].tolist()})
        certs.append(c)
    checkpoint=out/'CHECKPOINT.json';resume=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
    result=search(xy,v,ref,weights,scales,designs,certs,thresholds,cfg['k'],cfg['minimum_separation_m'],cfg['starts'],cfg['iterations'],cfg['proposals_per_iteration'],cfg['seed'],checkpoint,resume)
    if result['best']:
        selected=result['best']['selected'];table=pa.Table.from_pandas(ids.iloc[selected].reset_index(drop=True),preserve_index=False);pq.write_table(table,out/'selected.parquet')
        diagnostics=[]
        for model,x,c in zip(cfg['models'],designs,certs):
            singular=np.linalg.svd(np.asarray(x[selected],float)@c['transform'],compute_uv=False)
            diagnostics.append(dict(model=model['name'],singular_values_whitened=singular.tolist(),condition_number=float(singular[0]/singular[-1])))
        result['design_diagnostics']=diagnostics
        # Full-population replacement diagnostics streamed in batches, not a selected shortlist.
        if cfg.get('all_replacements',False):
            directory=out/'replacements';directory.mkdir(exist_ok=True)
            for a in range(0,len(ids),32):
                target=directory/f'part-{a:09d}.parquet'
                if target.exists():continue
                candidates=np.arange(a,min(a+32,len(ids)));losses=replacement_coverage(v,ref,weights,scales,selected,candidates);rows=[]
                for j in range(cfg['k']):
                    for ci,idx in enumerate(candidates):
                        trial=selected.copy();trial[j]=int(idx);ef=efficiencies(designs,certs,trial);ok=separated(xy,trial,cfg['minimum_separation_m'])
                        rows.append(dict(removed_capture_id=int(ids.capture_id.iloc[selected[j]]),replacement_capture_id=int(ids.capture_id.iloc[idx]),coverage=float(losses[j,ci]),spacing_valid=ok,efficiency_lower_bounds=ef.tolist(),feasible=ok and bool((ef>=thresholds).all())))
                temp=target.with_suffix('.tmp');pq.write_table(pa.Table.from_pylist(rows),temp,compression='zstd');temp.replace(target)
            result['replacement_scope']='every eligible candidate, each selected slot'
        else:result['replacement_scope']='not requested; full replacement scan costs candidate × reference distance evaluation and is explicitly optional'
    result.update(mode=cfg['mode'],real_site_selection=cfg['mode']=='qualified_release',candidates=len(ids),references=len(ref),inputs_sha256=digest(out/'INPUTS.json'))
    dump(out/'DONE.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['completed_starts','best']},indent=2))

if __name__=='__main__':main()
