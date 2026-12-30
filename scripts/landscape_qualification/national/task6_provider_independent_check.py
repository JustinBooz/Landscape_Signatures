"""Selected independent checks of Task 6 saved moments and streaming covariance.

Uses multivariate Welford updates, not the producer's centered-array reductions.
Checks both scopes/all encoders and three of 199 shuffles. No native bank read.
"""
from pathlib import Path
import json, hashlib, time, resource
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
PROTOCOL=ROOT/'v2/task6_provider_recurrence_protocol_20261230.json'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def online(a,b,groups):
    cross=ea=eb=0.0
    for ix in groups:
        ma=np.zeros(a.shape[1],np.float64);mb=ma.copy();n=0
        for k in ix:
            n+=1;da=a[k]-ma;db=b[k]-mb
            ma+=da/n;mb+=db/n
            cross+=float(da @ (b[k]-mb))
            ea+=float(da @ (a[k]-ma));eb+=float(db @ (b[k]-mb))
    return cross,ea,eb,cross/np.sqrt(ea*eb)

def main():
    start=time.monotonic();p=json.loads(PROTOCOL.read_text());out=Path(p['output_root']);src=Path(p['input_root'])
    summary=json.loads((out/'summary.json').read_text())
    assert summary['binding']['protocol_sha256']==digest(PROTOCOL)
    support=pq.read_table(out/'support.parquet').to_pandas()
    assert len(support)==1062 and support.cell_id.nunique()==1062
    assert support[['apple_captures','google_captures']].min().min()>=20
    assert not (support.season=='unknown').any()
    checks=[];source_checks=[]
    slots=[0,len(support)//2,len(support)-1];uids=support.iloc[slots].unit_id.tolist()
    for bank,dim in p['banks'].items():
        a=np.load(out/f'{bank}.apple_means.npy');b=np.load(out/f'{bank}.google_means.npy')
        assert a.dtype==np.float64 and b.dtype==np.float64 and a.shape==b.shape==(1062,dim)
        rows=pq.read_table(src/f'compute/{bank}.strata.parquet',filters=[('unit_id','in',uids),('provider','in',['apple','google'])]).to_pylist()
        lookup={(r['unit_id'],r['season'],r['provider']):r for r in rows}
        for pos in slots:
            u=support.iloc[pos]
            for provider,array in [('apple',a),('google',b)]:
                r=lookup[(int(u.unit_id),u.season,provider)]
                assert r['capture_count']==int(u[provider+'_captures'])
                vector=np.frombuffer(r['vector_sum_f64le'],dtype='<f8')/r['capture_count']
                assert np.array_equal(vector,array[pos])
                source_checks.append({'bank':bank,'unit_id':int(u.unit_id),'season':u.season,'provider':provider,'exact':True})
        for scope,cols in [('primary',['stl_type','season']),('local_sensitivity',['stl_type','season','block20_x','block20_y'])]:
            # Independent grouping from the saved row metadata.
            groups=[g.index.to_numpy() for _,g in support.groupby(cols,sort=True) if len(g)>=2]
            ids=np.sort(np.concatenate(groups))
            d=json.loads((out/f'{scope}.scope.json').read_text())
            assert ids.tolist()==d['included_indices']
            assert len(groups)==d['groups'] and len(ids)==d['rows']
            permutations=np.load(out/f'{scope}.permutations.npy')
            assert permutations.shape==(199,len(support))
            for permutation in permutations:
                for ix in groups:assert np.array_equal(np.sort(permutation[ix]),np.sort(ix))
            c,ea,eb,value=online(a,b,groups)
            result=summary['results'][bank][scope]
            observed=[c,ea,eb,value];recorded=[result['covariance'],result['apple_energy'],result['google_energy'],result['R']]
            assert np.allclose(observed,recorded,rtol=1e-10,atol=1e-12),(bank,scope,observed,recorded)
            checks.append({'bank':bank,'scope':scope,'kind':'observed','R':value,'R_absolute_difference':abs(value-result['R'])})
            for j in [0,99,198]:
                value=online(a,b[permutations[j]],groups)[3]
                assert np.isclose(value,result['null_R'][j],rtol=1e-10,atol=1e-12)
                checks.append({'bank':bank,'scope':scope,'kind':'shuffle','permutation':j,'R_absolute_difference':abs(value-result['null_R'][j])})
    receipt={'status':'pass','scope':'18 source-stratum means exact; all6 observed statistics via independent streaming Welford;3of199shuffle values per encoder/scope;allpermutation group memberships','checks':checks,'source_checks':source_checks,'protocol_sha256':digest(PROTOCOL),'checker_sha256':digest(Path(__file__)),'summary_sha256':digest(out/'summary.json'),'wall_seconds':time.monotonic()-start,'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'not_certified':['full second run','underlying image identity and source geometry beyond existing Step5 bindings','all199 numerical shuffle values','causal acquisition independence','semantic interpretation']}
    (out/'independent_check.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['checks','source_checks']}))
if __name__=='__main__':main()
