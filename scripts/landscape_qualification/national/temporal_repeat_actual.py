"""Run the explicitly admitted finite cached temporal development measurement."""
from __future__ import annotations
import argparse, hashlib, io, json, os, resource, shutil, time
from pathlib import Path
import numpy as np
from scripts.landscape_qualification.national.hq import FrozenHQTransform, TransformBinding
from scripts.landscape_qualification.national.repeat_contrast import contrast, pool_by_place_count


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def stat(p):
    s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]


def run(admission_path, output):
    start=time.monotonic(); admission=json.loads(admission_path.read_text())
    assert admission['permission']=='finite_temporal_development_20261228'
    assert not output.exists(), 'Refuse to overwrite a prior attempt'
    output.mkdir(parents=True)
    reads=0;bound={}; guards=0
    def guard():
        nonlocal guards
        mem={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
        assert mem['MemAvailable']>=24*2**30
        assert shutil.disk_usage(output).free>=40*2**30
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=2*2**30
        assert time.monotonic()-start<=120
        assert reads<=512*2**20
        guards+=1
    def bind(path, expected):
        nonlocal reads
        p=Path(path);s=stat(p);assert digest(p)==expected, str(p)
        reads+=s[2];bound[str(p)]={'sha256':expected,'stat':s};guard()
    def load_json(path):
        nonlocal reads
        p=Path(path);reads+=p.stat().st_size;return json.loads(p.read_text())
    try:
        guard()
        for p,h in admission['inputs'].items():bind(p,h)
        roster=load_json(admission['roster']);city=load_json(admission['city']);national=load_json(admission['national'])
        assert national['exact_capture_catalog_matches']==0 and national['endpoint_count']==392
        catalog=Path(admission['national_catalog'])
        s=catalog.stat();ns=national['stat_before_after_catalog_hash']['after']
        assert [s.st_size,s.st_mtime_ns,s.st_ino]==[ns['size_bytes'],ns['mtime_ns'],ns['inode']]
        # Recheck the small, exact protection inputs, including live registers.
        for p,rec in city['io']['source_hashes_and_stats'].items():bind(p,rec['sha256'])
        state={r['endpoint_id']:r['state'] for r in city['per_identity_status']}
        supported={(r['type'],r['before_month'],r['after_month']) for r in roster['strata'] if r['descriptive_support']}
        selected=[r for r in roster['selected'] if (r['stl_type'],r['before_month'],r['after_month']) in supported]
        assert len(selected)==admission['places']==54
        groups={k:[r for r in selected if (r['stl_type'],r['before_month'],r['after_month'])==k] for k in sorted(supported)}
        endpoints=sorted({r[s+'_endpoint_id'] for r in selected for s in ['before','after']})
        assert len(endpoints)==108 and all(state[e] in ('no_recorded_overlap','exposed_only') for e in endpoints)
        inv=load_json(admission['inventory'])['observed_image_artifacts']
        paths={r['endpoint_id']:r for r in inv['candidate_paths_and_stats']}
        tb=load_json(admission['transform_receipt'])['transform_binding'];binding=TransformBinding(**tb)
        model_inputs=load_json(inv['endpoint_score_manifest_path'])
        assert model_inputs['code_sha256']==admission['writer_sha256']
        assert model_inputs['model']==binding.model_id
        assert model_inputs['axes_sha256']==binding.axes_file_sha256
        assert model_inputs['visual_state_sha256']==binding.visual_state_sha256
        bind(admission['axes'],binding.axes_file_sha256)
        transform=FrozenHQTransform.from_npz(admission['axes'],binding,max_batch_rows=4)
        reads+=2*Path(admission['axes']).stat().st_size
        profiles={};max_storage={k:0. for k in ['full','H','Q']}
        for eid in endpoints:
            p=paths[eid];receipt=load_json(p['receipt_path'])
            assert receipt['endpoint_id']==eid and receipt['supported_views']==4 and receipt['heading_harmonized'] is False
            assert receipt['binding_sha256']==inv['endpoint_score_manifest_sha256']
            crop=Path(p['feature_path']).parent.parent/'receipts'/f"{p['asset_key']}.json"
            bind(crop,receipt['crop_receipt_sha256'])
            crop_receipt=load_json(crop);assert crop_receipt['endpoint_id']==eid and len(crop_receipt['faces'])==4
            # The pinned writer makes scores[view,axis] by a single final FP32
            # cast. Neither the receipt nor this loader substitutes a capture mean.
            fp=Path(p['feature_path']);raw=fp.read_bytes();reads+=len(raw)
            expected=receipt['scores_sha256'];assert hashlib.sha256(raw).hexdigest()==expected==p['feature_sha256_recorded_not_recomputed']
            bound[str(fp)]={'sha256':expected,'stat':stat(fp)}
            with np.load(io.BytesIO(raw),allow_pickle=False) as f:
                z=f['scores'];si=f['supported']
                assert z.shape==(4,2112) and z.dtype==np.float32 and np.isfinite(z).all()
                assert np.array_equal(si,np.arange(4))
            rec=transform.recover(z,binding=binding,storage_kind='view_float32')
            profiles[eid]={'full':z.astype(np.float64).mean(0),'H':rec.h.mean(0),'Q':rec.q.mean(0)}
            for k,v in [('H',rec.storage_error_bound_h),('Q',rec.storage_error_bound_q)]:
                max_storage[k]=max(max_storage[k],float(np.max(v.mean(0))))
            from scripts.landscape_qualification.national.hq import single_rounding_bound
            max_storage['full']=max(max_storage['full'],float(single_rounding_bound(z).mean(0).max()))
            guard()
        results={};rng=np.random.default_rng(20261228)
        permutations={k:[rng.permutation(len(rs)) for _ in range(100)] for k,rs in groups.items()}
        for family in ['full','H','Q']:
            parts=[];arrays={}
            for key,rs in groups.items():
                a=np.array([profiles[r['before_endpoint_id']][family] for r in rs])
                b=np.array([profiles[r['after_endpoint_id']][family] for r in rs]);arrays[key]=(a,b)
                parts.append({'stratum':list(key),'blocks':len({tuple(r['block_10km']) for r in rs}),**contrast(a,b)})
            control=[]
            for j in range(100):
                control.append(pool_by_place_count([contrast(a,b[permutations[k][j]]) for k,(a,b) in arrays.items()])['contrast'])
            results[family]={'pooled':pool_by_place_count(parts),'strata':parts,
                             'permuted_C_quantiles':dict(zip(['min','q025','median','q975','max'],map(float,np.quantile(control,[0,.025,.5,.975,1])))),
                             'permuted_C':control,'permutations':100,'p_value':None}
            guard()
        for p,rec in bound.items():
            assert stat(p)==rec['stat'] and digest(p)==rec['sha256'],p
            reads+=Path(p).stat().st_size;guard()
        s=catalog.stat();assert [s.st_size,s.st_mtime_ns,s.st_ino]==[ns['size_bytes'],ns['mtime_ns'],ns['inode']]
        result={'status':'measured_development_only','places':len(selected),'endpoints':len(endpoints),'views':4*len(endpoints),'strata':len(groups),'blocks_10km':len({tuple(r['block_10km']) for r in selected}),
                'endpoint_city_states':{s:sum(state[e]==s for e in endpoints) for s in sorted(set(state.values()))},'results':results,
                'max_capture_mean_component_storage_bound':max_storage,'bounds_scope':'Final per-view score storage only; excludes upstream inference, FP64 evaluation and reduction roundoff. Full inverse applied before H/Q split.',
                'source_bindings':bound,'admission_sha256':digest(admission_path),'internal_wall_seconds_excludes_imports_final_output':time.monotonic()-start,'logical_bytes_read_account':reads,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'guard_checks':guards,
                'limits':admission['limits']}
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        assert sum(p.stat().st_size for p in output.iterdir() if p.is_file())<16*2**20
        print(json.dumps({k:result[k] for k in ['status','places','endpoints','views','strata','blocks_10km','internal_wall_seconds_excludes_imports_final_output','logical_bytes_read_account','peak_rss_bytes']}))
    except BaseException as e:
        (output/'failure.json').write_text(json.dumps({'error':repr(e),'elapsed_seconds':time.monotonic()-start,'logical_bytes_read_account':reads},indent=2)+'\n')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--admission',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.admission,a.output)
