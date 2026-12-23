"""Generated files only: independent arithmetic, exact ranges and hostile metadata."""
from dataclasses import asdict, replace
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import torch

from . import reconstruction as K
from . import reconstruction_runner as R
from . import reconstruction_source as S


def full_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    path=Path(path).resolve();st=path.stat()
    return dict(identity=dict(path=str(path),resolved=str(path),bytes=st.st_size,device=st.st_dev,inode=st.st_ino,
                              mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns),surface=R._surface(path.parent),
                verification='fresh_full_sha256',sha256=full_hash(path))


def limits():
    return S.Limits(max_images=8,max_files=20,max_contract_bytes=1<<20,max_header_bytes=1<<20,
                    max_json_bytes=1<<20,max_zip_members=64,max_mapped_file_bytes=8<<20,
                    max_hash_bytes=16<<20,max_range_bytes=1<<20,max_logical_bytes=32<<20,
                    max_nnz_per_cell=300,max_nnz_per_image=64*300,max_dictionary_bytes=1<<20,
                    max_output_bytes=2<<20,max_rss_bytes=3<<30,max_seconds=60.)


def approve(contract, lim):
    return dict(schema=S.VERSION+'/admission',approved=True,scope='generated_fixture_only',
                purpose='C1_stored_code_reconstruction',reviewer='generated fixture only',
                contract_sha256=K.fingerprint(contract),code_binding=S.source_code_binding(),runtime_binding=S.runtime_binding(),limits=asdict(lim),
                reviewed_prior_certificates=[],byte_traversal='declared_integrity_hashes_and_bounded_zip_header_windows',
                parameter_access=dict(file='parameters',arrays=['W_dec','b_dec'],all_atoms=True))


class Fixture:
    """Producer-style generated Torch/NPY/raw files; no source-reader helpers."""
    def __init__(self, root, complete_images=False):
        self.root=Path(root);self.D,self.M,self.N=5,300,4
        rng=np.random.default_rng(7741)
        self.q=rng.integers(-12,13,(4,64,self.D),dtype=np.int8)
        self.scale=np.linspace(.02,.31,256,dtype=np.float32).reshape(4,64).astype(np.float16)
        self.q[:,2]=0; self.q[2]=0; self.scale[2]=0
        self.W=rng.normal(0,.15,(self.M,self.D)).astype(np.float32)
        self.bias=np.array([.1,-.2,.3,.4,-.5],np.float32)
        self.ptr=[0];self.ids=[];self.values=[]
        for g in range(4):
            for cell in range(64):
                if cell==1: ii=[];vv=[]
                elif cell==4: ii=list(range(257));vv=np.linspace(.001,.1,257,dtype=np.float32).astype(np.float16)
                elif cell==3: ii=[2,1];vv=np.array([-0.,0.],np.float16)
                else: ii=[(g+cell)%self.M,(g+cell+9)%self.M];vv=np.array([.137+g/50,.319+cell/150],np.float16)
                self.ids.extend(ii);self.values.extend(vv);self.ptr.append(len(self.ids))
        self.ptr=np.array(self.ptr,np.int64);self.ids=np.array(self.ids,np.uint16);self.values=np.array(self.values,np.float16)
        self.paths={};self.parts=[]
        for n,g0 in enumerate((0,2)):
            stem=f'fixture-{n}';p=self.root/(stem+'.vitl.patch8x8_1024.pt')
            payload=dict(q=torch.from_numpy(self.q[g0:g0+2].copy()),scale=torch.from_numpy(self.scale[g0:g0+2].copy()),
                         sample_keys=[f'key-{g}' for g in range(g0,g0+2)],image_type=['front']*2,contract=S.CONTRACT,
                         row_contract=f'rows positionally identical to training_data_v2_7b/{stem}.pt')
            torch.save(payload,p);self.paths[f'dense{n}']=p
            p=self.root/(stem+'.vitl.rows.json')
            p.write_text(json.dumps(dict(rows=2,n_done=2-int(n==1),n_missing=int(n==1),missing_rows=[0] if n==1 else [],contract=S.CONTRACT)))
            self.paths[f'missing{n}']=p
            self.parts.append(dict(stem=stem,row_start=g0,row_end=g0+2,token_start=g0*64,token_end=(g0+2)*64,
                                   nnz_start=int(self.ptr[g0*64]),nnz_end=int(self.ptr[(g0+2)*64])))
        for key,name,array in [('indptr','indptr.npy',self.ptr),('primary','primary.npy',np.array([1|(1<<63)]*4,np.uint64)),
                               ('invalid','invalid.npy',np.array([(1<<1)|(1<<2)]*4,np.uint64))]:
            p=self.root/name;np.save(p,array);self.paths[key]=p
        for key,name,array in [('indices','indices_uint16.mmap',self.ids),('values','values_uint16.mmap',self.values.view(np.uint16))]:
            p=self.root/name;p.write_bytes(array.tobytes()+b'PAD!PAD!');self.paths[key]=p
        p=self.root/'layout.json';p.write_text(json.dumps(dict(rows=4,tokens=256,nnz=len(self.ids),index_dtype='uint16',
           value_dtype='float16_bits_uint16',pointer_dtype='int64',parts=self.parts)));self.paths['layout']=p
        self.paths['complete']=self.root/'complete.json';self.refresh_complete()
        p=self.root/'params.pt';torch.save(dict(W_dec=torch.from_numpy(self.W),b_dec=torch.from_numpy(self.bias)),p);self.paths['parameters']=p
        cells=list(range(64)) if complete_images else [0,1,2,3,4,63]
        shared=dict(family='region',dense_generation='fixture_dense:v1',sparse_generation='fixture_raw_csr:v1',decoder_generation='fixture_dictionary:v1',
                    mask_generation='fixture_evidence_masks:v1',normalization='q_int8_scale_fp16_l2_fp32_epsilon_1e-6',
                    population_contract='finite_generated_cells_not_national',key_schema='source,capture:v1')
        accounts={name:asdict(K.AccountBinding(**shared,weight_policy=policy,zero_target_policy='include_present_zero'))
                  for name,policy in [('token','one_per_included_cell'),('mass','explicit_unequal_generated_mass') ]}
        images=[]
        for ordinal,g in enumerate((0,3,2,1)):
            n=g//2
            images.append(dict(ordinal=ordinal,image_uid=f'uid-{g}',global_index=g,canonical_global_index=0 if g==3 else g,
                row_role='duplicate_export' if g==3 else 'canonical',capture_id=11 if g in (0,3) else 12+g,group_id=3,
                compact_array_row=900+g,identity_namespace='national_native_global_index',row_index_in_file=g%2,
                embedding_file=f'fixture-{n}.pt',sample_key=f'key-{g}',image_type='front',source=f'provider-{n}',
                dense_file=f'dense{n}',missing_file=f'missing{n}',cells=cells,
                retained_bits=sum(1<<cell for cell in cells if cell!=3),expected_primary_bits=1|(1<<63),expected_invalid_bits=(1<<1)|(1<<2),
                keys={'source':f'provider-{n}','capture':'shared' if g in (0,3) else f'capture-{g}'},
                weights={'token':[1.]*len(cells),'mass':[(j+1)*(ordinal+1)/17 for j in range(len(cells))]},
                purpose_decisions={x:dict(membership='unknown_closed',decision='approved_for_this_engineering_read',reason='generated synthetic fixture has no actual protected observations') for x in S.PURPOSES}))
        self.contract=dict(schema=S.VERSION+'/contract',family='region',population_contract=shared['population_contract'],
            support_policy='explicit_fixture_bits_no_norm_or_code_cutoff',c0_generation='synthetic_identity_fixture',
            dense_generation=shared['dense_generation'],sparse_generation=shared['sparse_generation'],decoder_generation=shared['decoder_generation'],
            mask_generation=shared['mask_generation'],key_schema=shared['key_schema'],availability_policy='complete_dense_missing_ledger_and_existing_flat_bank',
            cell_population='complete_original_image' if complete_images else 'approved_original_cells',lattice_cells=64,dimension=self.D,dictionary_size=self.M,
            key_names=['source','capture'],accounts=accounts,images=images,files={k:pin(p) for k,p in self.paths.items()})
        self.limits=limits()

    def refresh_complete(self):
        self.paths['complete'].write_text(json.dumps(dict(complete=True,rows=4,tokens=256,nnz=len(self.ids),
             layout_sha256=full_hash(self.paths['layout']),products={str(self.paths[k]):full_hash(self.paths[k]) for k in ['indptr','indices','values']})))

    def repin(self):
        self.refresh_complete();self.contract['files']={k:pin(p) for k,p in self.paths.items()}

    def source(self,contract=None,admission=None,lim=None):
        contract=self.contract if contract is None else contract;lim=self.limits if lim is None else lim
        return S.RegionalSource(contract,approve(contract,lim) if admission is None else admission,lim)

    def expected(self,ordinal):
        r=self.contract['images'][ordinal];g=r['global_index'];cells=r['cells'];present=(g!=2)
        q=self.q[g,cells].copy() if present else np.zeros((len(cells),self.D),np.int8)
        sc=self.scale[g,cells].copy() if present else np.zeros(len(cells),np.float16)
        x=q.astype(np.float32)*sc.astype(np.float32)[:,None]
        x/=np.maximum(np.sqrt(np.sum(x*x,axis=1,dtype=np.float32))[:,None],np.float32(1e-6))
        y=np.tile(self.bias,(len(cells),1))
        for j,cell in enumerate(cells):
            if present:
                lo,hi=self.ptr[g*64+cell:g*64+cell+2]
                # Direct, independent dense coefficient row, preserving every atom/value.
                z=np.zeros(self.M,np.float32);z[self.ids[lo:hi]]=self.values[lo:hi].astype(np.float32)
                y[j]+=z@self.W
        return x,y


class GeneratedRunnerBridge:
    """Test-only proof that explicit generated fixtures fit the frozen runner.

    This wrapper is not shipped in the source adapter and refuses its real scope.
    """
    def __init__(self,source):
        if source.binding()['scope'] != 'generated_fixture_only':
            raise ValueError('Test bridge cannot admit an existing-data source')
        self.source=source
    def binding(self):return dict(scope=R.SCOPE,generated_fixture_source=self.source.binding())
    def manifest(self):return self.source.manifest()
    def read(self,ordinal):return self.source.read(ordinal)


class SourceTests(unittest.TestCase):
    def test_two_pass_original_precision_direct_known_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with f.source() as source:
                with self.assertRaisesRegex(ValueError,'Fingerprint'):source.read(0)
                fp=source.fingerprint(); entries=list(source.manifest());self.assertEqual([x.image_uid for x in entries],['uid-0','uid-3','uid-2','uid-1'])
                decoder=source.load_decoder('token');records=[]
                for ordinal in range(4):
                    rec=source.read(ordinal);records.append(rec)
                    self.assertEqual(rec.target.dtype,np.int8);self.assertEqual(rec.scale.dtype,np.float16)
                    self.assertEqual(rec.indices.dtype,np.uint16);self.assertEqual(rec.values.dtype,np.float16)
                    x=K.region_target(rec.target,rec.scale)[0]; y,_=decoder.decode(rec.indptr,rec.indices,rec.values,binding=decoder.binding)
                    ex,ey=f.expected(ordinal);np.testing.assert_array_equal(x,ex)
                    np.testing.assert_allclose(y,ey,atol=1e-7,rtol=1e-6)
                self.assertEqual(source.costs()['counters']['fingerprint_images'],4)
                self.assertEqual(source.costs()['counters']['compute_images'],4)
                self.assertEqual(fp['manifest_sha256'],R.manifest_digest(entries))
                # Both invalid evidence bits 1 and 2 are nonetheless present targets.
                self.assertTrue(records[0].present[1:3].all());self.assertTrue(np.all(records[0].target[2]==0))
                self.assertEqual(records[0].indptr[2],records[0].indptr[1])
                x=K.region_target(records[0].target,records[0].scale)[0]
                _,zero=decoder.decode(records[0].indptr,records[0].indices,records[0].values,binding=decoder.binding)
                _,counts=K.image_dispositions(retained=records[0].retained,input_present=records[0].present,target=x,zero_code=zero,binding=decoder.binding)
                self.assertEqual(counts['retained_zero_target'],1);self.assertEqual(counts['eligible_zero_code'],1)
                self.assertEqual(counts['missing_input'],0)
                self.assertEqual(int(np.diff(records[0].indptr)[4]),257)
                self.assertFalse(records[2].present.any());self.assertEqual(len(records[2].values),0)
                # Compact/canonical indices must not choose the actual target row.
                np.testing.assert_array_equal(records[1].target,f.q[3,f.contract['images'][1]['cells']])
                self.assertFalse(np.array_equal(records[1].target,records[0].target))
                # Negative-zero coefficient bits survive the source adapter.
                j=records[0].indptr[3];self.assertEqual(int(records[0].values[j:j+1].view(np.uint16)[0]),32768)

    def test_complete_image_weighted_fp64_reconciliation(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder,complete_images=True)
            with f.source() as source:
                source.fingerprint();ds={n:source.load_decoder(n) for n in source.accounts}
                actual={n:K.WeightedMoments(f.D) for n in ds};xx={n:[] for n in ds};yy={n:[] for n in ds};ww={n:[] for n in ds}
                for i in range(4):
                    rec=source.read(i);x=K.region_target(rec.target,rec.scale)[0]
                    y,zero=ds['token'].decode(rec.indptr,rec.indices,rec.values,binding=ds['token'].binding)
                    ex,ey=f.expected(i)
                    for name in ds:
                        eligible,counts=K.image_dispositions(retained=rec.retained,input_present=rec.present,target=x,zero_code=zero,binding=ds[name].binding)
                        self.assertEqual(counts['total_slots'],64)
                        actual[name].merge(K.WeightedMoments.from_rows(x[eligible],y[eligible],rec.weights[name][eligible]))
                        xx[name].append(ex[eligible].astype(np.float64));yy[name].append(ey[eligible].astype(np.float64));ww[name].append(rec.weights[name][eligible])
                for name in ds:
                    x=np.concatenate(xx[name]);y=np.concatenate(yy[name]);w=np.concatenate(ww[name]);e=x-y
                    self.assertAlmostEqual(actual[name].weight,float(w.sum()))
                    for key,a in [('x',x),('y',y),('e',e)]:
                        mu=np.average(a,axis=0,weights=w)
                        np.testing.assert_allclose(getattr(actual[name],'mean_'+key),mu,rtol=2e-6,atol=2e-7)
                        np.testing.assert_allclose(getattr(actual[name],'m2_'+key),np.sum(w[:,None]*(a-mu)**2,axis=0),rtol=2e-6,atol=2e-7)

    def test_exact_approved_ranges_and_no_other_family_open(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            for wrong in (-1,4,1.25,True):
                with f.source() as source:
                    source.fingerprint();before=len(source.costs()['logical_range_events'])
                    with self.assertRaises(ValueError):source.read(wrong)
                    self.assertEqual(len(source.costs()['logical_range_events']),before)
            with f.source() as source:
                source.fingerprint();source.read(0);events=source.costs()['logical_range_events']
                for e in events:
                    self.assertNotIn('scene',e['file'])
                    if e['kind']=='numerical_dense_cell':
                        r=f.contract['images'][e['ordinal']];self.assertIn(e['cells'][0],r['cells']);self.assertEqual(e['local_row'],r['row_index_in_file'])
                    if e['kind']=='numerical_csr':
                        r=f.contract['images'][e['ordinal']];cell=e['cells'][0]
                        self.assertIn(cell,r['cells']);lo,hi=f.ptr[64*r['global_index']+cell:64*r['global_index']+cell+2]
                        self.assertEqual((e['offset'],e['bytes']),(2*int(lo),2*int(hi-lo)))
                        self.assertLessEqual(e['offset']+e['bytes'],2*len(f.ids))
                self.assertFalse(any(e.get('ordinal')==2 and e['kind'].startswith('numerical') for e in events))

    def test_admission_denied_before_any_source_open(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);a=approve(f.contract,f.limits);a['approved']=False
            with patch.object(S,'_Pinned',side_effect=AssertionError('must not open')):
                with self.assertRaisesRegex(ValueError,'admission'):f.source(admission=a)
            a=approve(f.contract,f.limits);a['parameter_access']['all_atoms']=False
            with patch.object(S,'_Pinned',side_effect=AssertionError('must not open')):
                with self.assertRaisesRegex(ValueError,'parameter'):f.source(admission=a)

    def test_changed_admission_code_contract_or_budget_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            for key,value in [('runtime_binding',{}),('code_binding',{}),('contract_sha256','0'*64),('limits',{}),('byte_traversal','')]:
                a=approve(f.contract,f.limits);a[key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):f.source(admission=a)

    def test_explicit_population_support_weight_and_purposes_required(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            for key in ['population_contract','support_policy','availability_policy','cell_population']:
                c=copy.deepcopy(f.contract);c.pop(key)
                with self.subTest(key=key),self.assertRaises(ValueError):f.source(c)
            for change in ['weight','purpose','bits']:
                c=copy.deepcopy(f.contract)
                if change=='weight':c['images'][0]['weights'].pop('mass')
                elif change=='purpose':c['images'][0]['purpose_decisions']['language']['decision']='not_member_no_access_grant'
                else:c['images'][0]['retained_bits'] |= 1<<7
                with self.subTest(change=change),self.assertRaises(ValueError):f.source(c)

    def test_nonintegral_bool_overflow_and_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            for field,value in [('global_index',.25),('global_index',True),('row_index_in_file',1<<64),('compact_array_row',1.5),('expected_primary_bits',1<<64),('cells',[0,1.25]),('cells',[0,True]),('cells',[0,0]),('cells',[64])]:
                c=copy.deepcopy(f.contract);c['images'][0][field]=value
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):f.source(c)
            c=copy.deepcopy(f.contract);c['images'][1]['global_index']=0
            with self.assertRaisesRegex(ValueError,'Duplicate'):f.source(c)

    def test_incomplete_or_invalid_missing_ledger_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            for update in [dict(n_missing=10001,missing_rows=[0]),dict(n_missing=1,missing_rows=[.25]),dict(n_missing=2,missing_rows=[0,0]),dict(n_missing=1,missing_rows=[True])]:
                p=f.paths['missing1'];original=p.read_text();v=json.loads(original);v.update(update);p.write_text(json.dumps(v));f.repin()
                with self.subTest(update=update),self.assertRaisesRegex(ValueError,'missing-row'):f.source()
                p.write_text(original);f.repin()

    def test_dense_identity_checked_before_numerical_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);p=f.paths['dense0'];data=torch.load(p,weights_only=True);data['sample_keys'][0]='wrong';torch.save(data,p);f.repin()
            with f.source() as source:
                with self.assertRaisesRegex(ValueError,'Dense identity'):source.fingerprint()
                self.assertFalse(any(x['kind'].startswith('numerical') for x in source._events))

    def test_changed_dense_dtype_and_source_namespace_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);p=f.paths['dense0'];data=torch.load(p,weights_only=True);data['q']=data['q'].float();torch.save(data,p);f.repin()
            with f.source() as source:
                with self.assertRaisesRegex(ValueError,'dtype'):source.fingerprint()
            c=copy.deepcopy(f.contract);c['images'][0]['identity_namespace']='biel_bundle_local'
            with self.assertRaisesRegex(ValueError,'namespace'):f.source(c)

    def test_original_npy_dtype_and_combined_torch_metadata_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);np.save(f.paths['indptr'],f.ptr.astype(np.float64)+.25);f.repin()
            with self.assertRaisesRegex(ValueError,'dtype'):f.source()
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with zipfile.ZipFile(f.paths['dense0']) as z:
                members=[(name,z.read(name)) for name in z.namelist()]
            with zipfile.ZipFile(f.paths['dense0'],'w',compression=zipfile.ZIP_STORED) as z:
                for name,body in members:z.writestr(name,b'x'*(1<<20) if name.endswith('/.format_version') else body)
            f.repin()
            with f.source() as source:
                with patch('torch.load',side_effect=AssertionError('metadata cap must reject before load')):
                    with self.assertRaisesRegex(ValueError,'metadata'):source.fingerprint()

    def test_pointer_duplicate_atom_negative_nonfinite_and_bounds_refused(self):
        for kind in ['negative_pointer','over_end','duplicate_atom','out_of_dictionary','nan_value','negative_value']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as folder:
                f=Fixture(folder)
                if kind in ('negative_pointer','over_end'):
                    ptr=f.ptr.copy();ptr[0]=-1 if kind=='negative_pointer' else len(f.ids)+1;np.save(f.paths['indptr'],ptr)
                elif kind in ('duplicate_atom','out_of_dictionary'):
                    ids=f.ids.copy();ids[1]=ids[0] if kind=='duplicate_atom' else 65535;f.paths['indices'].write_bytes(ids.tobytes()+b'PAD!PAD!')
                else:
                    values=f.values.copy();values[0]=np.nan if kind=='nan_value' else -.5;f.paths['values'].write_bytes(values.view(np.uint16).tobytes()+b'PAD!PAD!')
                f.repin()
                with self.assertRaises(ValueError):
                    with f.source() as source:source.fingerprint()

    def test_csr_global_and_part_boundaries_reject_before_dense_read(self):
        for token, delta in ((0,1),(128,-1),(256,-1)):
            for selection in ('full', 'unselected_boundary', 'missing_only'):
                with self.subTest(token=token, selection=selection), tempfile.TemporaryDirectory() as folder:
                    f=Fixture(folder,complete_images=True)
                    if selection != 'full':
                        f.contract['cell_population']='approved_original_cells'
                        for row in f.contract['images']:
                            row['cells']=[4];row['retained_bits']=1<<4
                            row['weights']={key:[1.] for key in row['weights']}
                    if selection == 'missing_only':
                        row=f.contract['images'][2];row['ordinal']=0
                        f.contract['images']=[row]
                    ptr=f.ptr.copy();ptr[token]+=delta;np.save(f.paths['indptr'],ptr);f.repin()
                    if selection == 'missing_only':
                        for key in ('dense0', 'missing0'):f.contract['files'].pop(key)
                    with patch.object(S.RegionalSource, '_dense_shard', side_effect=AssertionError('no dense read')):
                        with self.assertRaisesRegex(ValueError,'CSR boundary'):
                            f.source()

    def test_csr_boundary_reads_are_deduplicated_and_charged(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with f.source() as source:
                events=[e for e in source.costs()['logical_range_events'] if e['kind']=='metadata_csr_boundary']
                self.assertEqual(len(events),3)
                self.assertEqual(sum(e['bytes'] for e in events),24)
                offset=source._npys['indptr'][0]
                self.assertEqual([e['offset'] for e in events],[offset+8*t for t in (0,128,256)])
                self.assertTrue(all(e['ordinal'] is None and e['cells'] is None for e in events))

    def test_file_mutation_replacement_and_mount_drift_refused(self):
        for kind in ['mutation','replacement','mount']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as folder:
                f=Fixture(folder)
                with f.source() as source:
                    source.fingerprint()
                    if kind=='mutation':
                        with f.paths['values'].open('r+b') as out:out.write(b'xx')
                        with self.assertRaisesRegex(ValueError,'changed'):source.read(0)
                    elif kind=='replacement':
                        p=f.paths['values'];raw=p.read_bytes();p.rename(p.with_suffix('.old'));p.write_bytes(raw)
                        with self.assertRaisesRegex(ValueError,'changed'):source.read(0)
                    else:
                        with patch.object(R,'_surface',return_value={}):
                            with self.assertRaisesRegex(ValueError,'mount'):source.read(0)

    def test_contract_and_public_binding_mutation_cannot_change_source(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);c=copy.deepcopy(f.contract);a=approve(c,f.limits)
            with f.source(c,admission=a) as source:
                source.fingerprint();expected=source.binding();c['images'][0]['global_index']=3;a['approved']=False
                public=source.binding();public['code_binding'].clear();source.accounts.clear()
                self.assertEqual(source.binding(),expected);self.assertEqual(source.read(0).image_uid,'uid-0')

    def test_fingerprint_restore_tampering_and_source_change_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with f.source() as source:receipt=source.fingerprint()
            with f.source() as resumed:
                resumed.restore_fingerprints(receipt);self.assertEqual(resumed.costs()['counters']['fingerprint_images'],0)
                self.assertEqual(resumed.read(1).image_uid,'uid-3')
            for what in ['source','entry','digest']:
                with f.source() as resumed:
                    bad=copy.deepcopy(receipt)
                    if what=='source':bad['source']['contract_sha256']='0'*64
                    elif what=='entry':bad['entries'][0]['slots']=64
                    else:bad['manifest_sha256']='0'*64
                    with self.subTest(what=what),self.assertRaises(ValueError):resumed.restore_fingerprints(bad)
            # A forged input digest cannot pass the second original read, even with a matching manifest digest.
            bad=copy.deepcopy(receipt);bad['entries'][0]['input_sha256']='0'*64
            es=[R.ManifestEntry(x['ordinal'],x['image_uid'],x['slots'],tuple(tuple(y) for y in x['keys']),x['input_sha256']) for x in bad['entries']]
            bad['manifest_sha256']=R.manifest_digest(es)
            with f.source() as resumed:
                resumed.restore_fingerprints(bad)
                with self.assertRaisesRegex(ValueError,'between passes'):resumed.read(0)

    def test_memory_hash_header_range_logical_output_and_duration_guards(self):
        for name,value in [('max_hash_bytes',1),('max_header_bytes',16),('max_range_bytes',9),('max_logical_bytes',32),('max_output_bytes',100),('max_rss_bytes',1),('max_seconds',1e-12),('max_nnz_per_cell',256)]:
            with self.subTest(limit=name),tempfile.TemporaryDirectory() as folder:
                f=Fixture(folder);lim=replace(f.limits,**{name:value})
                with self.assertRaises(ValueError):
                    with f.source(lim=lim) as source:source.fingerprint()

    def test_parameter_type_shape_admission_and_immutable_kernel_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            with f.source() as source:
                d=source.load_decoder('mass');np.testing.assert_array_equal(d.weights,f.W);np.testing.assert_array_equal(d.bias,f.bias)
                self.assertIs(d,source.load_decoder('mass'))
                with self.assertRaisesRegex(ValueError,'Unapproved'):source.load_decoder('other')
            torch.save(dict(W_dec=torch.from_numpy(f.W.astype(np.float16)),b_dec=torch.from_numpy(f.bias)),f.paths['parameters']);f.repin()
            with f.source() as source:
                with self.assertRaisesRegex(ValueError,'dtype'):source.load_decoder('mass')

    def test_generated_runner_resume_with_repeated_capture_and_no_new_fingerprint_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            out=Path(folder)/'account'
            rl=R.Limits(8,64,64*300,2<<20,1,8,32,16<<20,1<<20,3<<30,60.,1<<20)
            with f.source() as source:
                fp=source.fingerprint(); accounts=tuple(source.accounts.items());bridge=GeneratedRunnerBridge(source)
                rc=R.RunnerContract(R.SCOPE,accounts,tuple(f.contract['key_names']),K.fingerprint(bridge.binding()),
                                    R.manifest_digest(source.manifest()),4)
                decoders={n:source.load_decoder(n) for n in source.accounts}
                with R.ReconstructionRunner(out,rc,rl,bridge,decoders) as runner:
                    runner.run(stop_after_partitions=1)
                self.assertEqual(source.costs()['counters']['compute_images'],1)
            with f.source() as source:
                source.restore_fingerprints(fp);bridge=GeneratedRunnerBridge(source)
                decoders={n:source.load_decoder(n) for n in source.accounts}
                with R.ReconstructionRunner(out,rc,rl,bridge,decoders) as runner:
                    runner.run();groups={(key,val):moment for key,val,moment in runner.groups('token')}
                    shared=groups[('capture','shared')]
                    # Shared capture occurs at ordinals 0 and 1, in different transactions.
                    xx=[];yy=[]
                    for ordinal in (0,1):
                        x,y=f.expected(ordinal);r=f.contract['images'][ordinal]
                        selected=np.array([bool(r['retained_bits'] & (1<<i)) for i in r['cells']])
                        xx.append(x[selected]);yy.append(y[selected])
                    x=np.concatenate(xx).astype(np.float64);y=np.concatenate(yy).astype(np.float64)
                    self.assertEqual(shared.n,len(x))
                    np.testing.assert_allclose(shared.mean_x,np.mean(x,axis=0),rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(shared.mean_y,np.mean(y,axis=0),rtol=1e-6,atol=1e-7)
                self.assertEqual(source.costs()['counters']['fingerprint_images'],0)
                self.assertEqual(source.costs()['counters']['compute_images'],3)

    def test_prior_integrity_is_explicit_not_fresh_hash_claim(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);c=copy.deepcopy(f.contract)
            c['files']['indices'].update(verification='prior_verified_unchanged_identity',prior_certificate_sha256='a'*64)
            with self.assertRaisesRegex(ValueError,'certificate'):f.source(c)
            a=approve(c,f.limits);a['reviewed_prior_certificates']=['a'*64]
            with f.source(c,admission=a) as source:
                source.fingerprint();self.assertEqual(source.costs()['counters']['hash_bytes'],sum(x['identity']['bytes'] for k,x in c['files'].items() if k!='indices'))


if __name__=='__main__':unittest.main()
