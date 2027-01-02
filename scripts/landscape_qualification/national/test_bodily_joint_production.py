"""Independent tiny full H/Q oracle for the registered production path."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .bodily_joint_production import REQUIRED_BUFFERS,run_with_bound_factor
from .test_bodily_schur_integration_gate import build_fixture


class TinyFit:
    def __init__(self,bh,bq):
        self.bh=bh;self.bq=bq;self.nodes=bh.shape[0]
        self.width=bh.shape[1]+bq.shape[1];self.G=1.
        self.binding_sha256='b'*64
        self.reads=[]
    def fill_rhs_block(self,out,first_column):
        self.reads.append((first_column,out.shape[1]))
        source=np.concatenate((self.bh,self.bq),axis=1)
        out[:]=source[:,first_column:first_column+out.shape[1]]


class ProductionFixture(unittest.TestCase):
    def test_live_factor_joint_fit_against_independent_dense_hessian(self):
        gate,factor,_,_,_=build_fixture()
        try:
            scalar=gate.scalar;cross=gate.cross;resident=cross.resident
            resident.B=cross.obs.B
            mixed=scalar.mixed;metric=cross.q_action.metric
            n=mixed.n;nodes=cross.observed;H=8
            roots=scalar.roots;labels=scalar.labels
            T=np.zeros((n,n))
            for i in range(n):
                root=roots[labels[i]];T[i,root]=1.
                if i!=root:T[i,i]=1.
            S=mixed.S.toarray();R=mixed.R.toarray();k=mixed.kappa
            A2=k**4*np.eye(n)+2*k*k*S+S@S
            AH=R+mixed.lam*A2
            OQ=np.zeros((n*64,n*64));J=np.zeros((n*H,n*64))
            for c in range(64):
                full=np.zeros((n,n));full[np.ix_(nodes,nodes)]=resident.Rc[c]
                OQ+=np.kron(full,cross.obs.B[c].T@cross.obs.B[c])
                J+=np.kron(full,cross.obs.B[c])
            AQphys=OQ+mixed.lam*np.kron(A2,np.eye(64))
            Tq=np.kron(T,np.eye(64));Th=np.kron(T,np.eye(H))
            full=np.block([[Th.T@np.kron(AH,np.eye(H))@Th,Th.T@J@Tq],
                           [Tq.T@J.T@Th,Tq.T@AQphys@Tq]])
            rng=np.random.default_rng(51)
            # A fit RHS has H forcing only on observed nodes. Arbitrary
            # manufactured H states would spuriously force unseen nodes.
            bh=np.zeros((n,H));bh[nodes]=rng.normal(scale=.06,size=(len(nodes),H))
            bq=rng.normal(scale=.06,size=(n,64))
            dense_rhs=np.concatenate((T.T@bh,T.T@bq),axis=1)
            oracle=np.linalg.solve(full,np.r_[dense_rhs[:,:H].ravel(),dense_rhs[:,H:].ravel()])
            fit=TinyFit(bh,bq)
            with tempfile.TemporaryDirectory() as td:
                base=Path(td);out=base/'out';work=base/'work';scratch=base/'scratch'
                for path in (out,work,scratch):path.mkdir()
                shapes={name:(n,64) for name in ('q_a','q_b','q_c','q_physical','q_work')}
                shapes.update({name:(len(nodes),64) for name in ('compact_obs_in','compact_obs_out','compact_cross_q')})
                shapes.update({name:(n,8) for name in ('h_rhs','h_u','h_eval')})
                shapes.update({name:(len(nodes),8) for name in ('compact_h_rhs','compact_h_sol')})
                self.assertEqual(set(shapes),REQUIRED_BUFFERS)
                buffers={name:np.memmap(scratch/(name+'.dat'),dtype='float64',mode='w+',shape=shape)
                         for name,shape in shapes.items()}
                modules=('bodily_joint_production.py','bodily_cell_schur_adapters.py',
                    'bodily_scalar_factor_adapter.py','bodily_compact_schur.py',
                    'bodily_coupled_cg.py','bodily_schur_integration_gate.py',
                    'bodily_structured_q.py','bodily_cell_cuda.py')
                srcdir=Path(__file__).parent
                source={name:hashlib.sha256((srcdir/name).read_bytes()).hexdigest() for name in modules}
                reg=dict(n=n,H=H,Q=64,kappa=k,lambda_h=mixed.lam,
                    lambda_q=mixed.lam,rtol=1e-8,
                    total_maxiter=100,maxiter_this_call=100,h_block_width=8,
                    fit_binding_sha256=fit.binding_sha256,cache_complete_sha256='c'*64,
                    factor_backend=scalar.backend,source_sha256=source,
                    output_root=str(out.resolve()),pcg_workspace=str(work.resolve()),
                    scratch_root=str(scratch.resolve()),max_process_rss_bytes=8<<30,
                    min_host_available_bytes=1,min_scratch_free_bytes=0,
                    min_output_free_bytes=0,max_core_disk_bytes=7*n*64*8,
                    min_core_free_bytes=0,pcg_trigger_available_bytes=1<<30,
                    pcg_floor_available_bytes=1<<20,max_physical_checks=8,
                    rhs_id='fixture-rhs',
                    operator_id='fixture-full-Schur',preconditioner_id='fixture-fixed-mixed',
                    physical_action_id='fixture-original-HQ',seed_pair=[113,271])
                base_kwargs=dict(fit=fit,mixed=mixed,scalar=scalar,
                    resident=resident,observed_nodes=nodes,B=cross.obs.B,metric=metric,
                    original_observation=gate.original,
                    original_chunks_factory=gate.chunks,
                    original_h_action=gate.original_h_action,
                    buffers=buffers,output_root=out,pcg_workspace=work,
                    scratch_root=scratch,
                    rhs_h_reader=lambda lo,hi,target:target.__setitem__(slice(None),bh[nodes,lo:hi]))
                with self.assertRaisesRegex(ValueError,'model dimensions'):
                    run_with_bound_factor(**base_kwargs,registration=dict(reg,lambda_q=2.))
                missing_source=dict(source);missing_source.pop('bodily_structured_q.py')
                with self.assertRaisesRegex(ValueError,'bodily_structured_q.py'):
                    run_with_bound_factor(**base_kwargs,
                        registration=dict(reg,source_sha256=missing_source))
                receipt=run_with_bound_factor(fit=fit,mixed=mixed,scalar=scalar,
                    resident=resident,observed_nodes=nodes,B=cross.obs.B,metric=metric,
                    original_observation=gate.original,
                    original_chunks_factory=gate.chunks,
                    original_h_action=gate.original_h_action,
                    registration=reg,buffers=buffers,output_root=out,pcg_workspace=work,
                    scratch_root=scratch,
                    rhs_h_reader=lambda lo,hi,target:target.__setitem__(slice(None),bh[nodes,lo:hi]))
                self.assertEqual(receipt['status'],'complete_original_physical_qualified',str(receipt))
                self.assertEqual(fit.reads,[(H,64)])
                self.assertLess(receipt['physical']['worst_relative'],1e-8)
                self.assertGreaterEqual(receipt['exact_zero_schur_calls'],1)
                history=json.loads((out/'h_physical_check_history.json').read_text())
                self.assertGreaterEqual(len(history),1)
                self.assertLess(history[-1]['physical']['q_relative'],1e-8)
                q=np.memmap(out/'q_structured.dat',dtype='float64',mode='r',shape=(n,64))
                h=np.load(out/'h_blocks'/'h_0000_0008.npy')
                np.testing.assert_allclose(np.r_[h.ravel(),q.ravel()],oracle,rtol=2e-7,atol=2e-9)

                # A stopped run has a durable Schur RHS. The H8 gate overwrites
                # q_c on resume, so it must reload the bound bytes, never redo
                # a potentially nondeterministic factor/GPU RHS construction.
                out2=base/'out_resume';work2=base/'work_resume';scratch2=base/'scratch_resume'
                for path in (out2,work2,scratch2):path.mkdir()
                buffers2={name:np.memmap(scratch2/(name+'.dat'),dtype='float64',
                    mode='w+',shape=shape) for name,shape in shapes.items()}
                reg2=dict(reg,output_root=str(out2.resolve()),
                    pcg_workspace=str(work2.resolve()),scratch_root=str(scratch2.resolve()))
                kwargs=dict(fit=fit,mixed=mixed,scalar=scalar,resident=resident,
                    observed_nodes=nodes,B=cross.obs.B,metric=metric,
                    original_observation=gate.original,original_chunks_factory=gate.chunks,
                    original_h_action=gate.original_h_action,registration=reg2,
                    buffers=buffers2,output_root=out2,pcg_workspace=work2,
                    scratch_root=scratch2,
                    rhs_h_reader=lambda lo,hi,target:target.__setitem__(slice(None),bh[nodes,lo:hi]))
                stop_count=[0]
                def stop_after_rhs():
                    stop_count[0]+=1
                    return stop_count[0]==2
                first=run_with_bound_factor(**kwargs,stop_requested=stop_after_rhs)
                self.assertEqual(first['status'],'stopped_after_rhs')
                durable=scratch2/'schur_rhs.bin'
                self.assertEqual(durable.stat().st_size,n*64*8)
                durable_hash=hashlib.sha256(durable.read_bytes()).hexdigest()
                with patch('scripts.landscape_qualification.national.bodily_joint_production.CompactSchur.rhs',
                    side_effect=lambda *args: args[1].__setitem__(slice(None),
                        rng.normal(size=args[1].shape))) as rebuild:
                    resumed=run_with_bound_factor(**kwargs)
                    rebuild.assert_not_called()
                self.assertEqual(resumed['status'],'complete_original_physical_qualified')
                self.assertEqual(resumed['schur_rhs_origin'],'verified_durable_reload')
                self.assertEqual(hashlib.sha256(durable.read_bytes()).hexdigest(),durable_hash)
                q_path=out2/'q_structured.dat'
                q_hash=hashlib.sha256(q_path.read_bytes()).hexdigest()
                (out2/'production_receipt.json').unlink()  # crash after Q move, before receipt
                repeated=run_with_bound_factor(**kwargs)
                self.assertEqual(repeated['status'],'complete_original_physical_qualified')
                self.assertEqual(hashlib.sha256(q_path.read_bytes()).hexdigest(),q_hash)
        finally:
            factor.free()


if __name__=='__main__':unittest.main()
