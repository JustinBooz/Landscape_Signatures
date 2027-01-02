import tempfile
import unittest
import json
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import mpmath as mp
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from .test_bodily_sheared_inverse import _fixture,_buffers
from .bodily_mixed_shear import ShearedStructuredMixed
from .bodily_sheared_inverse import FixedShearedInverse
from .bodily_interval_refinement import refine_columns


class IntervalRefinementTests(unittest.TestCase):
    def test_actual_resident_hook_accepts_saved_column_rhs(self):
        old,_,_,M,S,R=_fixture(False)
        base=SimpleNamespace(n=old.n,M=sp.csr_matrix(M),S=sp.csr_matrix(S),
            R=sp.csr_matrix(R),coords=old.coords,stiffness=old.stiffness,
            lam=old.lam,kappa=old.kappa,g=old.g)
        shear=ShearedStructuredMixed(base);d=sp.diags(shear.equilibration)
        lu=splu((d@shear.K@d).tocsc())
        class Factor:
            shape=lu.shape
            iparm=np.zeros(64,dtype=np.int64)
            phase_info={22:{'fixture':True}}
            def solve(self,rhs):return lu.solve(rhs)
        factor=Factor();factor.iparm[9]=13
        inverse=FixedShearedInverse(shear,factor)
        b=np.linspace(.1,.6,base.n)
        u,w,r,fr=_buffers(base.n,1)
        inverse.solve_working(base.coords.transpose(b)[:,None],u,w,r,fr)
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);reg=dict(action='refine_existing_H0_fixed_two_outer',
                kappa=base.kappa,lambda_=base.lam,outer_corrections=2,threads=1,
                parent_registration_sha256='a'*64)
            reg['lambda']=reg.pop('lambda_')
            arrays={'input_u':u[:,0],'input_w':w[:,0],'h0_rhs':b[:,None],
                    'roots':np.asarray(base.coords.roots[base.coords.labels],np.int32),
                    'mass_row_upper':M.sum(axis=1)}
            for key,a in arrays.items():
                path=td/(key+'.npy');np.save(path,a)
                reg[key]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            for key,doc in {'input_H0_receipt':{'refactor':{'new_phase22':factor.phase_info[22]}},
                            'numeric_refactor':{'refactor':{'new_phase22':factor.phase_info[22]}}}.items():
                path=td/(key+'.json');path.write_text(json.dumps(doc))
                reg[key]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            # The resident hook imports an entry file without a package name.
            import sys
            directory=Path(__file__).parent
            sys.path.insert(0,str(directory))
            try:
                spec=importlib.util.spec_from_file_location('_resident_fixture',directory/'bodily_interval_refinement.py')
                module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                result=module.run_resident(base=base,shear=shear,factor=factor,inverse=inverse,
                                           registration=reg,output=td/'result')
                # Also exercise the recovered factor's direct-pivot13 route.
                direct=dict(schema='bodily_sheared_numeric_factor/1',
                    registration_sha256=reg['parent_registration_sha256'],
                    n=base.n,kappa=base.kappa,phase22=factor.phase_info[22],
                    iparm={'9':13})
                direct['lambda']=base.lam
                path=td/'numeric_factor.json';path.write_text(json.dumps(direct))
                reg2=dict(reg);reg2.pop('numeric_refactor')
                reg2['numeric_factor']={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                path=td/'direct_H0.json';path.write_text(json.dumps(dict(
                    numeric_factor_sha256=reg2['numeric_factor']['sha256'],
                    registration_sha256=reg['parent_registration_sha256'])))
                reg2['input_H0_receipt']={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                direct_result=module.run_resident(base=base,shear=shear,factor=factor,inverse=inverse,
                    registration=reg2,output=td/'direct_result')
                self.assertEqual(direct_result['numeric_factor_sha256'],reg2['numeric_factor']['sha256'])
            finally:sys.path.pop(0)
            self.assertEqual(result['status'],'pending_independent_accuracy')
            self.assertEqual(np.load(td/'result/h0_u.npy').shape,(base.n,))

    def test_fixed_corrections_match_original_high_precision_system(self):
        old,_,_,M,S,R=_fixture(True)
        base=SimpleNamespace(n=old.n,M=sp.csr_matrix(M),S=sp.csr_matrix(S),
            R=sp.csr_matrix(R),coords=old.coords,stiffness=old.stiffness,
            lam=old.lam,kappa=old.kappa,g=old.g)
        shear=ShearedStructuredMixed(base);d=sp.diags(shear.equilibration)
        lu=splu((d@shear.K@d).tocsc())
        class InexactFactor:
            shape=lu.shape
            def solve(self,rhs):return .99*lu.solve(rhs)
        inverse=FixedShearedInverse(shear,InexactFactor())
        b=np.random.default_rng(39).normal(size=(base.n,2))
        work=np.column_stack([base.coords.transpose(b[:,j]) for j in range(2)])
        u,w,r,fr=_buffers(base.n,2)
        inverse.solve_working(work,u,w,r,fr,passes=2)
        before=(shear.T@u).copy()
        # Break the auxiliary constraint deliberately: a sign error in the
        # lower correction must be visible, not hidden by a scaled exact pair.
        w+=np.random.default_rng(41).normal(size=w.shape)*1e-3
        roots=np.asarray(base.coords.roots[base.coords.labels],np.int32)
        u_reused=u.copy();w_reused=w.copy()
        with tempfile.TemporaryDirectory() as td:
            receipt=refine_columns(inverse,work,u,w,roots,np.sum(M,axis=1),directory=td,threads=1)
            reused=refine_columns(inverse,work,u_reused,w_reused,roots,np.sum(M,axis=1),
                directory=td,threads=1,residual_scratch=r,factor_rhs_scratch=fr)
            np.testing.assert_array_equal(u_reused,u)
            np.testing.assert_array_equal(w_reused,w)
            self.assertTrue(reused['caller_residual_scratch'])
            self.assertTrue(reused['caller_factor_rhs_scratch'])
            with self.assertRaisesRegex(ValueError,'must not alias'):
                refine_columns(inverse,work,u_reused,w_reused,roots,np.sum(M,axis=1),
                    directory=td,threads=1,residual_scratch=fr,factor_rhs_scratch=fr)
        self.assertEqual(receipt['additional_factor_calls'],4)
        self.assertEqual(receipt['lower_correction_sign'],'minus_s2')
        with mp.workdps(100):
            MM=mp.matrix(M.tolist());SS=mp.matrix(S.tolist());RR=mp.matrix(R.tolist())
            B=SS+mp.mpf(base.kappa)**2*MM
            H=RR+mp.mpf(base.lam)*B*mp.inverse(MM)*B
            for j in range(2):
                exact=np.array([float(x) for x in mp.lu_solve(H,mp.matrix(b[:,j].tolist()))])
                after=np.asarray(shear.T@u)[:,j]
                np.testing.assert_allclose(after,exact,rtol=3e-11,atol=1e-9)
                self.assertLess(np.linalg.norm(after-exact),np.linalg.norm(before[:,j]-exact)*1e-5)
                # The actual constraint uses nonroot deviations only.
                deviations=u[:,j].copy();deviations[base.coords.roots]=0
                constraint=base.g*base.stiffness(deviations)-base.M@w[:,j]
                self.assertLess(np.linalg.norm(constraint),1e-9)

    def test_arbitrary_working_load_symmetry_and_additivity(self):
        old,_,_,M,S,R=_fixture(False)
        base=SimpleNamespace(n=old.n,M=sp.csr_matrix(M),S=sp.csr_matrix(S),
            R=sp.csr_matrix(R),coords=old.coords,stiffness=old.stiffness,
            lam=old.lam,kappa=old.kappa,g=old.g)
        shear=ShearedStructuredMixed(base);d=sp.diags(shear.equilibration)
        factor=splu((d@shear.K@d).tocsc());inverse=FixedShearedInverse(shear,factor)
        a,b=np.random.default_rng(98).normal(size=(2,base.n))
        loads=np.column_stack((a,b,a+b));u,w,r,fr=_buffers(base.n,3)
        inverse.solve_working(loads,u,w,r,fr)
        roots=np.asarray(base.coords.roots[base.coords.labels],np.int32)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'root map differs'):
                refine_columns(inverse,loads,u,w,np.arange(base.n,dtype=np.int32),
                    M.sum(axis=1),directory=td,threads=1)
            refine_columns(inverse,loads,u,w,roots,M.sum(axis=1),directory=td,threads=1)
        self.assertLess(abs(a@u[:,1]-b@u[:,0]),1e-12*max(abs(a@u[:,1]),abs(b@u[:,0])))
        np.testing.assert_allclose(u[:,2],u[:,0]+u[:,1],rtol=2e-12,atol=1e-9)
        with mp.workdps(100):
            KK=mp.matrix(shear.K.toarray().tolist())
            for j in range(3):
                exact=np.array([float(x) for x in mp.lu_solve(KK,mp.matrix(np.r_[loads[:,j],np.zeros(base.n)].tolist()))])
                np.testing.assert_allclose(np.r_[u[:,j],w[:,j]],exact,rtol=2e-10,atol=1e-9)


if __name__=='__main__':unittest.main()
