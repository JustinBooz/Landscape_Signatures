"""Tiny real-PARDISO lifecycle for the versioned national sheared driver."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_metric_operator import assemble_p1


HERE=Path(__file__).resolve().parent
DRIVER=HERE/'bodily_sheared_national.py'
PYTHON=Path('/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path,value):
    path.write_text(json.dumps(value,sort_keys=True)+'\n')


class ShearedNationalLifecycleTests(unittest.TestCase):
    def test_disconnected_observed_and_unobserved_full_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix='sheared-driver-fixture-') as temp:
            out=Path(temp)
            M,S=assemble_p1(np.array([0,2]),np.array([1,3]),
                            np.array([.5,1.]),4)
            R=sp.diags([.2,0.,.3,0.],format='csr')
            paths={name:out/(name+'.npz') for name in ('M','S','R')}
            for name,matrix in (('M',M),('S',S),('R',R)):
                sp.save_npz(paths[name],matrix)
            h0=out/'h0.npy';np.save(h0,np.array([[.3],[.1],[-.2],[.4]]))
            row=out/'row_upper.npy'
            np.save(row,np.nextafter(np.asarray(M.sum(axis=1)).ravel(),np.inf))
            coercivity=out/'coercivity_complete.json'
            _json(coercivity,{'schema':'tiny_proved_coercivity/1','alpha':1.,
                'proof':'R diagonal is nonnegative; edge-difference S is PSD; '
                        'M is positive FEM consistent mass on two disjoint positive edges'})
            code=['bodily_sheared_national.py','bodily_mixed_direct.py',
                  'bodily_metric_operator.py','bodily_mixed_shear.py',
                  'bodily_sheared_inverse.py','bodily_pardiso64_nomatch.py',
                  'bodily_pardiso64.py','bodily_pardiso_national_nomatch.py',
                  'bodily_interval_residual.py','bodily_interval_residual.cpp',
                  'bodily_completion_factor_probe.py']
            sources={name:{'path':str(path),'bytes':path.stat().st_size,
                           'mtime_ns':path.stat().st_mtime_ns}
                     for name,path in {**paths,'h0':h0}.items()}
            reg={'schema':'tiny_sheared_driver_registration/1','n':4,
                 'kappa':.01,'lambda':2.,'threads':1,'fixed_passes':2,
                 'max_rss_bytes':2_000_000_000,'min_available_bytes':1_000_000_000,
                 'factor_external_bytes':100_000_000,
                 'sources':sources,'code_sha256':{name:_sha(HERE/name) for name in code},
                 'coercivity_complete':str(coercivity)}
            registration=out/'registration.json';_json(registration,reg)
            env=os.environ.copy()
            env.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1',MKL_THREADING_LAYER='GNU')
            proc=subprocess.Popen([str(PYTHON),str(DRIVER),str(registration)],
                                  cwd=HERE,env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE,text=True)
            try:
                deadline=time.monotonic()+90
                stages=[]
                def await_status(status):
                    while time.monotonic()<deadline:
                        if proc.poll() is not None:
                            stdout,stderr=proc.communicate()
                            self.fail(f'driver exited before {status}: {proc.returncode}\n{stdout}\n{stderr}')
                        receipt=out/'receipt.json'
                        if receipt.exists():
                            current=json.loads(receipt.read_text())
                            stages.append(current['status'])
                            if current['status']=='failed':
                                self.fail(f'driver failed: {current.get("failure")}')
                            if current['status']==status:return current
                        time.sleep(.1)
                    self.fail(f'timed out waiting for {status}; stages={stages[-10:]}')
                phase=await_status('phase11_ready')
                token=json.loads((out/'required_numeric_admission.json').read_text())
                self.assertEqual(token['phase11_sha256'],_sha(out/'phase11.json'))
                self.assertEqual(token['registration_sha256'],_sha(registration))
                _json(out/'admit_numeric.json',token)
                await_status('H0_solved_pending_certificate')
                witness={'stored_M_S_R_finite':'tiny finite exact source arrays',
                         'mass_nonnegative_symmetric':'two positive FEM edge masses',
                         'mass_row_upper':'nextafter-up exact row sums',
                         'stiffness_psd':'two physical nonnegative edge differences'}
                _json(out/'admit_interval.json',{
                    'coercivity_sha256':_sha(coercivity),
                    'mass_row_upper_path':str(row),'coefficient_witness':witness})
                checked=await_status('H0_intervals_ready_factor_resident')
                self.assertGreater(checked['approximate_H_energy_squared_lower'],0)
                self.assertEqual(checked['solve']['factor_calls'],2)
                for name in ('h0_u','h0_w','root_of_node','r1','r1_error','r2','r2_error'):
                    self.assertEqual(np.load(out/(name+'.npy')).shape,(4,))
                _json(out/'release_factor.json',{'registration_sha256':_sha(registration)})
                stdout,stderr=proc.communicate(timeout=20)
                self.assertEqual(proc.returncode,0,f'{stdout}\n{stderr}')
                final=json.loads((out/'receipt.json').read_text())
                self.assertEqual(final['status'],'factor_released')
                self.assertEqual(final['fixed_passes'],2)
            finally:
                if proc.poll() is None:
                    (out/'STOP').write_text('stop tiny fixture\n')
                    proc.terminate()
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=='__main__':unittest.main()
