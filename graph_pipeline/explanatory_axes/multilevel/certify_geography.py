"""Run the bounded CPU/CUDA geographic integration checks under an owned GPU.

Only exact tested source hashes receive a certificate. This is an implementation
gate, not statistical validation or permission to open held-out data.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import torch
from . import config as C
from .certification import CERTIFICATE,sha,load_certifications
from .store import atomic_json,require


def main():
    require(torch.cuda.is_available(),'The geographic driver needs its actual CUDA check')
    root=C.GP.parent;module=Path(__file__).parent;logs=root/'v2_data'/'logs'
    report=logs/'mlaxes_20261002_geography_integration.xml'
    logfile=logs/'mlaxes_20261002_geography_integration.log'
    tests=['test_joint.py','test_joint_driver.py','test_geo_heads.py','test_geo_local.py',
           'test_geographic.py','test_geographic_campaign.py','test_repairs.py',
           'test_geo_route.py','test_geo_cloud.py','test_geo_multi.py','test_geo_large_prior.py']
    paths=[module/'tests'/x for x in tests]
    bound=[module/(x+'.py') for x in ['joint','geographic','geographic_campaign','geo_heads','geo_local',
                                      'model','fit','evaluate','schema','hashing','certify_geography','resources','evidence',
                                      'geo_route','geo_cloud','geo_refinement','geo_large','geo_multi','geo_multi_fit',
                                      'geo_local_full','geo_csr_compact','geo_result_compat','geo_rowkernel_fused','finalize_production']]+paths
    bound += [root/'scripts/cloud/geography/adaptive_worker.py']
    before={str(p):sha(p) for p in bound}
    env=dict(os.environ,PYTHONPATH=str(C.GP))
    with logfile.open('w') as out:
        rc=subprocess.call([sys.executable,'-m','pytest','-q',*map(str,paths),
            '--disable-warnings','--maxfail=1',f'--junitxml={report}'],cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
    require(rc==0,f'Geographic integration check failed; see {logfile}')
    require(before=={str(p):sha(p) for p in bound},'Source changed during certification')
    cases=list(ET.parse(report).getroot().iter('testcase'))
    require(any('cuda' in x.attrib.get('name','') and x.find('skipped') is None for x in cases),
            'No actual CUDA case completed')
    require(not any(x.find('failure') is not None or x.find('error') is not None for x in cases),'Failed test receipt')
    before.update({str(report):sha(report),str(logfile):sha(logfile)})
    certificate=json.loads(CERTIFICATE.read_text()) if CERTIFICATE.exists() else dict(items={})
    for item in ('shrinkage_vs_geographic_weight','local_geographic_representation'):
        certificate['items'][item]=dict(status='passed',files=before,
            checks=dict(cpu_passed=True,cuda_passed=True),amendment_sha256=C.amendment_sha256(),
            scope='objective, operator, localization, resume, actual CPU/CUDA driver; scientific comparisons still required')
    atomic_json(CERTIFICATE,certificate)
    print('Loaded geographic implementation gates:',load_certifications(),flush=True)


if __name__=='__main__':main()
