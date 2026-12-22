"""Owned-card preflight for the newly connected frozen-instrument stages."""
import json,os,subprocess,sys,time
from pathlib import Path
import xml.etree.ElementTree as ET
import torch
from . import config as C
from .store import atomic_json,sha,require,STAGE_MODULES,BASE_MODULES,MODULE_DIR

CERT=C.LOGS/'mlaxes_20261002_release_preflight.json'


def verify():
    require(CERT.exists(),'No release preflight certificate')
    record=json.loads(CERT.read_text())
    require(record['passed'] and all(Path(p).exists() and sha(p)==value for p,value in record['files'].items()),
            'Release implementation changed or preflight evidence is missing; rerun the owned-card preflight')
    return record


def main():
    if '--verify' in sys.argv:
        verify();return
    require(torch.cuda.is_available(),'Release preflight requires its actual owned GPU')
    stages=['production_fit','calibrate','final_test','freeze','corpus_score','place_estimates','local_extensions','characterize','report']
    modules=set(BASE_MODULES+['store','cli','certify_release'])
    for stage in stages:modules.update(STAGE_MODULES[stage])
    tests=[MODULE_DIR/'tests'/name for name in ['test_selection_production.py','test_repairs.py','test_release.py','test_local_release.py','test_naming_release.py','test_place_support.py','test_geo_cloud.py']]
    paths=[MODULE_DIR/f'{name}.py' for name in modules]+tests
    before={str(p):sha(p) for p in paths}
    report=C.LOGS/'mlaxes_20261002_release_preflight.xml';log=C.LOGS/'mlaxes_20261002_release_preflight.log'
    with log.open('w') as out:
        rc=subprocess.call([sys.executable,'-m','pytest','-q',*map(str,tests),'--disable-warnings','--maxfail=1',f'--junitxml={report}'],
                           cwd=C.REPO,env=dict(os.environ,PYTHONPATH=str(C.GP)),stdout=out,stderr=subprocess.STDOUT)
    require(rc==0,f'Release preflight failed: {log}')
    cases=list(ET.parse(report).getroot().iter('testcase'))
    require(any('cuda' in r.attrib.get('name','') and r.find('skipped') is None for r in cases),'No actual CUDA release check completed')
    require(before=={str(p):sha(p) for p in paths},'Implementation changed during preflight')
    before.update({str(report):sha(report),str(log):sha(log)})
    atomic_json(CERT,dict(passed=True,time=time.time(),files=before,stages=stages,
        scope='small implementation checks; not scientific confirmation or whole-corpus certification'))
    print('Release preflight verified on',torch.cuda.get_device_name(),flush=True)


if __name__=='__main__':main()
