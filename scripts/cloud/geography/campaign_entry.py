#!/usr/bin/env python3
"""Start the existing formal campaign with checked readers and cloud head routing."""
import datetime as dt
import json
import os
from pathlib import Path
import sys
R=Path('/home/jubooz/landscape_signatures')
sys.path[:0]=[str(R/'graph_pipeline'),str(R/'scripts/one_off')]
CONFIG=R/'v2_data/mlaxes_h200_20261005/adaptive/cloud_config.json'

def main(args):
    c=json.loads(CONFIG.read_text())
    assert c['approved'] is True
    for p in c['screen_complete_receipts']:
        receipt=json.loads(Path(p).read_text())
        assert receipt.get('verified') and receipt.get('package')==c['package'],'Screen verification receipt differs'
    from explanatory_axes.multilevel.store import sha
    for path,want in c['local_code'].items():
        assert sha(path)==want,f'Cloud integration code changed since approval: {path}'
    remaining=dt.datetime.fromisoformat(c['deadline_utc']).timestamp()-dt.datetime.now(dt.timezone.utc).timestamp()
    assert remaining>0,'Shared geography budget deadline reached'
    resources=R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/geographic_production/resources.json'
    used=float(json.loads(resources.read_text()).get('seconds',0)) if resources.exists() else 0
    os.environ['MLAXES_GEO_HOURS']=str((used+remaining)/3600)
    os.environ['MLAXES_GEO_CLOUD_CONFIG']=str(CONFIG)
    from explanatory_axes.multilevel import resources as RS
    original=RS.Session.check
    def bounded(self,*a,**kw):
        from explanatory_axes.multilevel.geo_cloud import deadline
        deadline(c)
        return original(self,*a,**kw)
    RS.Session.check=bounded
    import mlaxes_stage_runner_20261003 as runner
    return runner.main(args)

if __name__=='__main__':sys.exit(main(sys.argv[1:]))
