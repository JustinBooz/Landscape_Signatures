"""Seal tested claim statuses and select only predeclared whole-model fallbacks."""
import json,time
from .release_utils import bundle
from .store import atomic_json,sha

def run(store,args):
    begun=time.time();store.verify('final_test');final=bundle(store)
    tests=json.loads((store.out/'confirmation'/'confirmation.json').read_text())
    primary=final['primary']
    for c in tests['claims']:
        if c['candidate']==primary and not c['confirmed']:primary=c['fallback']
    geo=[c for c in tests['claims'] if c['metric']=='g' and c['confirmed']]
    # A geographic improvement cannot silently reinstate configuration whose
    # own predeclared confirmation failed or was incomplete.
    if geo and primary==final['primary']:primary=geo[0]['candidate']
    out=dict(primary=primary,predeclared_primary=final['primary'],exploratory=final['exploratory'],
        claims=tests['claims'],coordinates_sha256=store.read_receipt('production_fit')['extra']['claims_freeze_sha256'],
        calibration_sha256=sha(store.out/'calibration'/'calibration.json'),
        confirmation_sha256=sha(store.out/'confirmation'/'confirmation.json'),
        status='capture-track tested instrument; unresolved claims and separate spatial/source tests remain explicit',
        geographic_transfer=tests['geographic_challenge'],source_transfer=tests['source_transfer'])
    directory=store.out/'release';directory.mkdir(exist_ok=True);p=directory/'freeze.json';atomic_json(p,out)
    store.write_receipt('freeze',[p],started=begun,counts=dict(claims=len(out['claims'])));return out
