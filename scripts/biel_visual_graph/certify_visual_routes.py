"""g2 route certification on real data (CPU, in-process; no card, no live service, the engineering job store is only copied).

The full engine is loaded, the three visual routes are registered on the service's own app object (api.py is not edited) and called through
its accessors with a scratch job store holding a copy of one completed upload plus its teacher-order attention (certify_attention.py):
upload visualization (capture used, key checked, cache), archived visualizations (parts only), and match fields for an upload search and an
image search (pairs reproduce the arrangement plan of match_evidence, ranking score reproduced).
  certify_visual_routes.py --out EVIDENCE.json --fixtures DIR --job JOB_ID --attention NPZ OID ..."""
import argparse, hashlib, json, secrets, shutil, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane')]
import numpy as np
import api as AP, api_visual as AV, engine as EN, jobs as JB
import attention_fields as AF


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--fixtures', required=True); ap.add_argument('--job', required=True); ap.add_argument('--attention', required=True); ap.add_argument('oids', nargs='+'); a = ap.parse_args()
    from fastapi.testclient import TestClient
    t0 = time.time(); e = EN.Engine(); load_s = time.time() - t0; fx = Path(a.fixtures); fx.mkdir(parents=True, exist_ok=True)
    src = EN.BULK / 'service_eng/jobs' / a.job; scratch = EN.BULK / f'g2_route_cert_{secrets.token_hex(4)}'; key = secrets.token_urlsafe(24)
    code = {n: hashlib.sha256((Path(__file__).parent / n).read_bytes()).hexdigest() for n in ('attention_fields.py', 'engine.py', 'api_visual.py', 'visual_schema.py', 'certify_visual_routes.py')}
    out = dict(contract=AF.CONTRACT, code_sha256=code, engine_load_s=round(load_s, 1), job=a.job, checks={}, seconds={}, bytes={})
    try:
        shutil.copytree(src, scratch / 'jobs' / a.job); shutil.copy(a.attention, scratch / 'jobs' / a.job / 'work/attention.npz')
        stp = scratch / 'jobs' / a.job / 'state.json'; st = json.loads(stp.read_text()); st.update(key_sha256=hashlib.sha256(key.encode()).hexdigest(), expires=time.time() + 3600); stp.write_text(json.dumps(st))
        AP.STATE.update(engine=e, error=None, store=JB.JobStore(scratch), manager=None)
        if not any(getattr(r, 'path', '').endswith('/visualization') for r in AP.app.router.routes): AV.register(AP.app, AP.PREFIX, AP.eng, AP.limit, AP.completed_work, AP.owner_of)
        c = TestClient(AP.app); H = {'X-Upload-Key': key}; P = AP.PREFIX; ck = out['checks']
        t = time.time(); r = c.get(f'{P}/uploads/{a.job}/visualization', headers=H); out['seconds']['upload_visualization_first'] = round(time.time() - t, 2); v = r.json()
        t = time.time(); r2 = c.get(f'{P}/uploads/{a.job}/visualization', headers=H); out['seconds']['upload_visualization_cached'] = round(time.time() - t, 3)
        ck['upload'] = dict(status=r.status_code, capture=v['attention']['capture'], attention=v['attention']['status'], consistency=v['attention']['consistency'], cached_identical=r2.content == r.content, cache_control=r.headers.get('cache-control'),
                            wrong_key=c.get(f'{P}/uploads/{a.job}/visualization', headers={'X-Upload-Key': 'x' * 30}).status_code, no_key=c.get(f'{P}/uploads/{a.job}/visualization').status_code)
        out['bytes']['upload_visualization'] = len(r.content); (fx / f'route_visualization_upload_{a.job[:3]}.json').write_text(r.text)
        for oid in a.oids:
            t = time.time(); r = c.get(f'{P}/images/{oid}/visualization'); s1 = time.time() - t; t = time.time(); c.get(f'{P}/images/{oid}/visualization'); s2 = time.time() - t; v = r.json()
            ck[f'image_{oid[:12]}'] = dict(status=r.status_code, capture=v['attention']['capture'], attention=v['attention']['status'], layers_available=v['attention']['layers_available'], nodes={k: len(L['nodes']) for k, L in v['levels'].items()})
            out['seconds'][f'image_{oid[:12]}'] = dict(first=round(s1, 2), cached=round(s2, 3)); out['bytes'][f'image_{oid[:12]}'] = len(r.content); (fx / f'route_visualization_reference_{oid[:12]}.json').write_text(r.text)
        ck['unknown_image'] = c.get(f'{P}/images/{"0" * 64}/visualization').status_code
        for label, body, hdr in (('upload_search', dict(query=dict(upload=a.job)), H), ('image_search', dict(query=dict(image=a.oids[0])), {})):
            t = time.time(); s = c.post(f'{P}/search', json=dict(body, page_size=3), headers=hdr).json(); out['seconds'][label] = round(time.time() - t, 2); sid = s['search_id']
            res = []
            for rank in (1, 2, 3):
                t = time.time(); m = c.get(f'{P}/matches/{sid}/{rank}/fields', headers=hdr); dt = time.time() - t; mj = m.json(); ev = c.get(f'{P}/matches/{sid}/{rank}', headers=hdr).json()
                plan = sorted(ev['evidence']['arrangement_plan'], key=lambda x: -x['contribution_position'])[:len(mj['pairs'])]
                same = [(p['query_node'], p['reference_node']) for p in mj['pairs']] == [(x['query_node'], x['reference_node']) for x in plan]
                res.append(dict(rank=rank, status=m.status_code, pairs=len(mj['pairs']), pairs_follow_the_arrangement_plan=same, reproduces_ranking_score=mj['reproduces_ranking_score'],
                                score_shares_sum=round(sum(p['score_share'] for p in mj['pairs']), 4), seconds=round(dt, 2), bytes=len(m.content)))
                if rank == 1: (fx / f'route_match_fields_{label}.json').write_text(m.text)
            ck[label] = res
            if label == 'upload_search': ck['upload_search_needs_key'] = c.get(f'{P}/matches/{sid}/1/fields').status_code
        ck['unknown_rank'] = c.get(f'{P}/matches/{sid}/999/fields').status_code
        okm = all(x['status'] == 200 and x['pairs_follow_the_arrangement_plan'] and x['reproduces_ranking_score'] for k in ('upload_search', 'image_search') for x in ck[k])
        out['passed'] = bool(ck['upload']['status'] == 200 and ck['upload']['capture'] == 'used' and ck['upload']['cached_identical'] and ck['upload']['wrong_key'] == 404 and ck['upload']['no_key'] == 404
                             and all(ck[f'image_{o[:12]}']['status'] == 200 and ck[f'image_{o[:12]}']['attention'] == 'parts_only' for o in a.oids) and ck['unknown_image'] == 404 and okm
                             and ck['upload_search_needs_key'] == 404 and ck['unknown_rank'] == 404)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out['total_s'] = round(time.time() - t0, 1); Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out['checks'], indent=0)[:3000]); print('passed', out['passed'], out['total_s'], 's')


if __name__ == '__main__': main()
