"""Service certification against a RUNNING engineering instance (user unit bvg-api-eng on 127.0.0.1:8786) and the frontend fixtures.

Real uploads (national photographs outside the 15 km frame, an archived reference re-uploaded, a mask-excluded Biel photograph), fixture
cases (success, sparse, missing metadata, unsupported, empty match, outside frame, interrupted job, expired upload, cancelled upload, bad /
oversize / animated input, wrong key), access isolation, restart recovery, card-lock respect (the shared lock held by this script),
concurrent uploads and concurrent searches (cross-request contamination), and cold / warm latency p50 / p95 of every route.

  certify_api.py --fixtures DIR   -> <workflow>/evidence/api_certification.json, DIR/*.json"""
import argparse, fcntl, hashlib, io, json, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from client import call, P

BASE = 'http://127.0.0.1:8786'; WF = Path('/home/jubooz/landscape_signatures/v2_data/biel_visual_graph_tool_20261022'); BULK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022')
INP = BULK / 'cert_inputs'; UNIT = 'bvg-api-eng'; LOCK_4090 = Path('/home/jubooz/landscape_signatures/v2_data/.biel_field_gpu_GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310.lock')
REC = dict(steps=[], fixtures={}, latency={}, checks={})


def fx(name, obj, status, note):
    REC['fixtures'][name] = dict(status=status, note=note); (FIX / f'{name}.json').write_text(json.dumps(dict(http_status=status, note=note, body=obj), indent=1))


def wait_ready(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st, h, _ = call(BASE, f'{P}/health')
            if st == 200 and h.get('status') == 'ok': return round(time.time() - t0, 1)
            if h.get('status') == 'error': raise SystemExit(f'service error: {h}')
        except Exception: pass
        time.sleep(2)
    raise SystemExit('service not ready')


def upload(path, ctype='image/jpeg', poll=True, timeout=900):
    data = Path(path).read_bytes() if isinstance(path, (str, Path)) else path
    t0 = time.time(); st, up, _ = call(BASE, f'{P}/uploads', 'POST', raw=data, ctype=ctype)
    if st != 202 or not poll: return st, up, None, None
    h = {'X-Upload-Key': up['upload_key']}
    while time.time() - t0 < timeout:
        _, job, _ = call(BASE, f'{P}/jobs/{up["job_id"]}', headers=h)
        if job.get('status') in ('complete', 'unsupported', 'failed', 'cancelled', 'expired'): break
        time.sleep(0.5)
    return st, up, job, round(time.time() - t0, 2)


def pct(v): v = np.asarray(v, float); return dict(n=int(len(v)), p50=round(float(np.median(v)), 3), p95=round(float(np.percentile(v, 95)), 3), max=round(float(v.max()), 3))


def main():
    global FIX
    ap = argparse.ArgumentParser(); ap.add_argument('--fixtures', required=True); a = ap.parse_args(); FIX = Path(a.fixtures); FIX.mkdir(parents=True, exist_ok=True)
    panel = json.loads((WF / 'panel.json').read_text()); rows = panel['rows']
    REC['startup_to_ready_s'] = wait_ready()
    st, man, s = call(BASE, f'{P}/manifest'); fx('manifest', man, st, 'GET /manifest: identities, eligibility, limits and capability states')
    st, rd, s = call(BASE, f'{P}/ready'); REC['ready'] = rd
    # ---------------------------------------------------------------- real uploads (cold then warm)
    ups = []
    for name in ('national_0.jpg', 'national_10.jpg', 'national_46.jpg', 'national_102.jpg'):   # three admitted by the mask, one refused (cert_inputs/screening.json)
        st, up, job, wall = upload(INP / name); ups.append(dict(name=name, http=st, job=job, client_wall_s=wall)); print('upload', name, job and job['status'], wall, flush=True)
    REC['uploads'] = [dict(name=u['name'], status=u['job']['status'], client_wall_s=u['client_wall_s'], timings=u['job'].get('timings'), result=u['job'].get('result')) for u in ups]
    u0 = ups[0]; jid = u0['job']['id']; key = None
    # the key is in the upload answer; re-run the first to keep its key for the fixtures
    st, up, job, wall = upload(INP / 'national_10.jpg'); jid, key = up['job_id'], up['upload_key']; H = {'X-Upload-Key': key}; REC['uploads_warm_repeat_s'] = wall
    fx('upload_accepted', up, st, 'POST /uploads (raw image/jpeg): 202 with job_id + upload_key'); fx('job_complete', job, 200, 'GET /jobs/{id} with X-Upload-Key: a completed real upload')
    st, g, s = call(BASE, f'{P}/uploads/{jid}/graph', headers=H); fx('upload_graph', g, st, 'GET /uploads/{id}/graph: native grid, parts, components, edges (display subset), part relations, words, transform')
    st, ga, s = call(BASE, f'{P}/uploads/{jid}/graph?edges=all', headers=H); REC['checks']['upload_graph_all_edges'] = dict(status=st, emitted=ga['edges']['emitted'] if st == 200 else None, total=ga['edges']['total_pairs'] if st == 200 else None)
    st, crop, s = call(BASE, f'{P}/uploads/{jid}/crop.png', headers=H); REC['checks']['crop_png'] = dict(status=st, bytes=len(crop) if isinstance(crop, bytes) else None)
    st, disp, s = call(BASE, f'{P}/uploads/{jid}/display.jpg', headers=H)
    from PIL import Image
    im = Image.open(io.BytesIO(disp)); REC['checks']['display_jpeg_has_no_exif'] = dict(status=st, exif_tags=len(im.getexif()), size=im.size)
    st, sr, s = call(BASE, f'{P}/search', 'POST', dict(query=dict(upload=jid), mode='combined', page_size=10), headers=H); fx('search_upload_combined', sr, st, 'POST /search from an upload (whole scene, combined); first page'); sid = sr['search_id']
    st, m1, s = call(BASE, f'{P}/matches/{sid}/1', headers=H); fx('match_evidence', m1, st, 'GET /matches/{search}/{rank}: correspondences, pair terms, coverage, reference nodes; reproduces the ranking score')
    st, om, s = call(BASE, f'{P}/map/observed', 'POST', dict(search_id=sid, scale=200), headers=H); fx('map_observed', om, st, 'POST /map/observed: retrieved captures per 200 m cell over reference captures; points; no smoothing')
    st, mm, s = call(BASE, f'{P}/map/model', 'POST', dict(query=dict(upload=jid), scale=200), headers=H); fx('map_model', mm, st, 'POST /map/model: field mass on the fixed 16-prototype set per export node (exact + summary lower bound), flags kept')
    st, dv, s = call(BASE, f'{P}/searches/{sid}?presentation=capture_diverse&page_size=10', headers=H); fx('search_capture_diverse', dv, st, 'GET /searches/{id}?presentation=capture_diverse: best result per capture with collapsed counts')
    st, sub, s = call(BASE, f'{P}/search', 'POST', dict(query=dict(upload=jid), scope='subgraph', nodes=[n['id'] for n in g['nodes'][:2]], mode='combined', page_size=5), headers=H); fx('search_subgraph', sub, st, 'POST /search scope=subgraph with two selected component nodes')
    st, cov, s = call(BASE, f'{P}/coverage?scale=800'); fx('coverage_800m', cov, st, 'GET /coverage: eligible reference captures per 800 m cell (the observed denominator; absent cells are sampling gaps)')
    st, ev, s = call(BASE, f'{P}/evidence/{sid}.json', headers=H); REC['checks']['evidence_export'] = dict(status=st, ranking=len(ev.get('ranking', [])) if st == 200 else None)
    # ---------------------------------------------------------------- access isolation
    REC['checks']['wrong_key_job'] = call(BASE, f'{P}/jobs/{jid}', headers={'X-Upload-Key': 'wrong'})[0]
    REC['checks']['no_key_search_page'] = call(BASE, f'{P}/searches/{sid}')[0]
    REC['checks']['no_key_match'] = call(BASE, f'{P}/matches/{sid}/1')[0]
    REC['checks']['wrong_key_graph'] = call(BASE, f'{P}/uploads/{jid}/graph', headers={'X-Upload-Key': 'x'})[0]
    st, e, s = call(BASE, f'{P}/jobs/{jid}', headers={'X-Upload-Key': 'wrong'}); fx('error_unknown_upload', e, st, 'wrong or missing X-Upload-Key: 404 (an id alone never reveals an upload)')
    # ---------------------------------------------------------------- archived reference uploaded (duplicate flag + parity of the upload path)
    import pandas as pd
    led = pd.read_parquet('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/images.parquet', columns=['observation_id', 'payload_archive', 'payload_offset', 'payload_size']).set_index('observation_id')
    ref = rows[0]['reference_id']; r = led.loc[ref]
    with open(Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images') / r.payload_archive, 'rb') as f: f.seek(int(r.payload_offset)); data = f.read(int(r.payload_size))
    st, up2, job2, wall2 = upload(data); H2 = {'X-Upload-Key': up2['upload_key']}; g2 = call(BASE, f'{P}/uploads/{up2["job_id"]}/graph', headers=H2)[1]; ga2 = call(BASE, f'{P}/images/{ref}/graph')[1]
    REC['checks']['archived_as_upload'] = dict(status=job2['status'], exact_pixel_duplicate_of_reference=g2.get('exact_pixel_duplicate_of_reference'), expected=ref, components_upload=g2['counts']['components'], components_archived=ga2['counts']['components'],
                                               retained_upload=g2['counts']['retained_cells'], retained_archived=ga2['counts']['retained_cells'], note='upload contract: unknown FOV and a fresh mask, so tiers / relations may differ from the archived row')
    # ---------------------------------------------------------------- unsupported / bad inputs
    st, up3, job3, _ = upload(INP / 'biel_mask_excluded.jpg'); fx('job_unsupported_mask_excluded', job3, 200, 'a real Biel photograph refused by the registered exterior-support mask: status unsupported, code mask_excluded')
    st, e, _ = call(BASE, f'{P}/uploads', 'POST', raw=b'this is not an image', ctype='image/jpeg'); fx('error_not_an_image', e, st, 'non-image bytes: 415 not_an_image')
    frames = [Image.new('RGB', (200, 200), c) for c in ((255, 0, 0), (0, 0, 255))]; b = io.BytesIO(); frames[0].save(b, 'GIF', save_all=True, append_images=frames[1:])
    st, e, _ = call(BASE, f'{P}/uploads', 'POST', raw=b.getvalue(), ctype='image/gif'); fx('error_animated_or_format', e, st, 'animated GIF: 415')
    import http.client
    hc = http.client.HTTPConnection('127.0.0.1', 8786, timeout=30); hc.putrequest('POST', f'{P}/uploads'); hc.putheader('Content-Type', 'image/jpeg'); hc.putheader('Content-Length', str(21 * 2 ** 20)); hc.endheaders(); hc.send(b'\xff\xd8' + b'0' * 4096)
    rsp = hc.getresponse(); fx('error_too_large', json.loads(rsp.read()), rsp.status, 'declared 21 MiB body: 413 too_large before the body is read (the gateway should cap bodies at 20 MiB too)'); hc.close()
    # ---------------------------------------------------------------- archived queries: sparse, missing metadata, empty, outside frame
    sp = [x for x in rows if x['stratum'].startswith('sparse_support')][0]
    st, gs, _ = call(BASE, f'{P}/images/{sp["reference_id"]}/graph'); fx('image_graph_sparse', gs, st, f'sparse support reference ({sp["stratum"]}): few retained cells')
    st, ss, _ = call(BASE, f'{P}/search', 'POST', dict(query=dict(image=sp['reference_id']), page_size=5)); fx('search_sparse', ss, st, 'search from a sparse-support reference')
    ud = [x for x in rows if x['stratum'] == 'undated_campaign'][0]
    st, su, _ = call(BASE, f'{P}/search', 'POST', dict(query=dict(image=ud['reference_id']), page_size=5)); fx('search_missing_metadata', su, st, 'query photograph of an undated campaign (date_known false); metadata never enters the score')
    st, em, _ = call(BASE, f'{P}/search', 'POST', dict(query=dict(image=rows[0]['reference_id']), bbox=[2579160, 1213870, 2579170, 1213880])); fx('search_empty', em, st, 'viewport with no eligible reference photograph: status empty')
    st, of, _ = call(BASE, f'{P}/search', 'POST', dict(query=dict(image=rows[0]['reference_id']), bbox=[7.5, 46.0, 7.6, 46.1], crs='EPSG:4326')); fx('search_outside_frame', of, st, 'viewport outside the 15 km frame: status unavailable')
    st, mo, _ = call(BASE, f'{P}/map/model', 'POST', dict(query=dict(image=rows[0]['reference_id']), scale=200, bbox=[2500000, 1100000, 2501000, 1101000])); fx('map_model_outside_frame', mo, st, 'model map outside the frame: unavailable')
    st, wh, _ = call(BASE, f'{P}/map/model', 'POST', dict(query=dict(image=[x for x in rows if x['stratum'].startswith('weak_support')][0]['reference_id']), scale=200)); REC['checks']['model_map_withheld_nodes'] = sum(1 for n in wh['nodes'] if n['withheld'])
    st, ui, _ = call(BASE, f'{P}/images/not-a-reference/graph'); fx('error_unknown_image', ui, st, 'not an eligible reference: 404 unknown_image (outer-test photographs are never served)')
    # ---------------------------------------------------------------- cancel, expiry
    st, up4, _, _ = upload(INP / 'national_2.jpg', poll=False); H4 = {'X-Upload-Key': up4['upload_key']}; st, c4, _ = call(BASE, f'{P}/jobs/{up4["job_id"]}', 'DELETE', headers=H4)
    st, j4, _ = call(BASE, f'{P}/jobs/{up4["job_id"]}', headers=H4); fx('job_cancelled', j4, st, 'DELETE /jobs/{id}: cancelled; files deleted; later polls answer cancelled')
    REC['checks']['cancelled_files_deleted'] = not (BULK / 'service_eng/jobs' / up4['job_id']).exists()
    st, up5, job5, _ = upload(INP / 'national_4.jpg'); H5 = {'X-Upload-Key': up5['upload_key']}; sfile = BULK / 'service_eng/jobs' / up5['job_id'] / 'state.json'
    s5 = json.loads(sfile.read_text()); s5['expires'] = time.time() - 1; sfile.write_text(json.dumps(s5))   # certification shortcut: expire now, the sweeper deletes on its next pass
    t0 = time.time()
    while time.time() - t0 < 400:
        st, j5, _ = call(BASE, f'{P}/jobs/{up5["job_id"]}', headers=H5)
        if j5.get('status') == 'expired': break
        time.sleep(5)
    fx('job_expired', j5, st, 'after retention: status expired (tombstone); results deleted')
    # ---------------------------------------------------------------- card-lock respect
    f = open(LOCK_4090, 'a+'); fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); t_lock = time.time()
    st, up6, _, _ = upload(INP / 'national_46.jpg', poll=False); H6 = {'X-Upload-Key': up6['upload_key']}; time.sleep(100)   # the resident worker exited (linger 90 s) or the job waits for the lock
    st, j6a, _ = call(BASE, f'{P}/jobs/{up6["job_id"]}', headers=H6); fcntl.flock(f.fileno(), fcntl.LOCK_UN); f.close()
    while True:
        st, j6, _ = call(BASE, f'{P}/jobs/{up6["job_id"]}', headers=H6)
        if j6['status'] in ('complete', 'failed', 'unsupported'): break
        time.sleep(2)
    REC['checks']['card_lock_respected'] = dict(status_while_lock_held=j6a['status'], waiting=j6a.get('waiting'), final=j6['status'], seconds_held=round(time.time() - t_lock, 1)); fx('job_waiting_for_card', j6a, 200, 'a job while the card lock is held by another owner: queued with the waiting reason')
    # ---------------------------------------------------------------- concurrency: uploads and searches
    with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda n: upload(INP / n), ('national_0.jpg', 'national_2.jpg', 'national_4.jpg')))
    REC['checks']['concurrent_uploads'] = [dict(status=j['status'], wall=w, queue_s=(j.get('timings') or {}).get('queue_seconds')) for _, _, j, w in res]
    qs = [x['reference_id'] for x in rows[:8]]; serial = {q: [r_['image']['reference_id'] for r_ in call(BASE, f'{P}/search', 'POST', dict(query=dict(image=q), page_size=20))[1]['results']] for q in qs}
    with ThreadPoolExecutor(8) as ex: par = dict(zip(qs, ex.map(lambda q: [r_['image']['reference_id'] for r_ in call(BASE, f'{P}/search', 'POST', dict(query=dict(image=q), page_size=20))[1]['results']], qs)))
    REC['checks']['concurrent_searches_identical'] = all(serial[q] == par[q] for q in qs)
    # ---------------------------------------------------------------- latency (warm)
    lat = dict(search=[], search_arrangement=[], match=[], map_model=[], map_observed=[], image_graph=[], manifest=[])
    for x in rows[:20]:
        q = dict(query=dict(image=x['reference_id']))
        st, r_, s = call(BASE, f'{P}/search', 'POST', dict(q, page_size=20)); lat['search'].append(s); sid = r_['search_id']
        lat['search_arrangement'].append(call(BASE, f'{P}/search', 'POST', dict(q, mode='arrangement', page_size=20))[2]); lat['match'].append(call(BASE, f'{P}/matches/{sid}/1')[2])
        lat['map_model'].append(call(BASE, f'{P}/map/model', 'POST', dict(q, scale=200))[2]); lat['map_observed'].append(call(BASE, f'{P}/map/observed', 'POST', dict(search_id=sid, scale=200))[2])
        lat['image_graph'].append(call(BASE, f'{P}/images/{x["reference_id"]}/graph')[2]); lat['manifest'].append(call(BASE, f'{P}/manifest')[2])
    REC['latency']['warm'] = {k: pct(v) for k, v in lat.items()}
    # ---------------------------------------------------------------- restart recovery (interrupted job) and cold latency
    st, up7, _, _ = upload(INP / 'national_0.jpg', poll=False); H7 = {'X-Upload-Key': up7['upload_key']}
    subprocess.run(['systemctl', '--user', 'restart', UNIT], check=True); t0 = time.time(); REC['restart_to_ready_s'] = wait_ready()
    cold = dict(search=call(BASE, f'{P}/search', 'POST', dict(query=dict(image=rows[3]['reference_id']), page_size=20))[2], map_model=call(BASE, f'{P}/map/model', 'POST', dict(query=dict(image=rows[3]['reference_id']), scale=200))[2])
    REC['latency']['cold_after_restart'] = cold
    while True:
        st, j7, _ = call(BASE, f'{P}/jobs/{up7["job_id"]}', headers=H7)
        if j7['status'] in ('complete', 'failed', 'unsupported'): break
        time.sleep(1)
    fx('job_interrupted_recovered', j7, st, 'a job queued when the service restarted: recovered from its stored upload, re-analysed, completed (no partial success)')
    REC['checks']['interrupted_job'] = dict(final=j7['status'], events=[e['status'] for e in j7['events']])
    (WF / 'evidence').mkdir(exist_ok=True); REC['written'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (WF / 'evidence/api_certification.json').write_text(json.dumps(REC, indent=1)); print(json.dumps(dict(checks=REC['checks'], latency=REC['latency'], uploads=REC['uploads']), indent=1))


if __name__ == '__main__': main()
