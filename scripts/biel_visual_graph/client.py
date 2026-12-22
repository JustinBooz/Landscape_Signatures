"""Tiny API exercise client (engineering only; the website is Codex's): upload a photograph, poll, fetch its graph, search, open the top
match's evidence and both maps; every response is saved as JSON for inspection.

  client.py --base http://127.0.0.1:8786 --image photo.jpg --out DIR [--mode combined] [--scale 200]
  client.py --base ... --reference <observation id> --out DIR          (an archived photograph as the query)"""
import argparse, json, time, urllib.request, urllib.error
from pathlib import Path

P = '/api/biel/v1'


def call(base, path, method='GET', body=None, headers=None, raw=None, ctype=None):
    h = dict(headers or {}); data = None
    if body is not None: data = json.dumps(body).encode(); h['Content-Type'] = 'application/json'
    if raw is not None: data = raw; h['Content-Type'] = ctype or 'image/jpeg'
    req = urllib.request.Request(base + path, data=data, method=method, headers=h); t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r: b = r.read(); ct = r.headers.get('content-type', ''); status = r.status
    except urllib.error.HTTPError as e: b = e.read(); ct = e.headers.get('content-type', ''); status = e.code
    return status, (json.loads(b) if 'json' in ct else b), round(time.time() - t0, 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', default='http://127.0.0.1:8786'); ap.add_argument('--image'); ap.add_argument('--reference'); ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='combined'); ap.add_argument('--scale', type=float, default=200.0); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = []
    def save(name, status, obj, s):
        log.append(dict(step=name, status=status, seconds=s))
        if isinstance(obj, (bytes, bytearray)): (out / name).write_bytes(obj)
        else: (out / f'{name}.json').write_text(json.dumps(obj, indent=1))
    st, man, s = call(a.base, f'{P}/manifest'); save('manifest', st, man, s); hdr = {}
    if a.image:
        st, up, s = call(a.base, f'{P}/uploads', 'POST', raw=Path(a.image).read_bytes(), ctype='image/png' if a.image.lower().endswith('.png') else 'image/jpeg'); save('upload', st, up, s)
        if st != 202: raise SystemExit(f'upload refused: {up}')
        hdr = {'X-Upload-Key': up['upload_key']}; jid = up['job_id']; t0 = time.time()
        while True:
            st, job, s = call(a.base, f'{P}/jobs/{jid}', headers=hdr)
            if job.get('status') in ('complete', 'unsupported', 'failed', 'cancelled', 'expired'): break
            time.sleep(1.0)
        job['client_wall_seconds'] = round(time.time() - t0, 2); save('job', st, job, s)
        if job['status'] != 'complete': print(json.dumps(job, indent=1)); return
        st, g, s = call(a.base, f'{P}/uploads/{jid}/graph', headers=hdr); save('graph', st, g, s)
        st, b, s = call(a.base, f'{P}/uploads/{jid}/crop.png', headers=hdr); save('crop.png', st, b, s); query = dict(upload=jid)
    else:
        st, g, s = call(a.base, f'{P}/images/{a.reference}/graph'); save('graph', st, g, s); query = dict(image=a.reference)
    st, res, s = call(a.base, f'{P}/search', 'POST', dict(query=query, mode=a.mode, page_size=20), headers=hdr); save('search', st, res, s)
    if st == 200 and res.get('results'):
        sid = res['search_id']
        st, m, s = call(a.base, f'{P}/matches/{sid}/1', headers=hdr); save('match_1', st, m, s)
        st, om, s = call(a.base, f'{P}/map/observed', 'POST', dict(search_id=sid, scale=a.scale), headers=hdr); save('map_observed', st, om, s)
        st, dv, s = call(a.base, f'{P}/searches/{sid}?presentation=capture_diverse', headers=hdr); save('search_capture_diverse', st, dv, s)
    st, mm, s = call(a.base, f'{P}/map/model', 'POST', dict(query=query, scale=a.scale), headers=hdr); save('map_model', st, mm, s)
    (out / 'client_log.json').write_text(json.dumps(log, indent=1)); print(json.dumps(log, indent=1))


if __name__ == '__main__': main()
