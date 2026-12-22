"""Loopback HTTP service of the Biel visual-relationship tool: /api/biel/v1/ (OpenAPI at /api/biel/v1/openapi.json).

  python api.py --host 127.0.0.1 --port 8786 [--cards 1] [--linger 90] [--retention-hours 24] [--full-verify]

Same-origin use behind the site's proxy; no CORS headers are emitted. Uploads are bounded (bytes, format, frames, pixels), analysed by the
teacher worker on an admitted card and addressed by an unguessable id plus a separate key (header X-Upload-Key). Searches started from an
upload are visible only with that upload's key. Errors are JSON: {"error": {"code", "message", "recovery"}} with an HTTP status. The engine
loads in the background; /health answers at once, other routes return 503 not_ready until it is ready."""
import argparse, json, os, sys, threading, time
from pathlib import Path
from typing import List, Optional
sys.path.insert(0, str(Path(__file__).parent))
from fastapi import FastAPI, Request, Header, Query, Body
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
import engine as EN, jobs as JB

PREFIX = '/api/biel/v1'
STATE = dict(engine=None, error=None, store=None, manager=None, args=None, started=time.time())
SEARCH_SLOTS = threading.BoundedSemaphore(4)
app = FastAPI(title='Biel visual-relationship graph API', version='1.0.0', openapi_url=f'{PREFIX}/openapi.json', docs_url=None, redoc_url=None,
              description='Comparable visual arrangements within the 15 km Biel frame: measured image graphs, arrangement-sensitive matching against the eligible Biel reference, '
                          'observed photographic maps and the finished field model\'s comparison maps (separate products). No semantic scene parsing; words are inherited DINO.txt associations.')


class APIError(Exception):
    def __init__(self, status, code, message, recovery=None): self.status, self.code, self.message, self.recovery = status, code, message, recovery


@app.exception_handler(APIError)
def _api_error(request, e): return JSONResponse(status_code=e.status, content=dict(error=dict(code=e.code, message=e.message, recovery=e.recovery)))


@app.exception_handler(EN.Refused)
def _refused(request, e): return JSONResponse(status_code=e.status, content=dict(error=dict(code=e.code, message=str(e), recovery=e.recovery)))


class Bucket:
    def __init__(self, rate_per_min, burst): self.rate, self.burst, self.b, self.lock = rate_per_min / 60.0, burst, {}, threading.Lock()
    def take(self, who):
        with self.lock:
            t = time.time(); tok, last = self.b.get(who, (self.burst, t)); tok = min(self.burst, tok + (t - last) * self.rate)
            if tok < 1: self.b[who] = (tok, t); return False
            self.b[who] = (tok - 1, t); return True


REQUEST_RATE = Bucket(240, 60)


def client(request):
    xf = request.headers.get('x-forwarded-for'); return xf.split(',')[0].strip() if xf else (request.client.host if request.client else 'unknown')


def eng():
    if STATE['engine'] is None: raise APIError(503, 'not_ready', STATE['error'] or 'the engine is loading', 'retry in a few seconds; see /health')
    return STATE['engine']


def limit(request, bucket=REQUEST_RATE):
    if not bucket.take(client(request)): raise APIError(429, 'rate_limited', 'too many requests from this client', 'slow down and retry')


def job_or_404(job_id, key):
    st = STATE['store'].get(job_id, key or '')
    if st is None: raise APIError(404, 'unknown_upload', 'no upload with this id and key (wrong key, never existed, or purged)', 'check the id and X-Upload-Key')
    return st


def uploads_state():
    m = STATE['manager']
    if m is None: return 'unavailable: worker manager not started'
    if STATE['args'] and getattr(STATE['args'], 'teacher_backend', 'local') == 'modal':
        return dict(status='ready', worker='modal', note='Biel GPU inference in a dedicated warm pool of the national Modal app', jobs_done=m.state['jobs_done'])
    if not Path(JB.ATTENTION_PY).exists(): return 'unavailable: teacher runtime missing'
    lr = m.state.get('last_refusal'); s = dict(worker=m.state['worker'], card=(m.state.get('card') or {}).get('name'), jobs_done=m.state['jobs_done'])
    if lr and time.time() - lr['t'] < 600: s['last_card_refusal'] = lr.get('reasons') or lr.get('error')
    return dict(status='ready', note='an upload needs an admitted card (the teacher\'s MoGe-3 has no CPU path); jobs wait while no card can be admitted', **s)


# ---------------------------------------------------------------------------------------------------------------------------- health
@app.get(f'{PREFIX}/health')
def health():
    e = STATE['engine']
    return dict(status='ok' if e else ('error' if STATE['error'] else 'loading'), uptime_s=round(time.time() - STATE['started'], 1), engine_load_s=e.load_seconds if e else None, error=STATE['error'])


@app.get(f'{PREFIX}/ready')
def ready():
    e = STATE['engine']
    if e is None: return JSONResponse(status_code=503, content=dict(ready=False, reason=STATE['error'] or 'loading'))
    st = STATE['store']; return dict(ready=True, uploads=uploads_state(), queued=len(st.queued()), upload_storage_bytes=st.usage_bytes())


@app.get(f'{PREFIX}/manifest')
def manifest(request: Request):
    limit(request); return eng().manifest(uploads_state())


# ---------------------------------------------------------------------------------------------------------------------------- uploads
@app.post(f'{PREFIX}/uploads', status_code=202)
async def upload(request: Request):
    """Raw image bytes (Content-Type image/jpeg | image/png | image/webp) or multipart/form-data with a 'file' field."""
    eng(); ct = request.headers.get('content-type', '')
    n = int(request.headers.get('content-length') or 0)
    if n > STATE['store'].max_bytes: raise APIError(413, 'too_large', f'upload exceeds {STATE["store"].max_bytes} bytes')
    if ct.startswith('multipart/form-data'):
        form = await request.form(); f = form.get('file')
        if f is None or not hasattr(f, 'read'): raise APIError(422, 'no_file', 'multipart upload needs a "file" field')
        data = await f.read()
    else: data = await request.body()
    from biel_visual_graph import decode as DC
    try: _, info = DC.validate(data)
    except DC.Unsupported as e: raise APIError(415 if e.code in ('format_not_supported', 'not_an_image', 'not_a_still_image') else 422, e.code, str(e), 'upload a still JPEG, PNG or WEBP photograph')
    try: jid, key = STATE['store'].create(data, dict(format=info['format'], width=info['width'], height=info['height']))
    except OverflowError: raise APIError(503, 'queue_full', 'the analysis queue is full', 'retry in a minute')
    except ValueError: raise APIError(413, 'too_large', 'upload too large')
    except OSError as ex: raise APIError(507, 'storage_unavailable', f'the upload could not be stored ({type(ex).__name__})', 'retry later; the operator must free space on the upload volume')
    return dict(job_id=jid, upload_key=key, status='queued', status_url=f'{PREFIX}/jobs/{jid}', poll_after_s=3, note='keep the upload_key: every access to this upload and its searches needs it (header X-Upload-Key)')


def public_job(st):
    out = {k: st.get(k) for k in ('id', 'status', 'created', 'expires', 'events', 'error', 'result', 'waiting', 'timings', 'input', 'note')}
    if st['status'] == 'complete':
        j = st['id']; out['links'] = dict(graph=f'{PREFIX}/uploads/{j}/graph', crop=f'{PREFIX}/uploads/{j}/crop.png', display=f'{PREFIX}/uploads/{j}/display.jpg', search=f'{PREFIX}/search', model_map=f'{PREFIX}/map/model')
    return out


@app.get(f'{PREFIX}/jobs/{{job_id}}')
def job(job_id: str, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); return public_job(job_or_404(job_id, x_upload_key))


@app.delete(f'{PREFIX}/jobs/{{job_id}}')
def cancel(job_id: str, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); st = STATE['store'].cancel(job_id, x_upload_key or '')
    if st is None: raise APIError(404, 'unknown_upload', 'no upload with this id and key')
    return dict(id=job_id, status=st['status'], note='the upload and its results were deleted' if st['status'] == 'cancelled' else 'already finished; delete happens at expiry')


def completed_work(job_id, key):
    st = job_or_404(job_id, key)
    if st['status'] != 'complete': raise APIError(409, 'not_complete', f'upload status is {st["status"]}', 'poll the job until it is complete')
    return STATE['store'].dir(job_id) / 'work'


@app.get(f'{PREFIX}/uploads/{{job_id}}/graph')
def upload_graph(job_id: str, request: Request, edges: str = Query('display', pattern='^(display|all)$'), x_upload_key: Optional[str] = Header(None)):
    limit(request); return eng().upload_graph(completed_work(job_id, x_upload_key), edges)


@app.get(f'{PREFIX}/uploads/{{job_id}}/crop.png')
def upload_crop(job_id: str, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); return Response((completed_work(job_id, x_upload_key) / 'crop.png').read_bytes(), media_type='image/png', headers={'Cache-Control': 'private, no-store'})


@app.get(f'{PREFIX}/uploads/{{job_id}}/display.jpg')
def upload_display(job_id: str, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); return Response((completed_work(job_id, x_upload_key) / 'display.jpg').read_bytes(), media_type='image/jpeg', headers={'Cache-Control': 'private, no-store'})


# ---------------------------------------------------------------------------------------------------------------------------- archived images
@app.get(f'{PREFIX}/images/{{ref_id}}/graph')
def image_graph(ref_id: str, request: Request, edges: str = Query('display', pattern='^(display|all)$')):
    limit(request); return eng().archived_graph(ref_id, edges)


@app.get(f'{PREFIX}/images/{{ref_id}}/original.jpg')
def image_original(ref_id: str, request: Request):
    limit(request); return Response(eng().original_bytes(ref_id), media_type='image/jpeg', headers={'Cache-Control': 'public, max-age=86400'})


@app.get(f'{PREFIX}/images/{{ref_id}}/crop.jpg')
def image_crop(ref_id: str, request: Request):
    limit(request); return Response(eng().crop_bytes(ref_id), media_type='image/jpeg', headers={'Cache-Control': 'public, max-age=86400'})


# ---------------------------------------------------------------------------------------------------------------------------- search
class QuerySpec(BaseModel):
    image: Optional[str] = Field(None, description='reference id (observation id) of an archived photograph')
    upload: Optional[str] = Field(None, description='job id of a completed upload (needs X-Upload-Key)')


class SearchBody(BaseModel):
    query: QuerySpec
    scope: str = Field('whole', pattern='^(whole|subgraph)$')
    nodes: Optional[List[str]] = Field(None, description='component node ids of the query graph (subgraph scope)')
    mode: str = Field('combined', pattern='^(combined|content|arrangement|positions_shuffled|spatial_off)$')
    transform: str = Field('none', pattern='^(none|reflect_lr)$')
    bbox: Optional[List[float]] = Field(None, min_length=4, max_length=4, description='viewport [x0, y0, x1, y1] in crs')
    crs: str = Field('EPSG:2056', pattern='^EPSG:(2056|4326)$')
    k: int = Field(EN.STAGE1_K, ge=1, le=EN.STAGE1_K_MAX)
    exclude_same_capture: bool = True
    page_size: int = Field(20, ge=1, le=EN.PAGE_MAX)
    presentation: str = Field('raw', pattern='^(raw|capture_diverse)$')


def resolve_query(q, key):
    if (q.image is None) == (q.upload is None): raise APIError(422, 'bad_query', 'give exactly one of query.image or query.upload')
    if q.image is not None: return dict(image=q.image), None
    return dict(work=str(completed_work(q.upload, key))), q.upload


def owner_of(sid, key):
    r = eng().searches.get(sid)
    if r is None: raise APIError(404, 'unknown_search', 'search not found or evicted from the result cache', 'repeat the search')
    o = r.get('_owner')
    if o is not None: job_or_404(o, key)
    return o


@app.post(f'{PREFIX}/search')
def search(body: SearchBody, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); e = eng(); q, owner = resolve_query(body.query, x_upload_key)
    if not SEARCH_SLOTS.acquire(timeout=30): raise APIError(503, 'busy', 'all search slots are busy', 'retry shortly')
    try: r = e.search(q, body.scope, body.nodes, body.mode, body.transform, body.bbox, body.crs, body.k, body.exclude_same_capture, owner)
    finally: SEARCH_SLOTS.release()
    return e.page(r['search_id'], 1, body.page_size, body.presentation, owner)


@app.get(f'{PREFIX}/searches/{{sid}}')
def search_page(sid: str, request: Request, page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=EN.PAGE_MAX), presentation: str = Query('raw', pattern='^(raw|capture_diverse)$'), x_upload_key: Optional[str] = Header(None)):
    limit(request); o = owner_of(sid, x_upload_key); return eng().page(sid, page, page_size, presentation, o)


@app.get(f'{PREFIX}/matches/{{sid}}/{{rank}}')
def match(sid: str, rank: int, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); o = owner_of(sid, x_upload_key); return eng().match_evidence(sid, rank, o)


@app.get(f'{PREFIX}/evidence/{{sid}}.json')
def evidence_export(sid: str, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); o = owner_of(sid, x_upload_key); e = eng(); full = e.page(sid, 1, EN.PAGE_MAX, 'raw', o); r = e.get_search(sid, o)
    allr = [dict(rank=k, reference_id=e.refs.observation_id.values[i], scores={kk: round(float(m[kk]), 6) for kk in ('content', 'position', 'relations', 'arrangement', 'combined')}) for k, (i, m, _) in enumerate(r['_rows'], 1)]
    body = dict(export='biel-visual-graph evidence', written=time.strftime('%Y-%m-%dT%H:%M:%S%z'), manifest={k: v for k, v in e.manifest().items() if k in ('version', 'contracts', 'model', 'reference', 'retrieval')}, search={k: v for k, v in full.items() if k != 'results'}, ranking=allr,
                top_results=full['results'])
    return JSONResponse(body, headers={'Content-Disposition': f'attachment; filename="biel_evidence_{sid}.json"'})


# ---------------------------------------------------------------------------------------------------------------------------- maps
class ObservedBody(BaseModel):
    search_id: str
    scale: float = Field(200.0)
    bbox: Optional[List[float]] = Field(None, min_length=4, max_length=4)
    crs: str = Field('EPSG:2056', pattern='^EPSG:(2056|4326)$')
    top_n: int = Field(200, ge=1, le=200)


class ModelBody(BaseModel):
    query: QuerySpec
    scale: float = Field(200.0)
    bbox: Optional[List[float]] = Field(None, min_length=4, max_length=4)
    crs: str = Field('EPSG:2056', pattern='^EPSG:(2056|4326)$')


@app.post(f'{PREFIX}/map/observed')
def map_observed(body: ObservedBody, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); o = owner_of(body.search_id, x_upload_key); return eng().observed_map(body.search_id, body.scale, body.bbox, body.crs, body.top_n, o)


@app.post(f'{PREFIX}/map/model')
def map_model(body: ModelBody, request: Request, x_upload_key: Optional[str] = Header(None)):
    limit(request); q, _ = resolve_query(body.query, x_upload_key); return eng().model_map(q, body.scale, body.bbox, body.crs)


@app.get(f'{PREFIX}/coverage')
def coverage(request: Request, scale: float = Query(200.0), bbox: Optional[str] = Query(None, description='x0,y0,x1,y1'), crs: str = Query('EPSG:2056', pattern='^EPSG:(2056|4326)$')):
    limit(request); b = None if bbox is None else [float(x) for x in bbox.split(',')]
    if b is not None and len(b) != 4: raise APIError(422, 'bad_bbox', 'bbox needs four numbers')
    return eng().coverage(scale, b, crs)


import api_visual
api_visual.register(app, PREFIX, eng, limit, completed_work, owner_of)

# ---------------------------------------------------------------------------------------------------------------------------- start
def _load(args):
    try:
        e = EN.Engine(full_verify=args.full_verify, require_full_index=not args.allow_bounded_index, index_root=Path(args.index_root) if args.index_root else EN.IX.ROOT)
        STATE['engine'] = e
        if args.teacher_backend == 'modal':
            from modal_jobs import ModalWorkerManager
            m = ModalWorkerManager(STATE['store'], e.analyse_upload)
        else:
            m = JB.WorkerManager(STATE['store'], e.analyse_upload, args.cards, args.linger, args.job_timeout, args.queue_timeout, log=lambda s: print(s, flush=True))
        STATE['manager'] = m; m.start()
    except Exception as ex:
        import traceback; STATE['error'] = f'{type(ex).__name__}: {ex}'; print(traceback.format_exc(), flush=True)


def _sweeper():
    while True:
        try: STATE['store'].sweep()
        except Exception as ex: print(f'sweep error {ex}', flush=True)
        time.sleep(300)


def main():
    import uvicorn
    ap = argparse.ArgumentParser(); ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8786); ap.add_argument('--cards', default='1'); ap.add_argument('--linger', type=float, default=90.0)
    ap.add_argument('--retention-hours', type=float, default=24.0); ap.add_argument('--job-timeout', type=float, default=180.0); ap.add_argument('--queue-timeout', type=float, default=600.0); ap.add_argument('--queue-max', type=int, default=8)
    ap.add_argument('--full-verify', action='store_true'); ap.add_argument('--index-root'); ap.add_argument('--allow-bounded-index', action='store_true'); ap.add_argument('--jobs-root', default=str(EN.BULK / 'service'))
    ap.add_argument('--teacher-backend', choices=['local','modal'], default='local')
    ap.add_argument('--request-rate', type=float, default=240.0, help='requests per minute per client')
    a = ap.parse_args(); REQUEST_RATE.rate, REQUEST_RATE.burst = a.request_rate / 60.0, max(1, int(a.request_rate / 4))
    if a.host not in ('127.0.0.1', 'localhost', '::1'): sys.exit('refused: the service binds loopback only (expose it through the site proxy)')
    STATE['args'] = a; STATE['store'] = JB.JobStore(a.jobs_root, retention_s=a.retention_hours * 3600, queue_max=a.queue_max)
    threading.Thread(target=_load, args=(a,), daemon=True).start(); threading.Thread(target=_sweeper, daemon=True).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning', access_log=False, limit_concurrency=64)


if __name__ == '__main__': main()
