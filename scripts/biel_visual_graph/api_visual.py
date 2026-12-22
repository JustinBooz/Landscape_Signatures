"""g2 optional routes of the approved visual design (contract bvg-visual-v1), kept out of api.py so the service's startup / worker selection
is untouched. The service wires them with one line after its own routes:

    import api_visual; api_visual.register(app, PREFIX, eng, limit, completed_work, owner_of)

  GET {PREFIX}/uploads/{job_id}/visualization   (X-Upload-Key)  fields, nodes, links, words of a completed upload (attention if captured)
  GET {PREFIX}/images/{ref_id}/visualization                    the same for an archived reference (stored part attention only)
  GET {PREFIX}/matches/{sid}/{rank}/fields      (X-Upload-Key for upload searches)  contribution fields and pairs of one match"""
from typing import Optional
from fastapi import Header, Request
from fastapi.responses import Response
import attention_fields as AF

ROUTES = ('/uploads/{job_id}/visualization', '/images/{ref_id}/visualization', '/matches/{sid}/{rank}/fields')


def _json(obj, private):
    return Response(AF.finite_json(obj), media_type='application/json', headers={'Cache-Control': 'private, no-store' if private else 'public, max-age=3600'})


def register(app, prefix, eng, limit, completed_work, owner_of):
    """Add the three routes to `app` using the service's own accessors (engine, rate limit, upload/key check, search owner check)."""
    done = {r.path for r in app.router.routes if hasattr(r, 'path')}
    if any(prefix + p in done for p in ROUTES): raise RuntimeError('visual routes are already registered')

    @app.get(prefix + ROUTES[0], tags=['visual'])
    def upload_visualization(job_id: str, request: Request, x_upload_key: Optional[str] = Header(None)):
        limit(request); return _json(eng().visualization_upload(completed_work(job_id, x_upload_key)), True)

    @app.get(prefix + ROUTES[1], tags=['visual'])
    def image_visualization(ref_id: str, request: Request):
        limit(request); return _json(eng().visualization_image(ref_id), False)

    @app.get(prefix + ROUTES[2], tags=['visual'])
    def match_fields(sid: str, rank: int, request: Request, x_upload_key: Optional[str] = Header(None)):
        limit(request); o = owner_of(sid, x_upload_key); return _json(eng().match_fields(sid, rank, o), True)

    return [prefix + p for p in ROUTES]
