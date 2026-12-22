"""Serialize paid Biel inference through its own warm pool in the Modal app and persistent quotas.

No local CUDA import or fallback. Only canonical pixels leave this service;
private originals, access identity and model/index data remain local.
"""
import hashlib, importlib.util, io, json, os, shutil, threading, time
from pathlib import Path
import numpy as np
from PIL import Image
from biel_visual_graph import decode as DC

NATIONAL_CLIENT = Path('/home/jubooz/landscape_signatures/v2_data/geographic_predictor_improvement_20261021/tool_preview/modal_serving_source_20261022/modal_client.py')
LEDGER_ROOT = Path('/media/jubooz/EXTERNAL_2/geographic_predictor_20261021/public_upload_cache/uploads')
ASSETS_SHA = 'c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20'
REMOTE = Path(__file__).parent / 'modal_worker/remote_teacher.py'


def quota_client():
    spec = importlib.util.spec_from_file_location('biel_shared_modal_quota', NATIONAL_CLIENT)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if not m.enabled(): raise RuntimeError('Hosted inference is not enabled')
    return m


def wait_for_call(call, timeout=360, cancelled=lambda: False):
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if cancelled(): raise RuntimeError('Upload was cancelled')
            if remaining <= 0: raise TimeoutError('Hosted inference exceeded its wall-time bound')
            try: return call.get(timeout=min(5, remaining))
            except TimeoutError: continue
    except BaseException:
        call.cancel()
        raise


def extract(data, work, app_name='landscape-index-upload-encoders', on_call=lambda _: None, cancelled=lambda: False):
    import modal
    chw, rec = DC.analyse_upload(data)
    quota = quota_client(); quota.reserve_upload(LEDGER_ROOT, hashlib.sha256(data).hexdigest())
    blob = np.ascontiguousarray(chw).tobytes(); digest = hashlib.sha256(blob).hexdigest()
    quota._admit_paid_call('biel_teacher', digest, LEDGER_ROOT)
    start = time.monotonic()
    call = modal.Cls.from_name(app_name, 'BielTeacher')().encode_biel.spawn(blob, *rec['upright_wh'])
    try: on_call(call.object_id)
    except BaseException:
        call.cancel()
        raise
    result = wait_for_call(call, cancelled=cancelled)
    if (result.get('schema') != 'modal-biel-teacher-v1' or result.get('crop_sha256') != digest
            or result.get('assets_sha256') != ASSETS_SHA
            or result.get('worker_sha256') != hashlib.sha256(REMOTE.read_bytes()).hexdigest()):
        raise ValueError('Hosted Biel output identity differs')
    raw = result.get('teacher'); att = result.get('attention')
    if not isinstance(raw, bytes) or len(raw) > 40 * 2**20 or (att is not None and (not isinstance(att,bytes) or len(att)>20*2**20)):
        raise ValueError('Hosted Biel output exceeds its bounds')
    measured = result['meta'].get('status') == 'measured'
    if measured:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if z['al_q'].shape != (1089,1024) or z['support33'].shape != (1089,): raise ValueError('Hosted teacher shape differs')
        if att is None: raise ValueError('Hosted attention missing')
        with np.load(io.BytesIO(att), allow_pickle=False) as z:
            if z['pp'].shape != (4,1089,1089) or not np.isfinite(z['pp']).all() or list(z['layers']) != [6,12,18,24]:
                raise ValueError('Hosted attention shape or values differ')
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    (work/'teacher.npz').write_bytes(raw)
    if att is not None:(work/'attention.npz').write_bytes(att)
    Image.fromarray(chw.transpose(1,2,0)).save(work/'crop.png')
    im, _ = DC.validate(data); upright,_ = DC.orient(im); upright.thumbnail((1600,1600)); upright.save(work/'display.jpg', 'JPEG', quality=90)
    rec['display_wh'] = list(upright.size)
    meta = dict(result['meta'], decode=rec, hosted=dict(schema=result['schema'], assets_sha256=ASSETS_SHA,
                worker_sha256=result['worker_sha256'], crop_sha256=digest, elapsed_s=time.monotonic()-start,
                teacher_sha256=hashlib.sha256(raw).hexdigest(), attention_sha256=hashlib.sha256(att).hexdigest() if att else None))
    (work/'teacher.json').write_text(json.dumps(meta))
    return meta, measured


class ModalWorkerManager(threading.Thread):
    def __init__(self, store, analyse, **_):
        super().__init__(daemon=True); self.store=store; self.analyse=analyse; self.stop_flag=False
        self.state=dict(worker='modal', card={'name':'Modal L4/A10 (dedicated Biel pool)'}, jobs_done=0, last_refusal=None)

    def run(self):
        while not self.stop_flag:
            with self.store.cv:
                jobs=self.store.queued()
                if not jobs:self.store.cv.wait(timeout=3);continue
            st=jobs[0]; jid=st['id']; directory=self.store.dir(jid)
            if time.time()-st['created'] > 600:
                self.store.update(jid,status='failed',error=dict(code='queue_timeout',message='Biel analysis could not start within ten minutes.',recovery='Try again later.'))
                (directory/'upload.bin').unlink(missing_ok=True)
                continue
            if self.store.update(jid,status='running',waiting=None) is None:continue
            try:
                if st.get('modal_call_id'):
                    import modal
                    modal.FunctionCall.from_id(st['modal_call_id']).cancel()
                def cancelled():
                    state=self.store._read(jid)
                    return state is None or state['status'] in ('cancelled','expired')
                meta, measured=extract((directory/'upload.bin').read_bytes(),directory/'work',
                    on_call=lambda cid:self.store.update(jid,modal_call_id=cid),cancelled=cancelled)
                with self.store.lock:
                    current=self.store._read(jid)
                    if current is None or current['status'] in ('cancelled','expired'):
                        shutil.rmtree(directory,ignore_errors=True);continue
                    if measured:
                        summary=self.analyse(jid,directory/'work')
                        self.store.update(jid,status='complete',result=summary,timings=dict(teacher_seconds=meta['teacher_seconds'],hosted_seconds=meta['hosted']['elapsed_s']))
                    else:self.store.update(jid,status='unsupported',error=dict(code='mask_excluded',message='The exterior-support rule does not admit this photograph.',recovery='Choose a different outdoor photograph.'))
            except Exception as exc:
                # Detailed local operator log, bounded generic user-facing error.
                print(f'Biel hosted inference failed: {type(exc).__name__}: {exc}',flush=True)
                self.store.update(jid,status='failed',error=dict(code='hosted_inference_failed',message='Biel analysis could not complete.',recovery='Try again later. The operator can inspect the job ID.'))
            finally:
                (directory/'upload.bin').unlink(missing_ok=True)
                current=self.store._read(jid)
                if current is None or current['status'] in ('cancelled','expired'):shutil.rmtree(directory,ignore_errors=True)
                self.state['jobs_done']+=1
