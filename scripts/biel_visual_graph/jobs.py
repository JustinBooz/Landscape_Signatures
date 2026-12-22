"""Upload jobs of the visual-graph service: a persistent job store (atomic state files) and the worker manager that feeds the teacher worker.

States: queued -> running -> complete | unsupported | failed; cancelled (by the owner); expired (after retention; a small tombstone answers
later polls). An upload is addressed by an unguessable id (192 bits) AND a separate key returned once at creation (only its sha256 is
stored); every access needs both, so job ids never leak results. Uploads never enter the reference index, a fit or another job.
Recovery: a job found 'running' at start goes back to 'queued' (results are published atomically only on completion, so no partial
success is ever returned). Bounds: queue length, bytes per upload, job wall time, queue wait, retention; the folder of a job is deleted on
expiry or cancellation."""
import hashlib, hmac, json, os, secrets, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path

ATTENTION_PY = '/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python'
WORKER = Path(__file__).with_name('teacher_worker.py')
TERMINAL = ('complete', 'unsupported', 'failed', 'cancelled', 'expired')


def _h(key): return hashlib.sha256(key.encode()).hexdigest()


class JobStore:
    def __init__(self, root, retention_s=24 * 3600, tombstone_s=7 * 24 * 3600, queue_max=8, max_bytes=20 * 2 ** 20):
        self.root = Path(root); (self.root / 'jobs').mkdir(parents=True, exist_ok=True); (self.root / 'tombstones').mkdir(exist_ok=True)
        self.retention_s, self.tombstone_s, self.queue_max, self.max_bytes = retention_s, tombstone_s, queue_max, max_bytes; self.lock = threading.RLock(); self.cv = threading.Condition(self.lock)
        self.recover()

    def dir(self, jid): return self.root / 'jobs' / jid

    def _write(self, st):
        st['updated'] = time.time(); p = self.dir(st['id']) / 'state.json'; tmp = p.with_name(f'state.tmp{os.getpid()}.{threading.get_ident()}')
        tmp.write_text(json.dumps(st)); os.replace(tmp, p)

    def _read(self, jid):
        p = self.dir(jid) / 'state.json'
        if not p.exists():
            t = self.root / 'tombstones' / f'{jid}.json'
            return json.loads(t.read_text()) if t.exists() else None
        return json.loads(p.read_text())

    def recover(self):
        with self.lock:
            for d in (self.root / 'jobs').iterdir():
                p = d / 'state.json'
                if not p.exists(): shutil.rmtree(d, ignore_errors=True); continue
                st = json.loads(p.read_text())
                if st['status'] == 'running':
                    st.update(status='queued', note='recovered after a service restart; re-analysed from the stored upload'); st['events'].append(dict(t=time.time(), status='queued', detail='recovered after a service restart')); self._write(st)

    def queued(self):
        out = []
        for d in (self.root / 'jobs').iterdir():
            p = d / 'state.json'
            if p.exists():
                st = json.loads(p.read_text())
                if st['status'] == 'queued': out.append(st)
        return sorted(out, key=lambda s: s['created'])

    def create(self, data, info):
        with self.lock:
            if len(data) > self.max_bytes: raise ValueError('too_large')
            if len(self.queued()) >= self.queue_max: raise OverflowError('queue_full')
            jid, key = secrets.token_urlsafe(24), secrets.token_urlsafe(24); d = self.dir(jid); d.mkdir(parents=True)
            (d / 'upload.bin').write_bytes(data); now = time.time()
            st = dict(id=jid, key_sha256=_h(key), status='queued', created=now, expires=now + self.retention_s, bytes=len(data), input=info, events=[dict(t=now, status='queued')])
            self._write(st); self.cv.notify_all(); return jid, key

    def get(self, jid, key):
        if not jid or not key or len(jid) > 64: return None
        st = self._read(jid)
        if st is None or not hmac.compare_digest(st.get('key_sha256', ''), _h(key)): return None
        return st

    def update(self, jid, **kw):
        with self.lock:
            st = self._read(jid)
            if st is None or st['status'] in ('cancelled', 'expired'): return None
            ev = kw.pop('event', None); st.update(kw)
            if 'status' in kw: st['events'].append(dict(t=time.time(), status=kw['status'], **({} if ev is None else dict(detail=ev))))
            self._write(st); return st

    def cancel(self, jid, key):
        with self.lock:
            st = self.get(jid, key)
            if st is None: return None
            if st['status'] in TERMINAL and st['status'] != 'complete': return st
            st.update(status='cancelled'); st['events'].append(dict(t=time.time(), status='cancelled')); self._tombstone(st); return st

    def _tombstone(self, st):
        t = dict(id=st['id'], key_sha256=st['key_sha256'], status=st['status'], created=st['created'], ended=time.time(), purge_after=time.time() + self.tombstone_s)
        (self.root / 'tombstones' / f"{st['id']}.json").write_text(json.dumps(t)); shutil.rmtree(self.dir(st['id']), ignore_errors=True)

    def sweep(self):
        now = time.time(); n = 0
        with self.lock:
            for d in list((self.root / 'jobs').iterdir()):
                p = d / 'state.json'
                if p.exists():
                    st = json.loads(p.read_text())
                    if st['expires'] < now and st['status'] != 'running': st['status'] = 'expired'; self._tombstone(st); n += 1
            for t in list((self.root / 'tombstones').iterdir()):
                try:
                    if json.loads(t.read_text()).get('purge_after', 0) < now: t.unlink()
                except ValueError: t.unlink()
        return n

    def usage_bytes(self): return sum(f.stat().st_size for f in (self.root / 'jobs').rglob('*') if f.is_file())


class WorkerManager(threading.Thread):
    """Feeds queued jobs to one teacher worker process at a time; the worker admits a card itself and exits after its idle linger."""
    def __init__(self, store, analyse, cards='1', linger=90.0, job_timeout=180.0, queue_timeout=600.0, refusal_backoff=30.0, log=print, python=ATTENTION_PY, worker=WORKER):
        super().__init__(daemon=True); self.store, self.analyse, self.cards, self.linger, self.worker = store, analyse, cards, linger, Path(worker)
        self.job_timeout, self.queue_timeout, self.backoff, self.log, self.python = job_timeout, queue_timeout, refusal_backoff, log, python
        self.proc = None; self.state = dict(worker='stopped', card=None, last_refusal=None, started=None, jobs_done=0); self.stop_flag = False; self.ledger = []

    def _spawn(self):
        env = dict(os.environ, OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1'); env.pop('CUDA_VISIBLE_DEVICES', None)
        self.proc = subprocess.Popen([self.python, str(self.worker), '--cards', self.cards, '--linger', str(self.linger)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.store.root / 'worker.stderr.log', 'ab'), text=True, bufsize=1, env=env)
        self.state.update(worker='starting', started=time.time()); line = self._readline(300.0)
        if line is None: self._kill(); return dict(event='no_answer')
        msg = json.loads(line)
        if msg.get('event') == 'ready': self.state.update(worker='ready', card=msg['card']); self.ledger.append(dict(start=self.state['started'], card=dict(index=msg['card'].get('index'), name=msg['card'].get('name')), load_seconds=msg['load_seconds']))
        else: self.proc.wait(timeout=30); self.proc = None; self.state.update(worker='stopped', last_refusal=dict(t=time.time(), **msg))
        return msg

    def _readline(self, timeout):
        import select
        r, _, _ = select.select([self.proc.stdout], [], [], timeout)
        return self.proc.stdout.readline() if r else None

    def _kill(self):
        if self.proc is not None:
            try: self.proc.kill(); self.proc.wait(timeout=30)
            except Exception: pass
        self.proc = None; self.state['worker'] = 'stopped'; self._close_ledger()

    def _close_ledger(self):
        """Card-use ledger: one JSON line per worker lifetime (card, start, end, seconds) appended to <jobs root>/gpu_ledger.jsonl."""
        if self.ledger and 'end' not in self.ledger[-1]:
            e = self.ledger[-1]; e['end'] = time.time(); e['seconds'] = round(e['end'] - e['start'], 1)
            with open(self.store.root / 'gpu_ledger.jsonl', 'a') as f: f.write(json.dumps(e) + '\n')

    def run(self):
        while not self.stop_flag:
            try: self._tick()
            except Exception: self.log('worker manager error: ' + traceback.format_exc()[-1500:]); time.sleep(5)

    def _tick(self):
        with self.store.cv: q = self.store.queued()
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None; self.state['worker'] = 'stopped'; self._close_ledger()
        if not q:
            with self.store.cv: self.store.cv.wait(timeout=2.0)
            return
        now = time.time()
        for st in q:
            if now - st['created'] > self.queue_timeout:
                self.store.update(st['id'], status='failed', error=dict(code='no_card_admitted', message='no card could be admitted within the queue timeout (a national job or another owner holds both cards, or memory is short)', recovery='submit again later'), event='queue timeout')
        q = [s for s in q if now - s['created'] <= self.queue_timeout]
        if not q: return
        if self.proc is None:
            lr = self.state.get('last_refusal')
            if lr and now - lr['t'] < self.backoff: time.sleep(1.0); return
            msg = self._spawn()
            if msg.get('event') != 'ready':
                for s in q: self.store.update(s['id'], waiting=dict(reason=msg.get('reasons') or msg.get('error') or msg.get('event'), since=now))
                return
        st = q[0]; d = self.store.dir(st['id'])
        if self.store.update(st['id'], status='running', waiting=None) is None: return
        line = json.dumps(dict(job=st['id'], kind='upload', input=str(d / 'upload.bin'), out=str(d / 'work'))) + '\n'
        try: self.proc.stdin.write(line); self.proc.stdin.flush()
        except (BrokenPipeError, OSError): self._kill(); self.store.update(st['id'], status='queued', event='worker exited before the job; requeued'); return
        t0 = time.time(); ans = self._readline(self.job_timeout)
        if ans is None: self._kill(); self.store.update(st['id'], status='failed', error=dict(code='timeout', message=f'analysis exceeded {self.job_timeout:.0f} s', recovery='submit again; report if it repeats')); return
        if not ans.strip():   # EOF: the worker exited during the job (crash or card loss); one retry from the stored upload, then fail
            self._kill(); n = int(st.get('attempts', 0)) + 1
            if n < 2: self.store.update(st['id'], status='queued', attempts=n, event='worker exited during analysis; retried')
            else: self.store.update(st['id'], status='failed', attempts=n, error=dict(code='worker_exited', message='the analysis worker exited twice during this job', recovery='submit again later; report the job id if it repeats'))
            return
        try: msg = json.loads(ans)
        except ValueError: self._kill(); self.store.update(st['id'], status='failed', error=dict(code='worker_protocol', message='unreadable worker answer', recovery='report the job id')); return
        if msg.get('status') == 'complete':
            try:
                summary = self.analyse(st['id'], d / 'work'); self.store.update(st['id'], status='complete', result=summary, timings=dict(worker_seconds=msg.get('seconds'), teacher_seconds=msg.get('teacher_seconds'), queue_seconds=round(t0 - st['created'], 3), post_seconds=round(time.time() - t0 - (msg.get('seconds') or 0), 3)))
            except Exception as e:
                self.store.update(st['id'], status='failed', error=dict(code='analysis_error', message=f'{type(e).__name__}: {e}', recovery='report this job id'), trace=traceback.format_exc()[-1500:])
        elif msg.get('status') == 'unsupported':
            self.store.update(st['id'], status='unsupported', error=dict(code=msg.get('code'), message=msg.get('message'), recovery='upload a different photograph (an outdoor landscape view; see the analysis contract)'))
        else:
            self.store.update(st['id'], status='failed', error=dict(code=msg.get('code', 'worker_error'), message=msg.get('message'), recovery='submit again; report if it repeats'))
        (d / 'upload.bin').unlink(missing_ok=True)
        cur = self.store._read(st['id'])
        if cur is None or cur['status'] in ('cancelled', 'expired'): shutil.rmtree(d, ignore_errors=True)   # cancelled while running: nothing is kept
        self.state['jobs_done'] += 1
