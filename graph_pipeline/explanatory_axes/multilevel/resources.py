"""Explicit resumable engineering tranche; never evidence of absent structure.

Tranche charges explicitly timed units (local residual fitting, caption association; unchanged). Session is the one
shared accounting context of a geographic stage (solver repair 2026-10-05, v2/multilevel_geographic_solver_repair_20261005.md
"Effective budget and recovery"): it accrues all wall time from open to close on one monotonic clock, persists it
periodically (heartbeat, cooperative checks) and at interruption, failure or exit, never resets on restart (the record
keeps the cumulative seconds of every session), is shared by nested users of one record in a process (no double
charging), and raises the resumable BudgetInterrupted from checks at chunk / iteration boundaries inside solves."""
import atexit,contextlib,fcntl,json,os,socket,threading,time,shutil
from pathlib import Path
from .store import atomic_json,StageRefused

class Boundary(StageRefused):pass

class BudgetInterrupted(Boundary):
    """A resumable stop (time tranche, storage reserve or stop request) at a cooperative check: completed work is
    checkpointed and charged; never a numerical failure or evidence against geographic structure. `started` is False when
    the check preceded any new work of the unit (the caller records it as unsearched)."""
    def __init__(self,reason,where=None,used=None,limit=None,env='MLAXES_GEO_HOURS',checkpoint=None):
        self.reason,self.where,self.used,self.limit,self.checkpoint,self.started=reason,where,used,limit,checkpoint,True
        super().__init__(f'geographic budget interrupted ({reason}) at {where or "a checkpoint boundary"}'
                         +(f' after {used:.0f} of {limit:.0f} s' if used is not None and limit is not None else '')
                         +f'; resumable: increase {env} to the desired cumulative total and rerun')

class Tranche:
    def __init__(self,path,storage,env='MLAXES_GEO_HOURS',scope='geographic fitting'):
        self.path=Path(path);self.storage=Path(storage)
        self.record=json.loads(self.path.read_text()) if self.path.exists() else dict(seconds=0.,events=[])
        self.limit=float(os.environ.get(env,'12'))*3600
        self.record.update(limit_seconds=self.limit,scope=scope+' engineering tranche',
            continuation=f'Increase {env} to the desired cumulative total and resume; completed fits are reused')
        atomic_json(self.path,self.record)
        self.clock=time.monotonic();self.charged=float(self.record['seconds'])
    def check(self,reserve_fraction=0.):
        if self.path.exists():self.record=json.loads(self.path.read_text())
        # Include the currently running unit. Nested tranches may already have
        # charged part of that wall time, which must not be counted twice.
        current=max(0.,time.monotonic()-self.clock-(self.record['seconds']-self.charged))
        if self.record['seconds']+current>=self.limit*(1-reserve_fraction):
            raise Boundary('geographic compute tranche boundary; remaining combinations unsearched')
        if shutil.disk_usage(self.storage).free<64*2**30:
            raise Boundary('geographic storage boundary: less than 64 GiB reserve')
    def charge(self,label,seconds,status):
        if self.path.exists():self.record=json.loads(self.path.read_text())
        self.record['seconds']+=seconds
        self.record['events'].append(dict(label=label,seconds=seconds,status=status,time=time.time()))
        atomic_json(self.path,self.record)
        self.clock=time.monotonic();self.charged=float(self.record['seconds'])

_OPEN={}

def open_session(path,storage,env='MLAXES_GEO_HOURS',scope='geographic fitting',**kw):
    """The Session of a resources record in this process: a new one, or the open one with one more user (nested stages
    share one accrual stream). Every open is matched by one close()."""
    key=str(Path(path).resolve())
    s=_OPEN.get(key)
    if s is None or s.closed:
        s=_OPEN[key]=Session(path,storage,env,scope,**kw)
    else:s.users+=1
    return s

def _alive(pid):
    try:os.kill(int(pid),0)
    except ProcessLookupError:return False
    except Exception:return True
    return True

class Session:
    """Continuous accrual of one process on a resources record (format of Tranche, plus `sessions`). check() is O(1)
    between flushes (every `every_s` of the clock); a daemon heartbeat flushes every `heartbeat_s` (None: off), so a
    killed process loses at most that much; close / atexit flush the remainder with the exit status. Units only
    attribute time (events); they never add to the accrued seconds, so nesting cannot double charge."""
    def __init__(self,path,storage,env='MLAXES_GEO_HOURS',scope='geographic fitting',limit_seconds=None,
                 clock=time.monotonic,heartbeat_s=60.,reserve_bytes=64*2**30,every_s=30.):
        self.path,self.env,self.clock=Path(path),env,clock
        self.storage=[Path(p) for p in (storage if isinstance(storage,(list,tuple)) else [storage])]
        self.limit=float(limit_seconds) if limit_seconds is not None else float(os.environ.get(env,'12'))*3600
        self.reserve_bytes,self.every_s=int(reserve_bytes),float(every_s)
        self.users,self.closed,self.stop_requested=1,False,False
        self.host,self.id=socket.gethostname(),f'{socket.gethostname()}:{os.getpid()}:{time.time():.6f}'
        self._lock=threading.RLock();self._units=[]
        with self._locked() as rec:
            for s in rec['sessions']:
                if s.get('status')=='open' and s.get('host')==self.host and not _alive(s.get('pid')):
                    s['status']='presumed_dead'          # its time was persisted by its heartbeat
            rec.update(limit_seconds=self.limit,scope=scope+' engineering tranche',
                continuation=f'Increase {env} to the desired cumulative total and resume; completed fits, statistics and fit states are reused')
            rec.setdefault('limit_history',[]).append(dict(limit_seconds=self.limit,time=time.time(),session=self.id))
            rec['sessions'].append(dict(id=self.id,host=self.host,pid=os.getpid(),opened=time.time(),seconds=0.,status='open'))
            self._persisted=float(rec['seconds']);self.record=rec
        self._last=self._flushed=clock()
        self._stop=threading.Event();self._beat=None
        if heartbeat_s:
            def beat():
                while not self._stop.wait(float(heartbeat_s)):
                    try:self.flush()
                    except Exception:pass
            self._beat=threading.Thread(target=beat,name='budget-heartbeat',daemon=True);self._beat.start()
        atexit.register(self._atexit)

    @contextlib.contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with open(self.path.with_name(self.path.name+'.lock'),'a') as fh:
            fcntl.flock(fh,fcntl.LOCK_EX)
            try:
                rec=json.loads(self.path.read_text()) if self.path.exists() else {}
                rec.setdefault('seconds',0.);rec.setdefault('events',[]);rec.setdefault('sessions',[])
                yield rec
                atomic_json(self.path,rec)
            finally:fcntl.flock(fh,fcntl.LOCK_UN)

    def flush(self,event=None,status=None):
        """Add the time since the last flush to the record (all sessions) and to this session's row, under the file lock."""
        with self._lock:
            now=self.clock();dt=max(0.,now-self._last)
            with self._locked() as rec:
                rec['seconds']=float(rec['seconds'])+dt
                for s in rec['sessions']:
                    if s.get('id')==self.id:
                        s['seconds']=float(s['seconds'])+dt
                        if status:s['status']=status
                if event is not None:rec['events'].append(event)
                self._persisted=float(rec['seconds']);self.record=rec
            self._last=self._flushed=now

    def used(self):
        with self._lock:return self._persisted+max(0.,self.clock()-self._last)

    def remaining(self):
        return self.limit-self.used()

    def request_stop(self):
        self.stop_requested=True

    def check(self,reserve=None,need_seconds=0.):
        """Cooperative boundary test: BudgetInterrupted (after persisting the time) when the cumulative seconds plus
        `need_seconds` reach limit * (1 - reserve) (reserve explicit, else the innermost open unit's), the storage reserve
        is short, or a stop was requested."""
        if self.clock()-self._flushed>=self.every_s:self.flush()
        r=float(reserve) if reserve is not None else (self._units[-1][1] if self._units else 0.)
        where=self._units[-1][0]['label'] if self._units else None
        used=self.used()
        if self.stop_requested:self._interrupt('stop',where,used)
        if used+float(need_seconds)>=self.limit*(1.-r):self._interrupt('time',where,used)
        if self.reserve_bytes and any(p.exists() and shutil.disk_usage(p).free<self.reserve_bytes for p in self.storage):
            self._interrupt('storage',where,used)

    def _interrupt(self,reason,where,used):
        self.flush(event=dict(label=where,kind='interruption',reason=reason,used=used,limit=self.limit,time=time.time()))
        raise BudgetInterrupted(reason,where,used,self.limit,self.env)

    @contextlib.contextmanager
    def unit(self,label,reserve=0.,**fields):
        """Attribute time to a labelled unit (an event; nested units overlap their parent). The caller sets u['status'];
        otherwise 'completed', 'budget_interrupted' on a BudgetInterrupted, 'failed:<Type>' on another exception."""
        u=dict(fields,label=label,status=None,started=time.time());t0=self.clock()
        self._units.append((u,float(reserve)))
        try:
            yield u
            if u['status'] is None:u['status']='completed'
        except BudgetInterrupted:
            u['status']=u['status'] or 'budget_interrupted';raise
        except BaseException as error:
            u['status']=f'failed:{type(error).__name__}';raise
        finally:
            self._units.pop();u['seconds']=self.clock()-t0
            self.flush(event=u)

    def close(self,status='closed'):
        self.users-=1
        if self.users>0 or self.closed:return
        self.closed=True;self._stop.set()
        if self._beat is not None:self._beat.join(timeout=5)
        self.flush(status=status)
        _OPEN.pop(str(self.path.resolve()),None)

    def _atexit(self):
        if not self.closed:
            try:self.flush(status='exited')
            except Exception:pass
