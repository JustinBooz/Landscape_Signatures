#!/usr/bin/env python3
"""Isolated, resumable Zug metadata and original-imagery acquisition.

No WSL categories are sent to providers: discovery uses the polygon footprint only.
All dates are retained. The candidate inventory is distinct from model eligibility.
Example (run with baukultur_vpr):
  acquisition.py --aoi AOI.gpkg --stage inventory --providers apple,mapillary,google
  acquisition.py --aoi AOI.gpkg --stage fetch --providers mapillary --limit 100
Same command resumes; request failures remain explicit, and completed bytes are hashed.
"""
import argparse
import dataclasses
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit, urljoin

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK = REPO / 'v2_data/zug_wsl_20261102'
DEFAULT_BULK = Path('/media/jubooz/Data_2/zug_wsl_20261102')
SCHEMA = 'zug-acquisition-v1'
RUNTIME_CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SECRET_KEYS = {'access_token', 'api_key', 'accesskey', 'sid', 'token'}


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(data): return hashlib.sha256(data).hexdigest()
def dumps(value): return json.dumps(clean(value), sort_keys=True, default=serial, allow_nan=False)
def clean(x):
    if dataclasses.is_dataclass(x): return clean(dataclasses.asdict(x))
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x): return None
    return x
def capture_date(x):
    if x is None: return None
    if hasattr(x,'year') and hasattr(x,'month') and not hasattr(x,'isoformat'):
        return f'{x.year:04d}-{x.month:02d}'
    if isinstance(x,(int,float)) or (isinstance(x,str) and x.isdigit() and len(x)==13):
        v=float(x)
        if v>100000000000: return dt.datetime.fromtimestamp(v/1000,dt.timezone.utc).isoformat()
    return x.isoformat() if hasattr(x,'isoformat') else str(x)

def google_record(pano):
    """Keep own source fields without recursively expanding cyclic panorama links.

    The authenticated HTTP body retains the complete provider response. Linked
    panoramas below keep exact identity/position/date; each independently acquired
    panorama has its own source record rather than a recursive object graph.
    """
    def convert(value, top=False):
        if dataclasses.is_dataclass(value):
            if not top and type(value).__name__=='StreetViewPanorama':
                return dict(id=str(value.id),lat=value.lat,lon=value.lon,
                            date=capture_date(getattr(value,'date',None)),record_reference=True)
            return {f.name:convert(getattr(value,f.name)) for f in dataclasses.fields(value)}
        if isinstance(value,dict): return {k:convert(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)): return [convert(v) for v in value]
        if hasattr(value,'tolist'): return value.tolist()
        return value
    return convert(pano,top=True)

def google_tiles(pano,zoom):
    """Current project-pinned streetlevel0.12.13 tile route (not obsolete cbk0).

    Matches v2_data/engineering/streetlevel_0_12_13_20261016/
    streetlevel/streetview/streetview.py:_generate_tile_list exactly.
    """
    from streetlevel.dataclasses import Tile
    size=pano.image_sizes[zoom]
    return [Tile(x,y,'https://streetviewpixels-pa.googleapis.com/v1/tile?'+urlencode(
                dict(cb_client='maps_sv.tactile',panoid=pano.id,x=x,y=y,zoom=zoom)))
            for x in range(math.ceil(size.x/pano.tile_size.x))
            for y in range(math.ceil(size.y/pano.tile_size.y))]
def serial(x):
    if dataclasses.is_dataclass(x): return dataclasses.asdict(x)
    if hasattr(x, 'isoformat'): return x.isoformat()
    if hasattr(x, 'item'): return x.item()
    if hasattr(x, 'value'): return x.value
    return str(x)
def atomic(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
def safe_url(url):
    u = urlsplit(url)
    q = [(k, '<credential>' if k.lower() in SECRET_KEYS or k.lower().startswith(('signature','x-amz-')) else v) for k,v in parse_qsl(u.query, keep_blank_values=True)]
    return urlunsplit((u.scheme,u.netloc,u.path,urlencode(q),''))
def log(message): print(f'[{now()}] {message}', flush=True)


def spatial_download_order(rows):
    """Try untouched candidates before retries, breadth first within each state."""
    rounds={}; ordered=[]
    active=[r for r in rows if r['status'] in ('candidate','failed')]
    for row in sorted(active,key=lambda r:digest((r['provider']+':'+r['provider_id']).encode())):
        priority=0 if row['status']=='candidate' else 1
        cell=(priority,int(math.floor(row['e']/500)),int(math.floor(row['n']/500)))
        position=rounds.get(cell,0); rounds[cell]=position+1
        ordered.append((priority,position,digest((row['provider']+':'+row['provider_id']).encode()),row))
    return [r for _,_,_,r in sorted(ordered,key=lambda t:t[:3])]


class Stop(RuntimeError): pass
class Deferred(Stop): pass
class Excluded(RuntimeError): pass


class Session:
    """requests-compatible serial transport: durable reservations, byte caps and cache.

    A failed/in-flight request consumes its full response allowance on resume.
    HTTP redirects are refused, so SDK calls cannot hide additional requests.
    URL secrets are removed from stored request identities and exception messages.
    """
    def __init__(self, db, bulk, args):
        import requests
        self.db, self.bulk, self.args = db, Path(bulk), args
        self.headers = {'User-Agent': 'SwissLandscapeSignatures-Zug-research/1.0'}
        self.client = requests.Session(); self.last = 0.0; self.last_path = None
        self.context = 'metadata'; self.provider = None
        self.db.execute('create table if not exists application_errors(key text,attempt integer,reason text,created text,primary key(key,attempt))')
        self.db.execute('create table if not exists cooldown_events(provider text,not_before real,reason text,created text,request_key text,attempt integer)')
        self.db.commit()
        self.budget_attempts, self.budget_bytes = self.db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
        self.migrate_legacy_cooldown()

    def migrate_legacy_cooldown(self):
        """Retain the old global value as evidence; only its origin may defer."""
        legacy=self.db.execute("select value from state where key='not_before'").fetchone()
        if not legacy or self.db.execute("select 1 from state where key='legacy_cooldown_migration'").fetchone(): return
        until=float(legacy[0]); expired=until<=time.time()
        origin=self.db.execute("select provider,created from requests where status=429 or status>=500 order by created desc limit 1").fetchone()
        evidence=dict(legacy_not_before=until,expired_at_migration=expired,written=now(),
                      inferred_provider=origin['provider'] if origin else None,
                      origin_request_created=origin['created'] if origin else None,
                      action='expired_retained_audit_only' if expired else 'assigned_to_origin_provider')
        if not expired:
            if not origin or not origin['provider']: raise Stop('Active legacy cooldown lacks provider provenance; refusing an unsafe migration')
            self.set_cooldown(until-time.time(),'migrated legacy global cooldown',provider=origin['provider'])
        self.db.execute("insert into state values('legacy_cooldown_migration',?)",(dumps(evidence),)); self.db.commit()

    def set_cooldown(self,seconds,reason,provider=None,request_key=None,attempt=None):
        provider=provider or self.provider or 'unknown'; key='not_before:'+provider
        old=self.db.execute('select value from state where key=?',(key,)).fetchone()
        until=max(float(old[0]) if old else 0,time.time()+max(0,float(seconds)))
        self.db.execute('insert or replace into state values(?,?)',(key,str(until)))
        self.db.execute('insert into cooldown_events values(?,?,?,?,?,?)',(provider,until,reason,now(),request_key,attempt)); self.db.commit()
        return until

    def invalidate_response(self, response, reason, retry_after_s=0):
        """Reject HTTP-200 application failures without deleting their evidence."""
        key, attempt = response._zug_request_key, response._zug_attempt
        self.db.execute('insert or ignore into application_errors values(?,?,?,?)',
                        (key, attempt, str(reason)[:160], now()))
        if retry_after_s:
            self.set_cooldown(retry_after_s,reason,provider=getattr(response,'_zug_provider',self.provider),request_key=key,attempt=attempt)
        self.db.commit()

    def get(self, url, **kw):
        import requests
        params = kw.pop('params', None)
        if params:
            u = urlsplit(url); url = urlunsplit((u.scheme,u.netloc,u.path,urlencode(parse_qsl(u.query)+list(params.items())),''))
        clean = safe_url(url)
        # Apple tile coordinates live in headers, not the URL.
        headers = {**self.headers, **(kw.pop('headers', None) or {})}
        identity_headers = {k:v for k,v in headers.items() if k.lower().startswith('maps-tile-')}
        key = digest(dumps([self.context, clean, identity_headers]).encode())
        row = self.db.execute('select * from requests where key=? order by attempt desc limit 1',(key,)).fetchone()
        rejected = row and self.db.execute('select 1 from application_errors where key=? and attempt=?', (key, row['attempt'])).fetchone()
        if row and row['status'] == 200 and not rejected:
            path = self.bulk / row['path']
            if not path.is_file() or digest(path.read_bytes()) != row['sha256']: raise Stop('Cached HTTP body missing or corrupt; refusing silent reuse')
            self.last_path = path
            r = requests.Response(); r.status_code = 200; r._content = path.read_bytes(); r.headers.update(json.loads(row['headers'])); r.url = clean
            r._zug_request_key, r._zug_attempt = key, row['attempt']
            r._zug_provider=row['provider']
            return r
        attempts = int(row['attempt']) if row else 0
        if attempts >= self.args.retries: raise RuntimeError('Request retry ceiling reached')
        if row and row['status'] in (401,403): raise Stop(f'{self.provider}: provider denied access; stopped')
        limit = int(self.args.response_mib * 2**20)
        n, spent = self.budget_attempts, self.budget_bytes
        if n >= self.args.max_requests or spent + limit > self.args.max_gib * 2**30: raise Stop('Persistent request/byte ceiling reached; completed files remain resumable')
        if shutil.disk_usage(self.bulk).free < (self.args.min_free_gib * 2**30 + limit): raise Stop('Disk free-space floor reached')
        cooldown = self.db.execute('select value from state where key=?',('not_before:'+(self.provider or 'unknown'),)).fetchone()
        remaining=(float(cooldown[0])-time.time()) if cooldown else 0
        if remaining>0: raise Deferred(f'{self.provider}: provider cooldown active for {remaining:.0f}s; retry after expiry')
        interval=max(1/self.args.rps,2.0 if self.provider=='flickr' else 1.0 if self.provider=='commons' else 0.0)
        wait = self.last + interval - time.time()
        if wait > 0: time.sleep(wait)
        attempt = attempts + 1
        self.db.execute('insert into requests(key,attempt,url,status,charged_bytes,created,provider) values(?,?,?,0,?,?,?)',(key,attempt,clean,limit,now(),self.provider)); self.db.commit()
        self.budget_attempts += 1; self.budget_bytes += limit
        self.last = time.time()
        try:
            r = self.client.get(url,headers=headers,timeout=(10,45),stream=True,allow_redirects=False)
            parts=[]; size=0
            for part in r.iter_content(1024*256):
                size += len(part)
                if size > limit: raise Stop('HTTP response exceeded byte ceiling')
                parts.append(part)
            data=b''.join(parts)
            if r.status_code == 429 or r.status_code >= 500:
                retry = r.headers.get('Retry-After','60')
                try: seconds=float(retry)
                except ValueError:
                    from email.utils import parsedate_to_datetime
                    try: seconds=max(60,parsedate_to_datetime(retry).timestamp()-time.time())
                    except Exception: seconds=60
                self.set_cooldown(seconds,f'HTTP {r.status_code}',request_key=key,attempt=attempt)
            rel=Path('http')/key[:2]/(key+f'.attempt{attempt}.bin')
            if r.status_code == 200: atomic(self.bulk/rel,data)
            # Only non-secret response headers needed by parsers are persisted.
            hs={k:v for k,v in r.headers.items() if k.lower() in ('etag','content-type','last-modified','retry-after')}
            self.db.execute('update requests set status=?,charged_bytes=?,path=?,sha256=?,headers=? where key=? and attempt=?',(r.status_code,size,str(rel) if r.status_code==200 else None,digest(data),dumps(hs),key,attempt)); self.db.commit()
            self.budget_bytes += size - limit
            if r.status_code in (401,403): raise Stop(f'{self.provider}: HTTP {r.status_code}, access denied')
            if r.status_code==429 or r.status_code>=500: raise Deferred(f'{self.provider}: HTTP {r.status_code}; provider cooldown recorded')
            if r.status_code != 200: raise RuntimeError(f'HTTP {r.status_code}')
            self.last_path=self.bulk/rel; r._content=data; r._content_consumed=True; r.url=clean
            r._zug_request_key, r._zug_attempt = key, attempt
            r._zug_provider=self.provider
            return r
        except requests.RequestException as ex:
            raise RuntimeError(f'HTTP transport {type(ex).__name__}') from None


class Acquisition:
    def __init__(self,args):
        import geopandas as gpd
        from pyproj import Transformer
        self.args=args; self.work=Path(args.work); self.bulk=Path(args.bulk)
        self.work.mkdir(parents=True,exist_ok=True); self.bulk.mkdir(parents=True,exist_ok=True)
        # One owner per work root, including inventory vs fetch.
        import fcntl
        self.lock=(self.work/'acquisition.lock').open('a')
        try: fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise Stop('Another acquisition process owns this work root')
        frame=gpd.read_file(args.aoi,layer=args.aoi_layer) if args.aoi_layer else gpd.read_file(args.aoi)
        if frame.crs is None: raise Stop('AOI CRS is missing')
        frame=frame.to_crs(2056); self.geom=frame.geometry.union_all() if hasattr(frame.geometry,'union_all') else frame.geometry.unary_union
        if self.geom.is_empty or not self.geom.is_valid: raise Stop('AOI is empty or invalid')
        self.to_lv95=Transformer.from_crs(4326,2056,always_xy=True)
        self.wgs=gpd.GeoSeries([self.geom],crs=2056).to_crs(4326).iloc[0]
        from shapely.prepared import prep
        self.prepared=prep(self.geom); self.prepared_wgs=prep(self.wgs)
        contract=dict(schema=SCHEMA,aoi_sha256=digest(self.geom.wkb),bulk=str(self.bulk.resolve()),capture_dates='all',min_free_gib=args.min_free_gib)
        cp=self.work/'acquisition_contract.json'
        if cp.exists() and json.loads(cp.read_text())!=contract:
            self.lock.close(); raise Stop('AOI/root contract changed; choose a new work root')
        if not cp.exists(): atomic(cp,dumps(contract).encode())
        self.db=sqlite3.connect(self.work/'acquisition.sqlite'); self.db.row_factory=sqlite3.Row
        self.db.executescript('''
          create table if not exists state(key text primary key,value text);
          create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));
          create table if not exists tiles(provider text,key text,status text,count integer,error text,primary key(provider,key));
          create table if not exists candidates(provider text,provider_id text,lon real,lat real,e real,n real,captured_at text,sequence_id text,is_pano integer,metadata text,held integer default 0,status text default 'candidate',error text,primary key(provider,provider_id));
          create table if not exists assets(provider text,provider_id text,part text,path text,sha256 text,bytes integer,primary key(provider,provider_id,part));
          create table if not exists source_records(provider text,provider_id text,sha256 text,metadata text,created text,primary key(provider,provider_id,sha256));
          create index if not exists idx_candidates_provider_held_status on candidates(provider,held,status);
        ''')
        self.session=Session(self.db,self.bulk,args)
        self.held=set(); self.held_loaded=bool(args.held); self.held_catalogue_path=None; self.held_catalogue_sha256=None
        if args.held:
            import pandas as pd
            h=pd.read_parquet(args.held)
            self.held_catalogue_path=str(Path(args.held).resolve())
            hs=hashlib.sha256()
            with Path(args.held).open('rb') as hf:
                for chunk in iter(lambda:hf.read(1024*1024),b''): hs.update(chunk)
            self.held_catalogue_sha256=hs.hexdigest()
            src='provider' if 'provider' in h else 'source'; ident='provider_id' if 'provider_id' in h else 'source_id'
            self.held={(family(s),str(i)) for s,i in zip(h[src],h[ident]) if i is not None}
            # Inventory may precede the local held-corpus scan; reconcile without new HTTP.
            updates=[]
            for r in self.db.execute('select provider,provider_id from candidates'):
                held=(r['provider'],r['provider_id']) in self.held or (r['provider']=='apple' and ('apple',r['provider_id'].split('_')[0]) in self.held)
                updates.append((int(held),r['provider'],r['provider_id']))
            self.db.executemany('update candidates set held=? where provider=? and provider_id=?',updates); self.db.commit()
        self.env={}
        if (REPO/'.env').exists():
            for line in (REPO/'.env').read_text().splitlines():
                if '=' in line and not line.lstrip().startswith('#'):
                    k,v=line.split('=',1); self.env[k.strip()]=v.strip().strip('"').strip("'")

    def admit(self,lon,lat):
        from shapely.geometry import Point
        if lon is None or lat is None or not math.isfinite(float(lon)) or not math.isfinite(float(lat)): return None
        e,n=self.to_lv95.transform(float(lon),float(lat))
        return (e,n) if self.prepared.covers(Point(e,n)) else None

    def add(self,provider,pid,lon,lat,meta,captured=None,sequence=None,pano=True):
        pos=self.admit(lon,lat)
        if pos is None: return False
        pid=str(pid); self.preserve_record(provider,pid,meta)
        held= (provider,pid) in self.held or (provider=='apple' and (provider,pid.split('_')[0]) in self.held)
        self.db.execute('''insert into candidates(provider,provider_id,lon,lat,e,n,captured_at,sequence_id,is_pano,metadata,held) values(?,?,?,?,?,?,?,?,?,?,?)
         on conflict(provider,provider_id) do update set metadata=case when candidates.status='downloaded' then candidates.metadata else excluded.metadata end,held=max(candidates.held,excluded.held)''',
         (provider,pid,float(lon),float(lat),*pos,capture_date(captured),str(sequence) if sequence else None,int(bool(pano)),dumps(meta),int(held)))
        return True

    def tiles(self,zoom):
        import mercantile
        from shapely.geometry import box
        return [t for t in mercantile.tiles(*self.wgs.bounds,zoom) if self.prepared_wgs.intersects(box(*mercantile.bounds(t)))]

    def discovery_state(self,provider,stage,status,planned,completed,attempted=0):
        value=dict(provider=provider,stage=stage,status=status,planned=planned,
                   completed=completed,complete=status=='complete',attempted_this_invocation=attempted,written=now())
        self.db.execute('insert or replace into state values(?,?)',(f'discovery:{provider}:{stage}',dumps(value))); self.db.commit()

    def inventory(self,provider):
        if provider in ('flickr','commons'): return self.supplement(provider)
        if provider not in ('apple','google','mapillary','panoramax'): raise Stop('Unsupported provider')
        if provider=='panoramax': return self.panoramax()
        self.session.context='metadata'; self.session.provider=provider
        if provider=='mapillary':
            token=self.env.get('MAPILLARY_TOKEN') or os.environ.get('MAPILLARY_TOKEN')
            if not token: raise Stop('MAPILLARY_TOKEN is absent')
        tiles=self.tiles(14 if provider=='mapillary' else 17)
        log(f'{provider}: {len(tiles)} intersecting coverage tiles')
        failures=[]; repeated_error=None; consecutive=0; attempted=0; limited=False
        prefix='14/%' if provider=='mapillary' else '17/%'
        def completed(): return self.db.execute("select count(*) from tiles where provider=? and key like ? and status='done'",(provider,prefix)).fetchone()[0]
        self.discovery_state(provider,'inventory','running',len(tiles),completed())
        for i,t in enumerate(tiles):
            key=f'{t.z}/{t.x}/{t.y}'
            old=self.db.execute('select status from tiles where provider=? and key=?',(provider,key)).fetchone()
            if old and old[0]=='done': continue
            if self.args.inventory_limit and attempted>=self.args.inventory_limit:
                limited=True; break
            attempted+=1
            count=0
            try:
                if provider=='apple':
                    from streetlevel import lookaround
                    tile=lookaround.get_coverage_tile(t.x,t.y,session=self.session)
                    for p in tile.panos: count+=self.add(provider,f'{p.id}_{p.build_id}',p.lon,p.lat,dataclasses.asdict(p),getattr(p,'date',None),pano=True)
                elif provider=='google':
                    from streetlevel import streetview
                    for p in streetview.get_coverage_tile(t.x,t.y,session=self.session): count+=self.add(provider,p.id,p.lon,p.lat,google_record(p),getattr(p,'date',None),pano=True)
                else:
                    response=self.session.get(f'https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{t.x}/{t.y}',params={'access_token':token})
                    for p in decode_mapillary(t.x,t.y,response.content): count+=self.add(provider,p['id'],p['lon'],p['lat'],p,p.get('captured_at'),p.get('sequence_id'),p.get('is_pano',False))
                self.db.execute('insert or replace into tiles values(?,?,?, ?,null)',(provider,key,'done',count)); self.db.commit()
                repeated_error=None; consecutive=0
            except Stop as ex:
                self.db.execute('insert or replace into tiles values(?,?,?,?,?)',(provider,key,'failed',count,safe_error(ex))); self.db.commit()
                self.discovery_state(provider,'inventory','deferred' if isinstance(ex,Deferred) else 'failed',len(tiles),completed(),attempted)
                self.export(); raise
            except Exception as ex:
                error=type(ex).__name__+': '+safe_error(ex)
                self.db.execute('insert or replace into tiles values(?,?,?,?,?)',(provider,key,'failed',count,error)); self.db.commit()
                failures.append((key,error)); consecutive=consecutive+1 if error==repeated_error else 1; repeated_error=error
                if len(failures)<=3: log(f'{provider} tile {key} failed: {error}')
                if consecutive>=5:
                    self.discovery_state(provider,'inventory','failed',len(tiles),completed(),attempted)
                    self.export(); raise Stop(f'{provider} inventory incomplete: five identical consecutive tile failures ({error})')
            if (i+1)%25==0: log(f'{provider}: {i+1}/{len(tiles)} tiles visited'); self.export()
        self.discovery_state(provider,'inventory','failed' if failures else 'partial_limit' if limited else 'complete',len(tiles),completed(),attempted)
        self.export()
        if failures: raise Stop(f'{provider} inventory incomplete: {len(failures)} failed tiles of {len(tiles)}; inspect tiles ledger and rerun')

    def history(self,provider):
        """Discover Google's own current/historical ID lists, keeping exact records.

        Each initial current-coverage capture is visited once. Historical discovery
        and image fetching remain separate; dates are never filtered.
        """
        if provider!='google': raise Stop('Historical enumeration is implemented for Google only')
        from streetlevel import streetview
        self.session.provider=provider; self.session.context='metadata'
        incomplete=self.db.execute("select count(*) from tiles where provider='google' and key like '17/%' and status!='done'").fetchone()[0]
        covered=self.db.execute("select count(*) from tiles where provider='google' and key like '17/%' and status='done'").fetchone()[0]
        expected=len(self.tiles(17))
        if incomplete or covered!=expected: raise Stop('Google historical inventory requires completed current coverage; current coverage is incomplete or absent')
        rows=self.db.execute("select * from candidates where provider='google' order by provider_id").fetchall()
        rows=[r for r in rows if not json.loads(r['metadata']).get('discovered_as_historical')]
        failures=[]; attempted=0; limited=False
        def completed(): return self.db.execute("select count(*) from tiles where provider='google' and key like 'history/%' and status='done'").fetchone()[0]
        self.discovery_state(provider,'history','running',len(rows),completed())
        for i,row in enumerate(rows):
            key='history/'+row['provider_id']
            old=self.db.execute('select status from tiles where provider=? and key=?',(provider,key)).fetchone()
            if old and old[0]=='done': continue
            if self.args.history_limit and attempted>=self.args.history_limit:
                limited=True; break
            attempted+=1
            meta=json.loads(row['metadata'])
            if meta.get('discovered_as_historical'): continue
            try:
                p=streetview.find_panorama_by_id(row['provider_id'],session=self.session)
                if p is None:
                    p=streetview.find_panorama(row['lat'],row['lon'],radius=25,session=self.session)
                if p is None: raise RuntimeError('No panorama metadata at this recorded capture')
                count=0
                for item in [p]+list(getattr(p,'historical',None) or []):
                    m=google_record(item); m['history_parent_id']=str(p.id)
                    if str(item.id)!=str(p.id): m['discovered_as_historical']=True
                    count+=self.add(provider,item.id,item.lon,item.lat,m,getattr(item,'date',None),pano=True)
                self.db.execute('insert or replace into tiles values(?,?,?, ?,null)',(provider,key,'done',count)); self.db.commit()
            except Stop as ex:
                self.discovery_state(provider,'history','deferred' if isinstance(ex,Deferred) else 'failed',len(rows),completed(),attempted)
                self.export(); raise
            except Exception as ex:
                self.db.execute('insert or replace into tiles values(?,?,?,?,?)',(provider,key,'failed',0,safe_error(ex))); self.db.commit()
                failures.append(key)
            if (i+1)%100==0: log(f'Google historical inventory {i+1}/{len(rows)} current captures visited'); self.export()
        self.discovery_state(provider,'history','failed' if failures else 'partial_limit' if limited else 'complete',len(rows),completed(),attempted)
        self.export()
        if failures: raise Stop(f'Google historical inventory incomplete: {len(failures)} current captures failed')

    def supplement(self,provider):
        """Reuse national local catalogues, then refresh complete bounded queries.

        Flickr subdivides over the 4,000-result wall; Commons subdivides at 450
        geosearch hits. Residual floor saturation is an explicit failure.
        """
        import pandas as pd
        import pyarrow.parquet as pq
        path=REPO/f'v2_data/{provider}/photos.parquet'
        self.session.provider=provider; self.session.context='metadata'
        if path.exists():
            w,s,e,n=self.wgs.bounds
            df=pq.read_table(path,filters=[('lon','>=',w),('lon','<=',e),('lat','>=',s),('lat','<=',n)]).to_pandas()
            for r in df.to_dict('records'):
                pid=r.get('photo_id') if provider=='flickr' else r.get('pageid')
                self.add(provider,pid,r.get('lon'),r.get('lat'),dict(r,inventory_source=str(path)),r.get('datetaken') if provider=='flickr' else r.get('datetime'),pano=False)
            self.db.commit(); log(f'{provider}: screened {len(df)} national catalogue rows'); self.export()
        if provider=='flickr': return self.flickr_refresh()
        return self.commons_refresh()

    def flickr_refresh(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('zug_flickr_helpers',REPO/'scripts/archive_ingestion/flickr_harvest.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        token=mod.load_api_key()
        def page(b,lo,hi,pg):
            params=dict(method='flickr.photos.search',api_key=token,bbox=','.join(map(str,b)),has_geo=1,media='photos',content_type=1,extras=mod.EXTRAS,per_page=500,page=pg,min_upload_date=lo,max_upload_date=hi,format='json',nojsoncallback=1)
            d=self.session.get('https://api.flickr.com/services/rest/',params=params).json()
            if d.get('stat')!='ok': raise RuntimeError(f"Flickr API error {d.get('code')}")
            return d['photos']
        # Freeze the query horizon once, so a resumed split tree is identical.
        st=self.db.execute("select value from state where key='flickr_horizon'").fetchone()
        hi=int(st[0]) if st else int(time.time())
        if not st: self.db.execute("insert into state values('flickr_horizon',?)",(str(hi),)); self.db.commit()
        stack=[(tuple(self.wgs.bounds),1,hi)]
        while stack:
            b,lo,hi=stack.pop(); key='refresh/'+digest(dumps([b,lo,hi]).encode())
            old=self.db.execute('select status from tiles where provider=? and key=?',('flickr',key)).fetchone()
            if old and old[0]=='done': continue
            ph=page(b,lo,hi,1); total=int(ph.get('total',0))
            if total>3500:
                if max(b[2]-b[0],b[3]-b[1])>0.01:
                    stack.extend((tuple(sub),lo,hi) for sub in mod.split_bbox(b)); continue
                if hi-lo>1:
                    mid=(lo+hi)//2; stack.extend([(b,lo,mid),(b,mid+1,hi)]); continue
                raise Stop('Flickr result cap remains saturated at minimum query; coverage incomplete')
            count=0
            for pg in range(1,int(ph.get('pages',0))+1):
                batch=ph if pg==1 else page(b,lo,hi,pg)
                for raw in batch.get('photo',[]):
                    r=mod.row_from_photo(raw)
                    count+=self.add('flickr',r['photo_id'],r['lon'],r['lat'],dict(r,raw_search_record=raw),r.get('datetaken'),pano=False)
                self.db.commit()
            self.db.execute('insert or replace into tiles values(?,?,?, ?,null)',('flickr',key,'done',count)); self.db.commit(); self.export()

    def commons_request(self, params):
        """HTTP success does not make a MediaWiki application error reusable."""
        params=dict(params,format='json',maxlag=5)
        transient={'maxlag','ratelimited','cirrussearch-too-busy-error',
                   'internal_api_error_DBQueryTimeoutError','internal_api_error_DBConnectionError'}
        for retry in range(self.args.retries):
            response=self.session.get('https://commons.wikimedia.org/w/api.php',params=params)
            d=response.json(); error=d.get('error')
            if not error: return d
            code=str(error.get('code','unknown'))
            self.session.invalidate_response(response,'Commons API error '+code,
                                             retry_after_s=30 if code in transient else 0)
            if code not in transient: raise RuntimeError('Commons API error '+code)
            log(f'Commons transient {code}; response preserved, bounded retry after30s')
            if response._zug_attempt>=self.args.retries:
                raise Stop(f'Commons incomplete: transient {code} exhausted the request retry ceiling')
        raise Stop('Commons incomplete: semantic retry loop exhausted')

    def commons_refresh(self):
        def completed(): return self.db.execute("select count(*) from tiles where provider='commons' and key like 'refresh/%' and status='done'").fetchone()[0]
        self.discovery_state('commons','inventory','running',None,completed())
        try:
            self._commons_refresh()
        except Exception as ex:
            self.discovery_state('commons','inventory','deferred' if isinstance(ex,Deferred) else 'failed',None,completed()); self.export(); raise
        self.discovery_state('commons','inventory','complete',completed(),completed()); self.export()

    def _commons_refresh(self):
        request=self.commons_request
        w,s,e,n=self.wgs.bounds
        stack=[]; y=s
        while y<n:
            x=w
            while x<e: stack.append((x,y,min(x+.10,e),min(y+.10,n))); x+=.10
            y+=.10
        while stack:
            b=stack.pop(); key='refresh/'+digest(dumps(b).encode())
            old=self.db.execute('select status from tiles where provider=? and key=?',('commons',key)).fetchone()
            if old and old[0]=='done': continue
            try:
                d=request(dict(action='query',list='geosearch',gsbbox=f'{b[3]}|{b[0]}|{b[1]}|{b[2]}',gslimit=500,gsnamespace=6,gsprimary='primary'))
            except Exception as ex:
                self.db.execute('insert or replace into tiles values(?,?,?,?,?)',('commons',key,'failed',0,safe_error(ex))); self.db.commit(); self.export(); raise
            if 'query' not in d: raise RuntimeError('Commons geosearch did not return query')
            hits=d['query'].get('geosearch',[])
            if len(hits)>=450:
                if max(b[2]-b[0],b[3]-b[1])<=.0001: raise Stop('Commons residual geosearch saturation; coverage incomplete')
                mx,my=(b[0]+b[2])/2,(b[1]+b[3])/2
                stack.extend([(b[0],b[1],mx,my),(mx,b[1],b[2],my),(b[0],my,mx,b[3]),(mx,my,b[2],b[3])]); continue
            hits=[h for h in hits if self.admit(h['lon'],h['lat'])]; count=0
            for start in range(0,len(hits),50):
                batch=hits[start:start+50]; pos={str(h['pageid']):h for h in batch}
                try:
                    info=request(dict(action='query',pageids='|'.join(pos),prop='imageinfo|categories',cllimit='max',iiprop='url|mime|size|extmetadata'))
                except Exception as ex:
                    self.db.execute('insert or replace into tiles values(?,?,?,?,?)',('commons',key,'failed',count,safe_error(ex))); self.db.commit(); self.export(); raise
                for pid,raw in info.get('query',{}).get('pages',{}).items():
                    h=pos.get(str(pid)); ii=(raw.get('imageinfo') or [{}])[0]
                    if not h or ii.get('mime') not in ('image/jpeg','image/png','image/webp','image/tiff'): continue
                    em=ii.get('extmetadata',{}); r=dict(h,img_url=ii.get('url'),mime=ii.get('mime'),width=ii.get('width'),height=ii.get('height'),license=(em.get('LicenseShortName') or {}).get('value'),artist=(em.get('Artist') or {}).get('value'),datetime=(em.get('DateTimeOriginal') or {}).get('value'),raw_imageinfo=raw)
                    count+=self.add('commons',pid,h['lon'],h['lat'],r,r.get('datetime'),pano=False)
                self.db.commit()
            self.db.execute('insert or replace into tiles values(?,?,?, ?,null)',('commons',key,'done',count)); self.db.commit(); self.export()

    def preserve_record(self,provider,pid,metadata):
        payload=dumps(metadata)
        self.db.execute('insert or ignore into source_records values(?,?,?,?,?)',(provider,pid,digest(payload.encode()),payload,now()))

    def update_exact_position(self,row,lon,lat,captured=None,sequence=None):
        if lon is None or lat is None or not math.isfinite(float(lon)) or not math.isfinite(float(lat)):
            raise Excluded('Exact provider recorded geometry absent or nonfinite')
        pos=self.to_lv95.transform(float(lon),float(lat))
        admitted=self.admit(lon,lat) is not None
        self.db.execute('update candidates set lon=?,lat=?,e=?,n=?,captured_at=coalesce(?,captured_at),sequence_id=coalesce(?,sequence_id) where provider=? and provider_id=?',(float(lon),float(lat),*pos,capture_date(captured),str(sequence) if sequence else None,row['provider'],row['provider_id']))
        self.db.commit()
        if not admitted: raise Excluded('Exact provider geometry outside AOI')

    def panoramax(self):
        self.session.context='metadata'; self.session.provider='panoramax'
        url='https://api.panoramax.xyz/api/search?'+urlencode({'bbox':','.join(map(str,self.wgs.bounds)),'limit':500})
        seen=set()
        while url:
            if url in seen: raise Stop('Panoramax pagination cycle')
            seen.add(url)
            if urlsplit(url).hostname!='api.panoramax.xyz': raise Stop('Unexpected Panoramax pagination host')
            body=self.session.get(url).json()
            for p in body.get('features',[]):
                coords=(p.get('geometry') or {}).get('coordinates') or []; prop=p.get('properties',{})
                if len(coords)>=2: self.add('panoramax',p['id'],*coords[:2],p,prop.get('datetime'),p.get('collection'),(prop.get('pers:interior_orientation') or {}).get('field_of_view')==360)
            self.db.commit(); url=next((l['href'] for l in body.get('links',[]) if l.get('rel')=='next'),None)
        self.db.execute("insert or replace into tiles values('panoramax','search','done',?,null)",(len(seen),)); self.db.commit(); self.export()

    def asset(self,row,part,data,ext):
        provider,pid=row['provider'],row['provider_id']; sha=digest(data)
        # Provider ids may contain slash/underscore: digest keeps filenames safe without changing identity.
        rel=Path('images')/provider/(digest(pid.encode())[:24]+'_'+part+'.'+ext)
        cached=self.session.last_path
        # Exact HTTP originals already have an atomic authenticated physical file.
        # Point the image manifest at it instead of doubling retained raw storage.
        if cached is not None and cached.is_file() and digest(cached.read_bytes())==sha:
            rel=cached.relative_to(self.bulk)
        else:
            atomic(self.bulk/rel,data)
        self.db.execute('insert or replace into assets values(?,?,?,?,?,?)',(provider,pid,part,str(rel),sha,len(data))); self.db.commit()

    def verify_assets(self,row):
        assets=self.db.execute('select * from assets where provider=? and provider_id=?',(row['provider'],row['provider_id'])).fetchall()
        if not assets: return False
        for a in assets:
            p=self.bulk/a['path']
            if not p.is_file() or digest(p.read_bytes())!=a['sha256']: raise Stop('Completed image missing or corrupt; refusing silent reuse')
        return True

    def fetch(self,provider):
        if not self.held_loaded and not self.args.include_held: raise Stop('Fetch requires --held exact-ID inventory or explicit --include-held')
        self.session.provider=provider
        held_filter='' if self.args.include_held else 'and held=0 '
        if self.args.verify_completed:
            for row in self.db.execute("select provider,provider_id from candidates where provider=? and status='downloaded' "+held_filter,(provider,)):
                if not self.verify_assets(row): raise Stop('Completed image has no asset manifest; refusing silent reuse')
        # Sorting needs only identities, coordinates and status. Source-native metadata
        # can be large; fetch it only for captures actually selected by this batch.
        rows=self.db.execute("select provider,provider_id,e,n,status from candidates where provider=? and status in ('candidate','failed') "+held_filter,(provider,)).fetchall()
        rows=spatial_download_order(rows)
        done=0
        for row in rows:
            if self.args.limit and done>=self.args.limit: break
            row=self.db.execute('select * from candidates where provider=? and provider_id=?',(provider,row['provider_id'])).fetchone()
            try:
                self.session.context='imagery'; pid=row['provider_id']; meta=json.loads(row['metadata'])
                if provider=='mapillary':
                    token=self.env.get('MAPILLARY_TOKEN') or os.environ.get('MAPILLARY_TOKEN')
                    if not token: raise Stop('MAPILLARY_TOKEN absent')
                    info=self.session.get(f'https://graph.mapillary.com/{pid}',params={'fields':'id,geometry,captured_at,sequence,creator,camera_type,is_pano,camera_parameters,compass_angle,computed_compass_angle,computed_rotation,exif_orientation,make,model,width,height,thumb_2048_url','access_token':token}).json()
                    if str(info.get('id'))!=pid: raise Stop('Mapillary exact-ID mismatch')
                    coords=(info.get('geometry') or {}).get('coordinates') or []
                    meta['exact_image_metadata']=info; self.preserve_record(provider,pid,meta)
                    if len(coords)<2: raise Excluded('Mapillary exact recorded geometry absent')
                    self.update_exact_position(row,*coords[:2],info.get('captured_at'),info.get('sequence'))
                    exact_pano=mapillary_pano_flag(info)
                    if exact_pano is not None:
                        self.db.execute('update candidates set is_pano=? where provider=? and provider_id=?',(int(exact_pano),provider,pid)); self.db.commit()
                    url=info.get('thumb_2048_url')
                    if not url: raise RuntimeError('Mapillary image URL absent')
                    if not urlsplit(url).hostname.endswith(('.fbcdn.net','.mapillary.com')): raise Stop('Unexpected Mapillary asset host')
                    data=self.session.get(url).content; validate_image(data)
                    self.asset(row,'native_2048',data,'jpg'); meta['exact_image_metadata']=info
                elif provider=='apple':
                    from streetlevel import lookaround
                    auth=lookaround.Authenticator(); pano,build=map(int,pid.split('_'))
                    for face in range(4):
                        data=lookaround.get_panorama_face((pano,build),face,0,auth,session=self.session)
                        validate_image(data,heif=True); self.asset(row,f'face{face}',data,'heic')
                elif provider=='google':
                    from streetlevel import streetview
                    from streetlevel.streetview import streetview as sv
                    p=streetview.find_panorama_by_id(pid,session=self.session)
                    if p is None: raise RuntimeError('Exact Google panorama metadata unavailable')
                    if str(p.id)!=pid: raise Stop('Google exact-ID mismatch')
                    meta['exact_image_metadata']=google_record(p); self.preserve_record(provider,pid,meta)
                    self.update_exact_position(row,p.lon,p.lat,getattr(p,'date',None))
                    if not p.image_sizes: raise RuntimeError('Google panorama image sizes absent')
                    z=min(self.args.google_zoom,len(p.image_sizes)-1)
                    from PIL import Image
                    if p.is_third_party:
                        data=self.session.get(sv._build_sized_third_party_image_url(p,z)).content; validate_image(data)
                    else:
                        size=p.image_sizes[z]; im=Image.new('RGB',(size.x,size.y))
                        for tile in google_tiles(p,z):
                            b=self.session.get(tile.url).content; validate_image(b)
                            with Image.open(io.BytesIO(b)) as image: im.paste(image,(tile.x*p.tile_size.x,tile.y*p.tile_size.y))
                        out=io.BytesIO(); im.save(out,format='PNG',compress_level=3); data=out.getvalue()
                    self.asset(row,f'equirect_zoom{z}',data,'png' if data.startswith(b'\x89PNG') else 'jpg'); meta['exact_image_metadata']=google_record(p)
                elif provider in ('flickr','commons'):
                    url=(meta.get('url_o') or meta.get('url_l') or meta.get('url_c')) if provider=='flickr' else meta.get('img_url')
                    if not url: raise RuntimeError('No image asset URL in source metadata')
                    host=urlsplit(url).hostname or ''
                    allowed=host.endswith('.staticflickr.com') if provider=='flickr' else host=='upload.wikimedia.org'
                    if not allowed: raise Stop('Unexpected supplementary image asset host')
                    data=self.session.get(url).content; validate_image(data)
                    ext='png' if data.startswith(b'\x89PNG') else 'jpg' if data.startswith(b'\xff\xd8') else 'image'
                    self.asset(row,'original',data,ext)
                else: raise Stop('Image fetching not implemented for this provider')
                self.preserve_record(provider,pid,meta)
                self.db.execute("update candidates set status='downloaded',metadata=?,error=null where provider=? and provider_id=?",(dumps(meta),provider,pid)); self.db.commit(); done+=1
            except Stop: self.export(); raise
            except Excluded as ex:
                self.db.execute("update candidates set status='excluded',error=? where provider=? and provider_id=?",(str(ex),provider,row['provider_id'])); self.db.commit(); done+=1
            except Exception as ex:
                # No raw transport exception or signed URL may reach logs/receipts.
                self.db.execute("update candidates set status='failed',error=? where provider=? and provider_id=?",(type(ex).__name__+': '+safe_error(ex),provider,row['provider_id'])); self.db.commit(); done+=1
            if done%10==0: log(f'{provider}: {done} captures attempted this invocation'); self.export()
        self.export()

    def export(self,force=False):
        import pandas as pd
        if force or time.monotonic()-getattr(self,'_last_full_export',-math.inf)>=60:
            # Never materialize every source-native metadata object just to drop it.
            # Immutable wire bodies and full metadata remain in the local ledger.
            d=pd.read_sql_query('select provider,provider_id,lon,lat,e,n,captured_at,sequence_id,is_pano,held,status,error from candidates',self.db)
            tmp=self.work/'candidates.parquet.tmp'; d.to_parquet(tmp,index=False); os.replace(tmp,self.work/'candidates.parquet')
            assets=pd.read_sql_query('select * from assets',self.db)
            tmp=self.work/'assets.parquet.tmp'; assets.to_parquet(tmp,index=False); os.replace(tmp,self.work/'assets.parquet')
            self._last_full_export=time.monotonic(); self._parquet_snapshot_written=now()
        counts=[dict(r) for r in self.db.execute('select provider,held,status,count(*) as captures from candidates group by provider,held,status')]
        assets=self.db.execute('select count(*) as files,coalesce(sum(bytes),0) as bytes from assets').fetchone()
        receipt=dict(schema=SCHEMA,written=now(),parquet_snapshot_written=self._parquet_snapshot_written,code_sha256=RUNTIME_CODE_SHA256,held_catalogue_supplied=self.held_loaded,held_catalogue_path=self.held_catalogue_path,held_catalogue_sha256=self.held_catalogue_sha256,rows=sum(r['captures'] for r in counts),counts=counts,tiles=[dict(r) for r in self.db.execute('select provider,status,count(*) as tiles from tiles group by provider,status')],network=dict(self.db.execute('select count(*) as attempts,coalesce(sum(charged_bytes),0) as charged_bytes from requests').fetchone()),assets=assets['files'],asset_bytes=assets['bytes'],limits=dict(max_requests=self.args.max_requests,max_gib=self.args.max_gib,min_free_gib=self.args.min_free_gib),notes=['Coverage tiles enumerate available current coverage; Google historical inventory is not yet exhaustive.','Candidate counts do not imply landscape-content or training eligibility.','All WSL material and this inventory remain internal.'])
        receipt['discovery']={r['key']:json.loads(r['value']) for r in self.db.execute("select key,value from state where key like 'discovery:%'")}
        receipt['cooldowns']={r['key'].split(':',1)[1]:dict(not_before_unix=float(r['value']),until_utc=dt.datetime.fromtimestamp(float(r['value']),dt.timezone.utc).isoformat(),remaining_seconds=max(0,float(r['value'])-time.time()),active=float(r['value'])>time.time()) for r in self.db.execute("select key,value from state where key like 'not_before:%'")}
        atomic(self.work/'acquisition_counts.json',dumps(receipt).encode())


def safe_error(ex):
    text=str(ex)
    return ('request failed (details suppressed)' if 'http' in text.lower() or 'token' in text.lower() else text[:160])
def mapillary_pano_flag(info):
    value=info.get('is_pano')
    camera=str(info.get('camera_type') or '').lower()
    # Conservatively keep any source evidence of a panorama out of native-frame crops.
    if value is True or camera in ('spherical','equirectangular'): return True
    if value is False or camera in ('perspective','fisheye','brown','radial'): return False
    return None

def family(value):
    value=str(value)
    return 'mapillary' if value.startswith('mapillary') else value

def validate_image(data,heif=False):
    if heif:
        import pillow_heif
        pillow_heif.register_heif_opener()
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
        if im.width<32 or im.height<32: raise ValueError('Image dimensions too small')

def decode_mapillary(x,y,body):
    import mapbox_vector_tile,mercantile
    layer=mapbox_vector_tile.decode(body).get('image',{}); ext=layer.get('extent',4096); b=mercantile.xy_bounds(mercantile.Tile(x,y,14)); out=[]; R=6378137.0
    for feat in layer.get('features',[]):
        p=feat.get('properties',{}).copy(); p.setdefault('id',feat.get('id'))
        g=feat.get('geometry',{}); coords=[g['coordinates']] if g.get('type')=='Point' else g.get('coordinates',[]) if g.get('type')=='MultiPoint' else []
        for px,py in coords:
            mx=b.left+px/ext*(b.right-b.left); my=b.bottom+py/ext*(b.top-b.bottom)
            lon=math.degrees(mx/R); lat=math.degrees(2*math.atan(math.exp(my/R))-math.pi/2)
            if p.get('id') is not None: out.append(dict(p,lon=lon,lat=lat))
    return out

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aoi',required=True); p.add_argument('--aoi-layer'); p.add_argument('--work',default=str(DEFAULT_WORK)); p.add_argument('--bulk',default=str(DEFAULT_BULK))
    p.add_argument('--held'); p.add_argument('--stage',choices=['inventory','history','fetch','report'],default='inventory'); p.add_argument('--providers',default='apple,mapillary,google,panoramax,flickr,commons')
    p.add_argument('--include-held',action='store_true'); p.add_argument('--limit',type=int,default=0); p.add_argument('--google-zoom',type=int,default=3)
    p.add_argument('--verify-completed',action='store_true',help='Hash every completed asset for selected providers before fetching. Default resumes without re-reading completed bytes.')
    p.add_argument('--inventory-limit',type=int,default=0,help='Coverage tiles attempted this invocation; 0 means all. Partial progress is explicit in discovery state.')
    p.add_argument('--history-limit',type=int,default=0,help='Google current captures inspected for histories this invocation; 0 means all.')
    p.add_argument('--rps',type=float,default=2); p.add_argument('--retries',type=int,default=3); p.add_argument('--max-requests',type=int,default=1000000)
    p.add_argument('--max-gib',type=float,default=500); p.add_argument('--response-mib',type=float,default=32); p.add_argument('--min-free-gib',type=float,default=50)
    a=p.parse_args(argv)
    if a.rps<=0 or a.retries<1 or a.response_mib<=0: p.error('Rates, retries and response limit must be positive')
    return a

def main():
    a=parse_args(); app=Acquisition(a)
    try:
        if a.stage=='report': app.export()
        else:
            for provider in a.providers.split(','):
                getattr(app,a.stage)(provider.strip())
    except Deferred as ex: log(str(ex)); raise SystemExit(75)
    except Stop as ex: log(str(ex)); raise SystemExit(2)
    finally: app.export(force=True)

if __name__=='__main__': main()
