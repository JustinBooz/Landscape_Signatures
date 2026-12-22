"""Local-only, serialized CPU inference jobs under the web service resource budget."""
from __future__ import annotations
import hashlib,io,json,os,queue,re,shutil,subprocess,sys,threading,time,uuid,warnings
from pathlib import Path
from PIL import Image,UnidentifiedImageError

MAX_BYTES=24*1024**2
MAX_PIXELS=40_000_000

def validate_image(data):
    if not data or len(data)>MAX_BYTES:raise ValueError('Choose an image smaller than 24 MiB')
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ('JPEG','PNG','WEBP'):raise ValueError('Choose a JPEG, PNG or WebP image')
                if im.width*im.height>MAX_PIXELS or min(im.size)<33:raise ValueError('Images must be at least 33 pixels wide and high and at most 40 megapixels')
                scale=518/min(im.size)
                if max(round(im.width*scale),518)*max(round(im.height*scale),518)>MAX_PIXELS:raise ValueError('The national centre-crop resize would exceed 40 megapixels; crop or resize this unusually shaped image first')
                if getattr(im,'n_frames',1)!=1:raise ValueError('Choose a single still photograph')
                shape=im.size;im.verify()
                return dict(width=shape[0],height=shape[1])
        except (UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as e:raise ValueError('Invalid image') from e

def save(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(value,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

class UploadManager:
    def __init__(self,index):
        self.index=index;self.root=index.cache/'uploads';self.root.mkdir(exist_ok=True);self.queue=queue.Queue(maxsize=4);self.submit_lock=threading.Lock();self.by_input={}
        self.encoder_sha256=hashlib.sha256(Path(__file__).with_name('unseen.py').read_bytes()).hexdigest()
        # Existing results survive restart. Interrupted jobs remain explicit and can be resubmitted.
        for p in self.root.glob('*/status.json'):
            status=json.loads(p.read_text())
            if status['status'] in ('queued','processing'):
                save(p,dict(status='interrupted',id=p.parent.name,message='The local service restarted. Original image preserved; submit it again to resume.',updated=time.time()))
            elif status['status'] in ('complete','unsupported') and (p.parent/'response.json').exists():
                request=json.loads((p.parent/'request.json').read_text())
                if request.get('encoder_sha256')==self.encoder_sha256:self.by_input[request['input_sha256']]=p.parent.name
        threading.Thread(target=self.consume,daemon=True).start()
    def directory(self,key):
        if not re.fullmatch('[0-9a-f]{32}',key):raise ValueError('Invalid upload identity')
        p=self.root/key
        if not p.is_dir() or p.is_symlink():raise KeyError('Unknown upload')
        return p
    def submit(self,data):
        metadata=validate_image(data)
        with self.submit_lock:
            digest=hashlib.sha256(data).hexdigest()
            if digest in self.by_input:
                previous=self.state(self.by_input[digest])
                if previous['status'] in ('queued','processing'):return previous
                if previous['status'] in ('complete','unsupported') and self.current(previous.get('result',{})):return previous
                del self.by_input[digest]
            if self.queue.full():raise ValueError('Four photographs are already queued; wait for one to finish')
            if shutil.disk_usage(self.root).free<40*1024**3:raise ValueError('Insufficient local storage reserve')
            key=uuid.uuid4().hex;p=self.root/key;p.mkdir(mode=0o700)
            with (p/'input.image').open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            save(p/'request.json',dict(id=key,input_sha256=digest,encoder_sha256=self.encoder_sha256,created=time.time(),**metadata))
            save(p/'status.json',dict(id=key,status='queued',message='Queued for local CPU processing',updated=time.time()))
            self.queue.put_nowait(key)
            self.by_input[digest]=key
        return self.state(key)
    def current(self,result):
        try:
            from unseen import validate_result
            validate_result(result)
            provenance=result['provenance']
            for asset in provenance['assets'].values():
                s=Path(asset['path']).stat()
                if [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]!=asset['signature']:return False
            root=Path(__file__).resolve().parents[2]
            for path,digest in provenance['source_modules'].items():
                if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:return False
            return True
        except (KeyError,OSError,ValueError,TypeError):return False
    def state(self,key):
        p=self.directory(key);status=json.loads((p/'status.json').read_text())
        if (p/'response.json').exists():
            from unseen import validate_result
            result=json.loads((p/'response.json').read_text());validate_result(result)
            request=json.loads((p/'request.json').read_text())
            if result['input_sha256']!=request['input_sha256'] or hashlib.sha256((p/'input.image').read_bytes()).hexdigest()!=request['input_sha256']:raise ValueError('Cached upload input differs')
            if hashlib.sha256((p/'preview.jpg').read_bytes()).hexdigest()!=result['crop_sha256']:raise ValueError('Cached upload preview differs')
            status['result']=result
        return status
    def consume(self):
        while True:
            key=self.queue.get();p=self.directory(key)
            try:
                save(p/'status.json',dict(id=key,status='processing',message='Encoding this photograph with the frozen national model on CPU',updated=time.time()))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
                with (p/'execution.log').open('a') as log:
                    process=subprocess.run([sys.executable,str(Path(__file__).with_name('unseen.py')),'--input',str(p/'input.image'),'--output',str(p),'--threads','2'],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
                if process.returncode:raise RuntimeError('The frozen encoder did not complete. The original file and execution log are preserved.')
                result=json.loads((p/'result.json').read_text());result['preview_url']=f'/uploads/{key}/preview.jpg'
                if result['status']=='complete':
                    result.update(self.index.describe_scores(result['scores']))
                    result['relationships']=self.index.relationships(result['scores'])
                elif result['status']!='unsupported':raise ValueError('Unknown encoder result state')
                save(p/'response.json',result)
                save(p/'status.json',dict(id=key,status=result['status'],message='Ready to explore' if result['status']=='complete' else 'The frozen model retained no supported cells; no profile was fabricated.',updated=time.time()))
            except Exception as e:
                save(p/'status.json',dict(id=key,status='failed',message=str(e),updated=time.time()))
            finally:self.queue.task_done()
