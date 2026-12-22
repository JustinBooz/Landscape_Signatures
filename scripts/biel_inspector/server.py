"""Loopback-only upload and inspection server. Heavy inference runs in a gated child."""
import io,json,os,queue,subprocess,threading,time,uuid,warnings
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,UnidentifiedImageError
from fastapi import FastAPI,UploadFile,File,Form,HTTPException,Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from config import *
from storage import save,read,progress,identifier

app=FastAPI(title='Biel Model Inspector',docs_url=None,redoc_url=None)
ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'runs').mkdir(exist_ok=True)
work=queue.Queue()

def runpath(run):
    try:identifier(run)
    except ValueError as e:raise HTTPException(400,str(e))
    p=ROOT/'runs'/run
    if not p.is_dir():raise HTTPException(404,'Run not found')
    return p

def canonical(data):
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        try:
            im=Image.open(io.BytesIO(data))
            if im.format not in ('JPEG','PNG','WEBP'):raise ValueError('Choose a JPEG, PNG or WebP photograph')
            if im.width*im.height>MAX_PIXELS:raise ValueError('Image exceeds 40 megapixels')
            im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
            if min(w,h)<33:raise ValueError('Image is too small')
            scale=518/min(w,h);nw,nh=max(round(w*scale),518),max(round(h*scale),518)
            crop=im.resize((nw,nh),Image.Resampling.BICUBIC)
            x,y=(nw-518)//2,(nh-518)//2;crop=crop.crop((x,y,x+518,y+518))
            preview=im.copy();preview.thumbnail((1100,1100))
            return crop,preview,dict(width=w,height=h,crop_box=[x/scale,y/scale,(x+518)/scale,(y+518)/scale],orientation='EXIF applied before the original shortest-edge resize and centre crop')
        except (UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as e:raise ValueError('Could not decode a supported image: '+str(e))

@app.middleware('http')
async def local_only(request:Request,call_next):
    from fastapi.responses import JSONResponse
    host=request.headers.get('host','').split(':')[0]
    origin=request.headers.get('origin')
    if host not in ('127.0.0.1','localhost','testserver') or (origin and origin not in ('http://127.0.0.1:8874','http://localhost:8874')):
        return JSONResponse({'detail':'Local requests only'},status_code=403)
    return await call_next(request)

@app.get('/api/health')
def health():return dict(ready=MODEL.is_file() and (ROOT/'runtime_binding.json').exists(),model='Biel v3 · full fit · epoch 53',max_files=MAX_FILES,outer_test='sealed')

@app.post('/api/runs')
async def upload(files:list[UploadFile]=File(...),fov:str=Form('')):
    if not 1<=len(files)<=MAX_FILES:raise HTTPException(400,'Choose 1 to 12 images per batch')
    try:
        field=float(fov) if fov.strip() else None
        if field is not None and not 1<field<179:raise ValueError()
    except ValueError:raise HTTPException(400,'Horizontal field of view must be between 1 and 179 degrees, or blank')
    decoded=[]
    for f in files:
        data=await f.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:raise HTTPException(413,'Each image must be smaller than 24 MiB')
        try:crop,preview,meta=canonical(data)
        except ValueError as e:raise HTTPException(400,str(e))
        decoded.append((f.filename or 'Image',crop,preview,meta))
    uid=uuid.uuid4().hex[:16];r=ROOT/'runs'/uid;r.mkdir()
    items=[]
    for i,(name,crop,preview,meta) in enumerate(decoded):
        crop.save(r/f'{i}.png');preview.save(r/f'{i}-original.jpg',quality=90)
        items.append(dict(id=i,name=Path(name).name[:160],fov=field,**meta))
    save(r/'request.json',dict(id=uid,created=time.time(),images=items,model_sha256=MODEL_SHA,scope='user-supplied diagnostic photographs; no training or outer-test use'))
    progress(r,'queued','Waiting for local GPU and memory admission',completed=0,total=len(items));work.put(uid)
    return dict(id=uid)

@app.get('/api/runs')
def runs():
    out=[]
    for p in sorted((ROOT/'runs').iterdir(),key=lambda x:x.stat().st_mtime,reverse=True)[:40]:
        if not (p/'request.json').exists():continue
        req=read(p/'request.json');st=read(p/'status.json') if (p/'status.json').exists() else {}
        out.append(dict(id=p.name,created=req['created'],names=[x['name'] for x in req['images']],**st))
    return out

@app.get('/api/runs/{run}')
def state(run):
    r=runpath(run);out=dict(request=read(r/'request.json'),status=read(r/'status.json'))
    if (r/'result.json').exists():out['result']=read(r/'result.json')
    return out

@app.get('/api/runs/{run}/image/{index}')
def photo(run,index:int,original:bool=False):
    r=runpath(run);req=read(r/'request.json')
    if not 0<=index<len(req['images']):raise HTTPException(404,'Image not found')
    return FileResponse(r/(f'{index}-original.jpg' if original else f'{index}.png'))

@app.get('/api/runs/{run}/report')
def report(run):
    r=runpath(run)
    if not (r/'result.json').exists():raise HTTPException(409,'Analysis not complete')
    return FileResponse(r/'result.json',filename='biel-inspection-'+run+'.json')

@app.get('/api/runs/{run}/similarity')
def similarity(run,source:int,target:int,cell:int,space:str='content',model:str='trained'):
    r=runpath(run)
    if model not in ('trained','untrained') or space not in ('content','arrangement','input'):raise HTTPException(400,'Unknown representation')
    req=read(r/'request.json')
    if not 0<=cell<1089 or not all(0<=x<len(req['images']) for x in (source,target)):raise HTTPException(400,'Invalid patch or image')
    paths=[r/f'{x}-features.npz' for x in (source,target)]
    if not all(p.exists() for p in paths):raise HTTPException(409,'Image has no supported model result')
    key='input' if space=='input' else model+'_'+space
    with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
        if not a['support'][cell]:raise HTTPException(400,'Select a retained exterior patch')
        q=a[key][cell].astype(float);v=b[key].astype(float);mask=b['support'].astype(bool)
        score=(v@q)/(np.linalg.norm(v,axis=1)*np.linalg.norm(q)+1e-12)
        top=np.flatnonzero(mask)[np.argsort(score[mask])[-5:][::-1]]
        result=[float(v) if ok else None for v,ok in zip(score,mask)]
    return dict(values=result,top=[dict(cell=int(j),cosine=float(score[j])) for j in top],source=source,target=target,cell=cell,space=space,model=model)


def consume():
    while True:
        uid=work.get();r=ROOT/'runs'/uid
        try:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',SETTLE_S='120')
            with (r/'execution.log').open('a') as log:
                command=[str(REPO/'scripts/one_off/_gated_run.sh'),'24','biel-inspector-'+uid,str(PYTHON),'-u',str(Path(__file__).with_name('worker.py')),str(r)]
                p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                rc=p.wait()
            if rc and read(r/'status.json').get('stage')!='failed':progress(r,'failed','Analysis failed. See the local execution log; uploaded images are preserved.',returncode=rc)
        except Exception as e:progress(r,'failed',str(e))
        finally:work.task_done()

@app.on_event('startup')
def startup():
    # The service owns its entire process group. Recover interrupted batches on restart.
    for p in (ROOT/'runs').iterdir():
        if not (p/'status.json').exists():continue
        if (p/'result.json').exists():
            progress(p,'complete','Ready to inspect')
        elif read(p/'status.json').get('stage') in ('queued','loading','extracting','analyzing'):
            progress(p,'queued','Resuming the interrupted local inspection');work.put(p.name)
    threading.Thread(target=consume,daemon=True).start()

app.mount('/',StaticFiles(directory=STATIC,html=True),name='interface')
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8874,log_level='info')
