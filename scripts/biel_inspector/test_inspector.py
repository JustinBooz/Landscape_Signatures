"""CPU contract checks for photo preprocessing and the local inspection API."""
import io,importlib.util,json,sys
sys.dont_write_bytecode=True
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
import server
from storage import save

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(server,'ROOT',tmp_path)
    (tmp_path/'runs').mkdir()
    return TestClient(server.app)

def png(w=99,h=66):
    image=Image.fromarray(np.arange(w*h*3,dtype=np.uint8).reshape(h,w,3))
    b=io.BytesIO();image.save(b,format='PNG');return b.getvalue()

def test_original_crop_and_orientation():
    path=server.FIT/'tools/pixels.py'
    spec=importlib.util.spec_from_file_location('original_pixels',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    data=png();crop,_,meta=server.canonical(data)
    expected=module.decode(data)[0]
    assert np.array_equal(np.array(crop).transpose(2,0,1),expected)
    assert crop.size==(518,518) and meta['width']==99
    image=Image.new('RGB',(90,60));exif=Image.Exif();exif[274]=6
    b=io.BytesIO();image.save(b,format='JPEG',exif=exif)
    _,_,meta=server.canonical(b.getvalue());assert (meta['width'],meta['height'])==(60,90)

def test_upload_validation_and_isolated_paths(client):
    for fov in ['nan','inf','180','0','bad']:
        assert client.post('/api/runs',files={'files':('a.png',png())},data={'fov':fov}).status_code==400
    assert client.post('/api/runs',files={'files':('bad.jpg',b'not a photo')}).status_code==400
    assert client.post('/api/runs',files=[('files',('a.png',png()))]*13).status_code==400
    r=client.post('/api/runs',files={'files':('../../name.png',png())})
    assert r.status_code==200
    uid=r.json()['id'];state=client.get('/api/runs/'+uid).json()
    assert state['request']['images'][0]['name']=='name.png'
    assert state['request']['images'][0]['fov'] is None
    assert client.get('/api/runs/bad').status_code==400
    assert client.get('/api/runs/'+uid+'/image/2').status_code==404
    assert client.get('/api/runs/'+uid+'/report').status_code==409

def test_loopback_origin_guard(client):
    assert client.get('/api/health',headers={'host':'evil.example'}).status_code==403
    assert client.post('/api/runs',headers={'origin':'https://evil.example'},files={'files':('a.png',png())}).status_code==403

def test_similarity_support_and_baseline(client):
    uid='0123456789abcdef';r=server.ROOT/'runs'/uid;r.mkdir()
    save(r/'request.json',{'images':[{'id':0},{'id':1}]})
    support=np.zeros(1089,bool);support[:3]=True
    a=np.zeros((1089,4));a[0,0]=1;a[1,1]=1;a[2,2]=1
    for i,v in enumerate([a,a[:,[1,0,2,3]]]):
        np.savez(r/f'{i}-features.npz',support=support,input=v,trained_content=v,untrained_content=-v,trained_arrangement=v,untrained_arrangement=v)
    endpoint=f'/api/runs/{uid}/similarity';q=dict(source=0,target=1,cell=0,space='input')
    x=client.get(endpoint,params=dict(q,model='trained')).json()
    y=client.get(endpoint,params=dict(q,model='untrained')).json()
    assert x['values']==y['values'] and x['top'][0]['cell']==1
    assert x['top'][0]['cosine']==pytest.approx(1) and x['values'][3] is None
    assert client.get(endpoint,params=dict(q,cell=3)).status_code==400
    assert client.get(endpoint,params=dict(q,space='unknown')).status_code==400
    assert client.get(endpoint,params=dict(q,target=2)).status_code==400
